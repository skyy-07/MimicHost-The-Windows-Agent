# Architecture

MimicHost is a behavioural simulator with a deterministic core and a thin,
platform-specific actuation edge. This document describes the data flow, the
models, and the invariants that make runs reproducible.

## 1. Layers

```
┌──────────────────────────────────────────────────────────────────────┐
│ CLI / FastAPI dashboard                                               │
└───────────────────────────────┬──────────────────────────────────────┘
                                │
┌───────────────────────────────▼──────────────────────────────────────┐
│ SimulationRunner (runner.py)                                         │
│   single clock · policy decisions · DAG traversal · event assembly   │
└───────┬───────────────────┬───────────────────┬──────────────────────┘
        │                   │                   │
┌───────▼───────┐   ┌───────▼───────┐   ┌───────▼──────────────────────┐
│ persona/      │   │ planner/      │   │ kinematics/                  │
│ circadian     │   │ catalog       │   │ minjerk · windmouse · tremor │
│ generator     │   │ dag · mdp     │   │ pointer · keyboard · layout  │
└───────────────┘   └───────────────┘   └──────────────────────────────┘
        │                   │                   │
        └───────────────────┴───────────────────┘
                            │
                  ┌─────────▼─────────┐
                  │ models.RunPlan    │
                  │  inputs + events  │
                  └────┬──────────┬───┘
                       │          │
           ┌───────────▼──┐   ┌───▼──────────────────────┐
           │ actuation/   │   │ telemetry/baseline.py    │
           │ replay       │   │ Sysmon-shaped projection │
           └───────┬──────┘   └───────────┬──────────────┘
                   │                      │
        ┌──────────▼─────────┐   ┌────────▼────────────┐
        │ Windows agent      │   │ DuckDB + KS/W1      │
        │ (C#, .NET 8)       │   │ score reports       │
        └────────────────────┘   └─────────────────────┘
```

## 2. The single clock

`SimulationRunner` owns `_elapsed_ms`, the number of milliseconds since the
session began. The wall clock is always:

```python
now = _origin + timedelta(milliseconds=_elapsed_ms)
```

Every motor model receives a start time and returns *absolute* run-relative
timestamps. The runner folds them in with `max()`:

```python
self._elapsed_ms = max(self._elapsed_ms, typed_until)
```

This eliminates the classic simulator bug where a task's nominal duration and
the sum of its generated events disagree. A workflow takes exactly as long as
its pointer and keyboard events take.

## 3. Determinism

`models.Seeded` derives named RNG sub-streams:

```python
seeded = Seeded(run_seed)
policy_rng  = seeded.stream("policy")
typing_rng  = seeded.stream("typing")
pointer_rng = seeded.stream("pointer")
```

Each stream is `random.Random(seed ^ blake2b(name))`. Consequences:

* Adding a pointer draw does not shift the typing sequence.
* A run is fully reproducible from `(persona.seed, run_seed)`.
* Tests can assert exact sequences without freezing global `random` state.

`PersonaFactory(seed=...)` is deterministic in the same way; a cohort and its
social graph are stable across processes.

## 4. Persona and circadian model

`persona/generator.py` builds:

* role, seniority, department, chronotype;
* work hours, lunch window, work days, absence probability;
* baseline WPM, typo rate, typo detection rate, digraph sigma;
* Fitts' law coefficients, tremor amplitude/frequency;
* attention span and distraction rate.

`persona/circadian.py` models task initiation as an **inhomogeneous Poisson
process**. The intensity `λ(t)` (tasks per minute) is a sum of two Gaussian
peaks minus a post-lunch dip, masked by soft work-window logistics:

```text
λ(t) = floor + peak · (morning + afternoon − lunch_dip)
       · logistic((t − start)/0.30)
       · logistic((end − t)/0.30)
       · (1 − 0.45 · fatigue)
```

Event times are sampled by **thinning**: draw an exponential gap at
`λ_max`, accept with probability `λ(t)/λ_max`. This is exact for any bounded
rate function and needs no discretisation.

Fatigue is a saturating exponential over active hours, with lunch restoring
roughly 45 % of accumulated fatigue. It feeds back into:

* initiation rate (`× (1 − 0.45 f)`);
* typing and pointing speed through the kinematics layer;
* self-interruption hazard (`rate × (1 + 1.1 f)`).

`distraction_probability` is a proper survival probability over a 10-minute
horizon: `1 − exp(−rate × 10)`. It is monotone in fatigue and does not saturate
for plausible personas.

## 5. Planner

### 5.1 Workflow catalog

`planner/catalog.py` contains `UI_MAP` (normalised rectangles per application
class) and nine workflow templates. A template is a DAG of `TaskNode`s:

```python
TaskNode(
    node_id="scan_lines",
    actions=(ActionSpec(kind=ActionKind.SCROLL, ...), ...),
    expected_seconds=64,
    app=AppKind.PDF_READER,
    transitions={"open_erp": 0.88, "scan_lines": 0.12},
)
```

`expected_seconds` is used only for planning and scoring priors; the runner's
real duration comes from the generated motor events.

### 5.2 Traversal

`planner/dag.py` walks the graph by sampling the outgoing transition weights.
A per-node visit cap (`max_visits_per_node`, default 3) prevents unbounded
loops in templates with self-transitions. Templates without outgoing edges are
terminal; every template must have at least one terminal reachable node (tested
in `test_planner.py`).

### 5.3 Task policy

`planner/mdp.py` implements a one-step softmax policy. For each eligible
workflow:

```text
utility = log(prior) + novelty − effort · fatigue
π(a | s) ∝ exp(β · utility)
```

`novelty` decays with how often the workflow has already run. Low-effort admin
workflows (`email_triage`, `chat_sync`) receive a fatigue discount, so tired
personas drift toward inbox and chat rather than invoice processing. This is a
deliberate simplification of a full POMDP: people re-plan greedily after each
task, and it keeps schedules from drifting into implausible task soup.

Self-interruptions are a competing process. `next_distraction_at` samples an
exponential gap from the fatigue-scaled hazard (clamped 2–90 minutes);
`distraction_fires` performs a Bernoulli test when the timer expires, ignoring
lunch and past-deadline moments.

## 6. Kinematics

### 6.1 Minimum jerk

`kinematics/minjerk.py` uses the Flash–Hogan polynomial:

```text
position(τ) = 10τ³ − 15τ⁴ + 6τ⁵
velocity(τ) = 30τ²(1 − τ)²
v_peak      = 1.875 · D / T
```

An asymmetric warp `τ**skew` moves the velocity peak earlier, matching the
observation that human reach peaks before the halfway point. Endpoints remain
exact.

### 6.2 Pointer

`kinematics/pointer.py` composes a movement from:

1. **Reaction** — log-normal visuomotor latency (~180–280 ms median).
2. **Ballistic phase** — Fitts' law sets duration; minimum jerk sets shape:
   `T = a + b · log2(2D/W + 1)`, clamped to 150–1600 ms.
3. **Overshoot + correction** — a fraction of movements overrun the target and
   are closed with a short WindMouse submovement, producing realistic curvature.
4. **Tremor** — 8–12 Hz physiological oscillation plus 1/f drift, scaled by
   fatigue.

`kinematics/windmouse.py` provides the gravity/wind perturbation and the
correction path. `kinematics/tremor.py` contains the pink-noise generator and
the tremor model.

### 6.3 Keyboard

`kinematics/keyboard.py` draws inter-keystroke intervals from a log-normal:

```text
t ~ LogNormal(mu(d(k1, k2)), sigma²)
```

The median grows with physical key distance, same-finger reaches and same-hand
sequences, and shrinks for over-learned bigrams (`th`, `he`, `in`, …). The
intercept `mu_0` is calibrated per persona so that the expected interval over a
reference English corpus matches the persona's WPM. Changing `baseline_wpm`
therefore changes the whole cadence consistently rather than applying a global
multiplier.

Errors are geometric: a fraction of keystrokes land on an adjacent key, or swap
with the next character. Detected errors trigger a 250–450 ms reaction, a run of
backspaces, and a retype. Undetected errors remain in the final text — which is
exactly the kind of imperfection that makes synthetic typing statistically
plausible.

## 7. RunPlan

`models.RunPlan` is the contract between the simulator and everything else:

| Field | Meaning |
| --- | --- |
| `run_id` | UUID. |
| `persona_id` | Stable persona identifier. |
| `started_at`, `finished_at` | Wall-clock bounds. |
| `inputs` | Dense `InputEvent` stream (moves, buttons, wheel, keys, app ops). |
| `events` | Sparse `TimelineEvent` annotations (task starts/ends, distractions, typos). |
| `workflow_ids` | Templates executed, in order. |
| `seed` | Effective run seed. |

Coordinates are normalised to `[0, 1]` over the virtual desktop, so a plan
replays correctly at any resolution.

## 8. Actuation

See [ACTUATION.md](ACTUATION.md) for the wire protocol and safety model.

`actuation/base.py` defines three backends:

* `DryRunBackend` — records commands, touches nothing.
* `AgentBackend` — JSON-lines over loopback TCP to the Windows agent.
* `RecordingBackend` — wraps another backend and appends a JSONL trace.

`replay_plan` paces commands at `speed ×` real time (`speed <= 0` means as fast
as possible), enforces `SafetyPolicy`, and maps `InputEvent`s onto primitives:

| Input kind | Backend op |
| --- | --- |
| `mouse_move` | `move` |
| `mouse_down` / `mouse_up` | `button` |
| `wheel` | `wheel` |
| `key_down` / `key_up` | `key` |
| `app_launch` | `launch` (policy-checked) |
| `app_switch` | `focus` |

Replay lives on the Python side because pacing belongs to the model that
produced the timing. The agent executes primitives as fast as possible.

## 9. Telemetry and scoring

`telemetry/normalize.py` maps heterogeneous records (Sysmon, Security,
PowerShell, EvtxECmd CSV, JSONL) onto `TelemetryEvent`.
`telemetry/store.py` stores them in DuckDB. `telemetry/baseline.py` extracts
feature vectors from either a `RunPlan` or ingested events:

| Feature | Source |
| --- | --- |
| `key_interval_ms` | key-down gaps |
| `pointer_speed_px_s` | consecutive move segments |
| `click_dwell_ms` | mouse-down → mouse-up |
| `task_duration_s` | `task_start` → `task_end` |
| `app_dwell_s` | app switch intervals |
| `process_interval_s` | process-creation inter-arrival |
| `network_interval_s` | network event inter-arrival |
| `processes_per_hour` | process-creation rate |
| `distinct_processes` | unique process count |

`telemetry/metrics.py` implements KS and Wasserstein-1 directly in NumPy.
Wasserstein-1 uses left-edge rectangle integration over the union of support
points. Distances are standardised by the **pooled within-group IQR**, which
keeps a 20 ms click-dwell shift and a 20 s task-duration shift comparable.
Feature reliability is `sqrt(min(n)/30)` conceptually, encoded as
`0.5 + 0.5·min(1, p/0.05)` where `p` is the KS p-value.

`telemetry/analyze.py` orchestrates comparisons, weights features by detector
evidence, and produces a `ScoreReport` with a blunt list of the worst features.
A simulation that scores 92 overall but has a 40 on click dwell is still
trivially separable by a detector that looks at click dwell.

## 10. Extending the engine

**Add a workflow.** Create a `WorkflowTemplate` in `planner/catalog.py`, add it
to `WORKFLOWS`, ensure every transition target exists, and give at least one
node an empty transition map. Add UI regions for any new application class.

**Add a persona trait.** Add the field to `models.Persona` with a default, set it
in `PersonaFactory.create`, and thread it into the relevant model. Prefer a
named RNG stream over a module-level `random` call.

**Add a feature.** Extend `extract_run_features` / `extract_telemetry_features`
and add a weight to `FEATURE_WEIGHTS`. Keep `MIN_SAMPLES` in mind.

**Add a backend.** Subclass `ActuationBackend`, implement `execute(op, **args)`,
and return a JSON-serialisable dict. Wrap it in `RecordingBackend` in tests.

## 11. Testing strategy

Tests are grouped by subsystem:

* `test_kinematics.py` — endpoint exactness, monotonicity, velocity peak,
  Fitts bounds, fatigue effects, tremor amplitude.
* `test_keyboard.py` — WPM calibration, typo/repair invariants, cadence.
* `test_circadian.py` — peak shape, lunch dip, thinning, fatigue, distraction.
* `test_planner.py` — DAG integrity, terminal paths, visit caps, policy.
* `test_metrics.py` — KS/Wasserstein edge cases, scaling, scoring bands.
* `test_runner.py` — end-to-end plans, determinism, clock monotonicity.
* `test_telemetry.py` — normalisation, DuckDB round-trip, projection.
* `test_actuation.py` — protocol, policy, dry-run/recording replay.
* `test_api.py` — FastAPI endpoints via `TestClient`.

CI runs `ruff`, `mypy`, and `pytest` on Linux, plus a Windows job that compiles
the .NET agent.
