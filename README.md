<p align="center">
  <img src="docs/assets/banner.svg" alt="MimicHost — neuromorphic Windows telemetry and persona simulation" width="100%">
</p>

<p align="center">
  <a href="https://github.com/skyy-07/MimicHost-The-Windows-Agent/actions/workflows/ci.yml"><img src="https://github.com/skyy-07/MimicHost-The-Windows-Agent/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-0078D6" alt="Platform: Windows and Linux">
</p>

# MimicHost

**Neuromorphic Windows telemetry & persona simulation engine for cyber ranges.**

MimicHost generates the *behaviour* behind a Windows host, not just the logs. A
persona has a chronotype, a fatigue curve, a role, a typing rhythm, a pointer
tremor and a task backlog. The engine walks that persona through a working day,
turns every decision into a real motor trajectory, and emits a timeline that can
be replayed through a Windows agent or projected into Sysmon-shaped telemetry.

The design goal is simple: **a detector should not be able to tell a MimicHost
session from a real knowledge worker by looking at cadence alone.**

> [!WARNING]
> MimicHost sends real mouse and keyboard input when armed. Use it **only** on
> systems you own or are explicitly authorised to test. Unauthorised use may be
> illegal. See [docs/RESPONSIBLE_USE.md](docs/RESPONSIBLE_USE.md).

---

## What it does

| Layer | Question it answers |
| --- | --- |
| **Persona** | Who is working, when do they start, how tired are they, how fast do they type? |
| **Mining** | What task graphs, loops and UI regions recur in authorised session traces? |
| **Planner** | What task is next, how long does it run, when does attention wander? |
| **Kinematics** | How does the hand actually move to that button or key? |
| **Actuation** | How does the timeline become real input on a Windows desktop? |
| **Validation** | How close is the generated distribution to a reference corpus? |

The pipeline is deliberately one-directional:

```
persona ──► circadian rate ──► task policy ──► workflow DAG
                                                   │
                                                   ▼
                                        motor models (pointer, keyboard)
                                                   │
                                                   ▼
                                            RunPlan (timeline)
                                              │          │
                                    replay ───┘          └───► telemetry projection
                                       │                            │
                                 Windows agent                  EVTX / CSV / JSONL
                                                                    │
                                                              DuckDB + scoring
```

---

## Quick start (Linux / macOS, core engine)

Requires **Python 3.10+**.

```bash
git clone https://github.com/skyy-07/MimicHost-The-Windows-Agent.git
cd MimicHost-The-Windows-Agent

python -m venv .venv
source .venv/bin/activate
pip install -e ".[ui,analytics,dev]"

mimichost demo                 # persona -> simulation -> score, artefacts in runs/
mimichost personas             # print a deterministic cohort
pytest -q                      # 120 tests
```

`mimichost demo` is the fastest way to see the whole engine. It generates a
candidate session and a reference session from different seeds, compares their
feature distributions, and writes `runs/candidate.json`, `runs/reference.json`
and `runs/report.json`.

```text
Feature comparison
┏━━━━━━━━━━━━━━━━━━━━┳━━━━━━━┳━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃ feature            ┃ KS    ┃ p      ┃ W scaled ┃ cand median ┃ ref median ┃
┡━━━━━━━━━━━━━━━━━━━━╇━━━━━━━╇━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━┩
│ key_interval_ms    │ 0.044 │ 0.3312 │ 0.07     │ 192.2       │ 187.3      │
│ pointer_speed_px_s │ 0.059 │ 0.0283 │ 0.07     │ 1,238.0     │ 1,195.1    │
│ click_dwell_ms     │ 0.237 │ 0.2049 │ 0.18     │ 91.2        │ 100.8      │
│ task_duration_s    │ 0.278 │ 0.7890 │ 0.46     │ 191.9       │ 235.9      │
└────────────────────┴───────┴────────┴──────────┴─────────────┴────────────┘
81.8/100 — plausible; individual features remain detectable
```

## Windows agent (actuation)

The agent is a small .NET 8 Windows service that executes individual input
primitives. It does **not** contain the simulation logic.

```powershell
cd agent\MimicHost.Agent
dotnet build -c Release
.\bin\Release\net8.0-windows\MimicHost.Agent.exe `
    --allow chrome.exe `
    --allow outlook.exe `
    --token "a-long-random-secret"
```

Then, from the simulation host:

```bash
mimichost simulate --hours 2 --live --arm --speed 1 \
    --allow chrome.exe --allow outlook.exe \
    --token "a-long-random-secret"
```

Without `--arm` the CLI refuses to drive a live host. Without an explicit
`--allow` entry the agent refuses to launch a process. See
[docs/ACTUATION.md](docs/ACTUATION.md) for the protocol and safety model.

## Dashboard

```bash
mimichost serve --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

The dashboard exposes the same deterministic engine through a FastAPI backend:

```
GET  /api/health
GET  /api/personas?seed=20260101&count=6
POST /api/simulate      {persona_id, seed, hours, day, include_distractions}
POST /api/score         {run_id, baseline_run_id?}
GET  /api/demo?hours=2&seed=20260101
GET  /api/runs
GET  /api/settings
PATCH /api/settings     {scope: "user"|"project", values: {...}}
POST /api/settings/reset {scope: "user"|"project"}
```

## CLI overview

| Command | Purpose |
| --- | --- |
| `mimichost personas` | Generate a cohort and its communication graph. |
| `mimichost fit-persona` | Fit a consented, privacy-preserving persona profile from telemetry. |
| `mimichost simulate` | Simulate a session (from `--persona` or `--profile`); optionally replay at `--speed`. |
| `mimichost run-job` | Execute a closed-loop office workflow over CSV/Excel/ticket/email jobs (dry-run by default, `--live --arm` on Windows). |
| `mimichost mine` | Mine workflow DAG templates and UI target maps from authorised session traces into reviewable JSON (`draft` by default). |
| `mimichost learn` | Run a validation-gated self-learning cycle over accumulated authorised traces, staging only improved draft models. |
| `mimichost review-mined` | Inspect, approve, or reject mined workflow and UI target map artifacts. |
| `mimichost run-mined` | Simulate (and optionally replay) explicitly approved mined workflows and UI target maps. |
| `mimichost score` | Compare a plan against a reference plan or synthetic baseline. |
| `mimichost ingest` | Normalise EVTX / CSV / JSONL into DuckDB. |
| `mimichost export-telemetry` | Project a plan onto Sysmon-shaped events. |
| `mimichost demo` | Full persona -> simulation -> score demonstration. |
| `mimichost serve` | Dashboard and JSON API. |
| `mimichost settings` | Manage layered user/project preferences (`show`, `path`, `get`, `set`, `unset`, `reset`, `validate`). |

## Workflow mining

MimicHost can extract recurring multi-app workflows, loops, and normalised UI
regions from authorised session traces into reviewable JSON data artifacts
(never generated Python code):

```bash
# 1. Mine an authorised trace into draft JSON artifacts
mimichost mine --trace tests/fixtures/invoice_session.json --out-dir runs/mined

# 2. Inspect, then explicitly approve (or --reject)
mimichost review-mined --path runs/mined
mimichost review-mined --path runs/mined --approve --reviewer alice --note "verified DAG"

# 3. Simulate (and optionally replay) the approved artifacts
mimichost run-mined --artifacts runs/mined --hours 0.5 --out runs/mined_plan.json
```

Output layout:

```text
runs/mined/
  manifest.json             bundle metadata, config, stats, and approval record
  ui_map.json               normalised UI regions with UIA/OCR/vision labels & support
  workflows/<id>.json       mined WorkflowTemplate DAG, loops, confidence & approval
```

Extraction is deterministic for a given trace and `MiningConfig`, rejects
unauthorised traces by default (`authorised: true` required), and filters
one-off noise via `--min-support`, `--min-node-support`, `--min-edge-support`,
and `--min-region-support`. Every artifact starts as `draft` and
`run-mined` / `load_mined_catalog()` refuse to load or execute unapproved,
rejected, or structurally invalid templates. Live replay still requires
`--live --arm` and explicit `--allow` entries.

`RecordingBackend` can emit compatible session traces alongside its existing
JSONL command log by passing `session_trace=<path>` (and optionally wiring
`GroundingResolver(on_resolved=recording.record_perception)`).

### Self-learning loop

`mimichost learn` adds a champion/challenger online learning cycle on top of the
deterministic miner. It ingests authorised traces into a workspace library,
holds out whole sessions, searches a small mining-config grid, scores each
challenger on held-out sequence/target coverage, and promotes it only if it
beats the current model without regressing coverage:

```bash
mimichost learn --workspace runs/learning \
    --trace traces/a.json --trace traces/b.json \
    --trace traces/c.json --trace traces/d.json

# Always staged as a draft — review before execution
mimichost review-mined --path runs/learning/current --approve --reviewer alice
mimichost run-mined --artifacts runs/learning/current --hours 0.5 --out runs/learned_plan.json
```

Stored learning traces are redacted by default (`type_text` and character
keystroke runs become `{input_text}`). Promotion never inherits approval,
archives the previous current bundle first, and leaves execution behind the
existing approval gate. See [docs/SELF_LEARNING.md](docs/SELF_LEARNING.md) for
the algorithm, metrics, workspace layout, and privacy notes.

> [!WARNING]
> `RecordingBackend` session traces contain raw typed text, window titles, and
> UIA/OCR labels by default (unless `--redact-text` is used when mining, which
> only redacts typed text in mined workflow templates). Store and handle session
> traces under the same authorisation and privacy rules as screenshots — see
> [docs/RESPONSIBLE_USE.md](docs/RESPONSIBLE_USE.md).

## Scoring

Every feature is compared with two non-parametric statistics:

* **Kolmogorov–Smirnov** — maximum distance between empirical CDFs, with a
  p-value from the asymptotic Kolmogorov distribution.
* **Wasserstein-1** — earth-mover distance, scaled by the *pooled within-group
  IQR* so that a 20 ms shift in click dwell and a 20 s shift in task duration are
  not treated as equivalent.

Features with fewer than 8 samples are excluded. Scores are weighted by how much
evidence a detector actually gets from each feature (keystroke intervals and
process inter-arrival weigh most). The composite **Turing score** is:

```text
feature_score = 100 · exp(-min(6, scaled_distance)) · reliability
reliability   = 0.5 + 0.5 · min(1, n / 30)
turing_score  = Σ(weight · feature_score) / Σ(weight)
```

Verdict bands: `≥ 85` indistinguishable at this feature set, `≥ 70` plausible
but individually detectable, `≥ 55` suspicious, below that detectable.

## Documentation

| Document | Contents |
| --- | --- |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Data flow, single clock, determinism, models, scoring, extension points. |
| [CALIBRATION.md](docs/CALIBRATION.md) | Fitting consented persona profiles, CLI/API usage, bounds, fallbacks, privacy. |
| [ACTUATION.md](docs/ACTUATION.md) | Wire protocol, Windows agent, input backends, safety interlocks, troubleshooting. |
| [PERCEPTION.md](docs/PERCEPTION.md) | UIA/OCR/vision grounding, screen-state verification, optional dependencies, privacy. |
| [OFFICE_RUNNER.md](docs/OFFICE_RUNNER.md) | Structured job inputs, closed-loop office workflows, retries/popups/pacing, reports. |
| [WORKFLOWS.md](docs/WORKFLOWS.md) | Workflow DAG authoring, action kinds, UI regions, content placeholders. |
| [SELF_LEARNING.md](docs/SELF_LEARNING.md) | Validation-gated self-learning loop: algorithm, metrics, workspace, safety/privacy. |
| [SETTINGS.md](docs/SETTINGS.md) | Layered user/project TOML preferences, precedence, CLI/API, and forbidden keys. |
| [RESPONSIBLE_USE.md](docs/RESPONSIBLE_USE.md) | Authorised use, prohibited use, safety controls, data handling. |
| [agent/MimicHost.Agent/README.md](agent/MimicHost.Agent/README.md) | Build and run the .NET 8 Windows agent. |

## Repository layout

```
src/mimichost/
  models.py            pydantic models: Persona, RunPlan, InputEvent, ScoreReport
  settings.py          layered TOML settings (override > project > user > defaults)
  persona/             circadian intensity, fatigue, persona/cohort generation
  mining/              authorised session traces, deterministic DAG/UI miner, approval gate
  learning/            validation-gated self-learning loop (champion/challenger miner tuning)
  planner/             UI region map, workflow DAGs, softmax task policy, approved mined loader
  kinematics/          minimum-jerk, WindMouse, tremor, Fitts pointer, QWERTY typing
  runner.py            single-clock integration of every subsystem
  actuation/           protocol, replay, safety policy, dry-run/agent/recording backends
  perception/          UIA/OCR/vision grounding, trajectories, screen-state verification
  office/              structured job loaders, declarative workflows, closed-loop runner
  telemetry/           EVTX/CSV/JSONL normalisation, DuckDB store, KS/Wasserstein metrics
  server/              FastAPI app + static dashboard
  cli.py               Typer entry point
agent/MimicHost.Agent/ .NET 8 Windows actuation agent (SendInput / Interception)
examples/office/       sample invoice workflow and CSV job batch
tests/                 tests across kinematics, mining, planner, metrics, actuation, perception, office, API
docs/                  architecture, actuation, responsible use, workflow authoring
```

## Design principles

1. **One clock.** The runner owns `_elapsed_ms`; wall-clock time is derived from
   it. Sub-models emit absolute run-relative timestamps, so no component can
   drift out of sync.
2. **Named RNG streams.** `Seeded.stream("typing")`, `"pointer"`, `"policy"`, …
   Adding a draw to one module never shifts another module's sequence. Runs are
   reproducible from `(persona seed, run seed)`.
3. **Motor output, not durations.** A task takes as long as the generated mouse
   and keyboard events take. There is no separately estimated duration to decay.
4. **Legitimate mechanisms only.** Real application launches, normal input APIs,
   documented Windows behaviour. No process injection, no security-product
   tampering, no credential access, no malware capability.
5. **Default deny.** Process launch is off unless both the Python safety policy
   and the agent policy allow a named executable; live replay requires `--arm`;
   workflow mining rejects unauthorised traces and loaders refuse unapproved or
   invalid mined templates.

## Limitations

* Raw `.evtx` parsing requires `python-evtx`; on analyst workstations the CSV
  export path from EvtxECmd is the practical route.
* The C# agent targets `net8.0-windows` and is not built in the Linux CI job;
  a separate Windows CI job compiles it.
* The corpus comparison is only as good as the reference. A synthetic reference
  measures *self-consistency*, not fidelity to a specific organisation.
* Parent-process spoofing (`--spoof-parent`) is a documented Windows facility,
  but it is deliberately opt-in and logged; see the actuation guide.

## References and prior art

MimicHost builds on ideas from CMU SEI **GHOSTS**, the **Interception** driver,
**WindMouse**, the OTRF **Security-Datasets** corpus, and Microsoft **SimuLand**.
It is an independent implementation and is not affiliated with those projects.

## Contributing

Issues and pull requests are welcome. Before opening a PR:

```bash
make check        # ruff + mypy + pytest
```

Keep new behaviour behind the existing models, add a test for every new
invariant, and do not add capabilities that fall outside
[RESPONSIBLE_USE.md](docs/RESPONSIBLE_USE.md). For the Windows agent, build with
`dotnet build agent/MimicHost.Agent -c Release`.

## Security

MimicHost is a lab tool, not a hardened service. The agent speaks unencrypted
JSON over loopback TCP by default. Do not expose it to an untrusted network.
Report safety or security concerns privately to the maintainers rather than
opening a public issue with exploit details.

## License

Apache-2.0. See [LICENSE](LICENSE).
