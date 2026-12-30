<p align="center">
  <img src="docs/assets/banner.svg" alt="MimicHost — neuromorphic Windows telemetry and persona simulation" width="100%">
</p>

<p align="center">
  <a href="https://github.com/skyy-07/MimicHost-The-Windows-Agent/actions/workflows/ci.yml"><img src="https://github.com/skyy-07/MimicHost-The-Windows-Agent/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/.NET-8.0--windows-512BD4" alt=".NET 8 Windows Agent">
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-0078D6" alt="Platform: Windows and Linux">
</p>

# MimicHost

**Neuromorphic Windows telemetry & persona simulation engine for cyber ranges.**

MimicHost generates the *behaviour* behind a Windows host, not just the logs. A
persona has a chronotype, a fatigue curve, a role, a typing rhythm, a pointer
tremor and a task backlog. The engine walks that persona through a working day,
turns every decision into a real motor trajectory, and emits a timeline that can
be replayed through a Windows agent or projected into Sysmon-shaped telemetry.
It can also calibrate persona models from consented telemetry, mine and
self-learn workflows from authorised session traces, and execute closed-loop
office jobs grounded via UI Automation, local OCR, and optional vision models.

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
| **Persona & Calibration** | Who is working, when do they start, how tired are they, or what parameters fit consented telemetry? |
| **Mining & Self-Learning** | What task graphs, loops, and UI regions recur in authorised traces, and do they improve held-out coverage? |
| **Planner** | What task is next, how long does it run, when does attention wander? |
| **Kinematics** | How does the hand actually move to that button or key? |
| **Perception & Office Runner** | How are real UI targets grounded via UIA/OCR/vision, verified across transitions, and driven from structured jobs? |
| **Actuation** | How does a timeline or office task become real input on a Windows desktop? |
| **Settings & Dashboard** | How are non-sensitive defaults layered across TOML configs and exposed via CLI, API, and UI? |
| **Validation** | How close is the generated distribution to a reference corpus? |

The pipeline keeps the deterministic simulation core decoupled from live OS actuation:

```text
consented telemetry ──► fit-persona ──► PersonaProfile ──► Persona
                                                             │
authorised traces ──► mine / learn ──► approval gate ───────┼──► circadian rate ──► task policy ──► workflow DAG
  ▲                                                          │                                             │
  │ (RecordingBackend session traces)                        │                                             ▼
  └──────────────────────────────────────────────┐           │                                  motor models (pointer, keyboard)
                                                 │           │                                             │
structured jobs (CSV / XLSX / JSON / EML)        │           │                                             ▼
  └──► run-job (observe → decide → act → verify) ┼───────────┼──────────────────────────────────────► RunPlan (timeline)
         │                                       │           │                                         │            │
         └──► UIA / OCR / Vision grounding ──────┴──► replay ┴────────────────────────┐       replay ──┘            └──► telemetry projection
                                                                                      │                                    │
                                                                                      ▼                              EVTX / CSV / JSONL
                                                                             .NET 8 Windows agent                          │
                                                                        (input, UIA, capture, windows)               DuckDB + scoring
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
pytest -q                      # run the Python test suite
```

Optional extras in `pyproject.toml`:

* `ui` — FastAPI dashboard and Uvicorn server (`fastapi`, `uvicorn`)
* `analytics` — DuckDB telemetry store (`duckdb`)
* `vision` — pixel-MAE frame diffing and `pytesseract` OCR (`pillow`, `pytesseract`)
* `windows` — Windows-native `pywin32` and `python-evtx` helpers
* `dev` — `pytest`, `pytest-cov`, `ruff`, `mypy`, `pillow`
* `all` — installs `ui,analytics,vision,dev`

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

## Windows agent (actuation & UI inspection)

The agent is a minimal .NET 8 Windows service (`net8.0-windows`) that executes
input, window, screenshot, and Windows UI Automation (UIA) primitives over
newline-delimited JSON on loopback TCP (default port `8787`). It does **not**
contain the simulation logic and enables **PerMonitorV2 DPI awareness** at
startup so screenshots, UIA rectangles, and `SendInput` all share physical
desktop coordinates.

```powershell
cd agent\MimicHost.Agent
dotnet build -c Release
dotnet test ..\MimicHost.Agent.Tests\MimicHost.Agent.Tests.csproj -c Release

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

Supported wire operations include `hello`, `ping`, `capabilities`, `move`,
`button`, `wheel`, `key`, `text`, `launch`, `focus`, `windows`,
`active_window`, `screenshot`, `ui_tree`, `ui_find`, `ui_invoke`,
`ui_set_text`, `sleep`, and `abort`. Client sessions use generation-isolated
cancellation and `TimeProvider`-backed non-blocking `sleep` handling.

Without `--arm` the CLI refuses to drive a live host (exit code `2`). Without
an explicit `--allow` entry both Python and the agent refuse to launch a process.
See [docs/ACTUATION.md](docs/ACTUATION.md) and
[agent/MimicHost.Agent/README.md](agent/MimicHost.Agent/README.md) for the
protocol and safety model.

## Persona calibration (`fit-persona`)

MimicHost can fit a versioned, privacy-preserving `PersonaProfile` (`schema_version = "1.0.0"`)
from consented `RunPlan` JSON files or normalised EVTX / CSV / JSONL captures:

```bash
# Fit a profile (explicit consent reference and acknowledgement required)
mimichost fit-persona \
  --input session_train.json \
  --out runs/persona.json \
  --consent-ref "CONSENT-2026-042" \
  --acknowledge-consent

# Simulate directly from the calibrated profile
mimichost simulate --profile runs/persona.json --hours 2 --out runs/candidate.json
```

Calibration fits layout-adjusted keyboard timing (`keyboard_intercept_ms`,
`digraph_sigma`, `baseline_wpm`, typo/repair rates), Fitts' law pointer
parameters (`fitts_a_ms`, `fitts_b_ms`, `click_dwell_ms`, `overshoot_rate`),
FFT physiological tremor (`tremor_amplitude`, `tremor_frequency_hz`), known
`AppKind` usage weights/dwells, and circadian schedule/attention parameters,
applying MAD outlier trimming, `CALIBRATION_BOUNDS`, and safe fallbacks when
samples are sparse.

* **Consent gate**: missing `--consent-ref` or `--acknowledge-consent` fails
  immediately (`ConsentRequiredError`, exit code `2`).
* **Privacy invariant**: only aggregate numeric stats, known `AppKind` usage,
  diagnostics, and an anonymised `source_id` (`sha256:...`) are stored.
  `FORBIDDEN_CONTENT_KEYS` recursively blocks raw text, keystrokes, bigrams,
  window titles, URLs, command lines, usernames, hostnames, paths, and unknown
  executables on both save and load.

See [docs/CALIBRATION.md](docs/CALIBRATION.md) for bounds, fallback values, and
the Python API (`fit_persona`, `fit_persona_from_paths`, `SimulationRunner.from_profile`).

## Perception, OCR & screen-state verification

Desktop applications (Electron canvases, PDF viewers, Citrix/RDP, legacy Win32)
often expose incomplete UIA trees. `mimichost.perception` combines native UIA
with local OCR and opt-in vision fallback:

1. **Three-tier target grounding (`GroundingResolver`)**: tries `ui_find()`
   first, falls back to local OCR over `screenshot()` PNGs (`WindowsOcrEngine`
   via WinRT `Windows.Media.Ocr` on Windows 10/11, or `TesseractOcrEngine` via
   `pytesseract` / `tesseract` CLI), and optionally queries an OpenAI-compatible
   multimodal endpoint (`VisionEndpointClient`, stdlib `urllib.request`, e.g.
   local Ollama or vLLM).
2. **Grounded kinematics (`GroundedPointerController`)**: converts resolved pixel
   bounding boxes into normalised coordinates and moves the cursor along
   minimum-jerk / WindMouse trajectories from `kinematics/pointer.py`.
3. **Fail-closed transition checks (`ScreenStateVerifier`)**: inspects
   `APP_LAUNCH`, `APP_SWITCH`, and `MARK` boundaries (and office steps) for
   unexpected modal dialogs, error banners, loading spinners, expected/absent
   text, and pixel-MAE (when Pillow is installed) or byte-hash frame diffs.
   Failed checks raise `ScreenStateTransitionError` by default before the next
   step is dispatched.

See [docs/PERCEPTION.md](docs/PERCEPTION.md) for configuration and screenshot
egress rules.

## Closed-loop office runner (`run-job`)

`mimichost run-job` executes declarative JSON office workflows over structured
work items in an `observe -> decide -> act -> verify` loop. It is dry-run by
default so workflows, templates, and job files can be validated safely before
arming live input:

```bash
# Dry-run validation against sample invoice workflow and CSV batch
mimichost run-job \
  --workflow examples/office/invoice_workflow.json \
  --jobs examples/office/invoices.csv \
  --speed 0 \
  --out runs/office-report.json

# Armed Windows run with persona pacing, local OCR, and kill switch
mimichost run-job \
  --workflow examples/office/invoice_workflow.json \
  --jobs examples/office/invoices.csv \
  --live --arm --allow notepad.exe \
  --kill-switch C:\range\STOP --speed 1 --pace --local-ocr
```

* **Supported job inputs**: CSV/TSV, JSON/JSONL ticket queues, Excel
  `.xlsx`/`.xlsm` (read via stdlib without `openpyxl`), and `.eml` files or
  directories. Fields populate `{field}` / `{{field}}` templates with strict
  missing-field errors (`strict_templates=True`).
* **Safety & recovery**: bounded pre-action retries with exponential backoff
  (never re-running post-action steps on verification failure unless explicitly
  idempotent), allow-listed safe popup dismissal (`OK`, `Continue`, `Close`,
  `Dismiss` — never dismissing delete/overwrite/confirm/auth dialogs), kill
  switch checks throughout, and optional `--session-trace` /
  `--learning-workspace` capture.

See [docs/OFFICE_RUNNER.md](docs/OFFICE_RUNNER.md).

## Workflow mining & self-learning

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
unauthorised traces by default (`authorised: true` required), redacts typed
text in mined templates by default on the CLI (`--no-redact-text` to disable),
and filters one-off noise via `--min-support`, `--min-node-support`,
`--min-edge-support`, and `--min-region-support`. Every artifact starts as
`draft`, and `run-mined` / `load_mined_catalog()` refuse to load or execute
unapproved, rejected, or structurally invalid templates. Live replay still
requires `--live --arm` and explicit `--allow` entries.

`RecordingBackend` (and `--session-trace` / `--learning-workspace` on
`simulate`, `run-job`, and `run-mined`) emits structured authorised session
traces enriched with mouse moves and grounded target observations alongside its
JSONL command log.

### Self-learning loop

`mimichost learn` adds a deterministic champion/challenger online learning loop
on top of the miner. It ingests authorised traces into a workspace library,
holds out whole sessions via a stable hash split, searches a `MiningConfig`
grid, evaluates candidates on held-out sequence/target coverage with a parsimony
penalty, and promotes only when a challenger beats the champion without
regressing coverage:

```bash
# Batch cycle over accumulated authorised traces
mimichost learn --workspace runs/learning \
    --trace traces/a.json --trace traces/b.json \
    --trace traces/c.json --trace traces/d.json

# Or watch a directory for arriving session traces in loop mode
mimichost learn --watch runs/inbox --pattern "*.session.json" \
    --poll-seconds 2 --workspace runs/learning

# Always staged as a draft — review before execution
mimichost review-mined --path runs/learning/current --approve --reviewer alice
mimichost run-mined --artifacts runs/learning/current --hours 0.5 --out runs/learned_plan.json
```

Stored learning traces are redacted by default (`type_text` and character
keystroke runs become `{input_text}`). Promotion archives the previous
`current/` bundle first, never inherits approval, and leaves execution behind
the existing `review-mined --approve` gate. See
[docs/SELF_LEARNING.md](docs/SELF_LEARNING.md) for the algorithm, metrics,
workspace layout, and watch-mode options.

> [!WARNING]
> Raw `RecordingBackend` session traces contain typed text, window titles, and
> UIA/OCR labels by default (unless redacted during mining or by
> `mimichost learn`). Store and handle session traces under the same
> authorisation and privacy rules as screenshots — see
> [docs/RESPONSIBLE_USE.md](docs/RESPONSIBLE_USE.md).

## Dashboard & layered settings

```bash
mimichost serve --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000
```

The operator console provides interactive Session, Persona, Activity profile,
Turing score, Run summary, Timeline, and Settings panels backed by a FastAPI API:

```text
GET   /api/health
GET   /api/personas?seed=20260101&count=6
POST  /api/simulate       {persona_id?, seed?, run_seed?, hours?, day?, include_distractions?}
POST  /api/score          {run_id, baseline_run_id?, baseline_seed?, baseline_hours?}
GET   /api/demo?hours=2&seed=20260101
GET   /api/runs
GET   /api/settings
PATCH /api/settings       {scope: "user"|"project", values: {...}}
POST  /api/settings/reset {scope: "user"|"project"}
```

### Layered settings (`mimichost settings`)

Non-sensitive defaults can be persisted in TOML and resolved with strict
precedence: **explicit CLI / API overrides > project `.mimichost.toml` (walking
upward to `.git`) > user `~/.config/mimichost/config.toml` (`$XDG_CONFIG_HOME`) >
built-in defaults**.

```bash
mimichost settings show --sources
mimichost settings set general.default_hours 1.5
mimichost settings set mining.min_workflow_support 3 --scope project
mimichost settings validate
```

Settings validation (`extra="forbid"` plus recursive `FORBIDDEN_SETTINGS_KEYS`
and URL credential checks) strictly rejects tokens, API keys, secrets, `live`,
`arm`, executable allow-lists, `kill_switch`, `spoof_parent`, and consent or
approval bypass flags so config files can never weaken safety interlocks. Note
that `/api/settings` assumes the dashboard is bound to local loopback
(`127.0.0.1`). See [docs/SETTINGS.md](docs/SETTINGS.md).

## CLI overview

| Command | Purpose |
| --- | --- |
| `mimichost version` | Print the installed MimicHost version. |
| `mimichost personas` | Generate a cohort and its communication graph. |
| `mimichost fit-persona` | Fit a consented, privacy-preserving `PersonaProfile` from telemetry. |
| `mimichost simulate` | Simulate a session (from `--persona` or `--profile`); optionally replay and record session traces. |
| `mimichost run-job` | Execute a closed-loop office workflow over CSV/TSV/JSON/JSONL/XLSX/EML jobs (dry-run by default). |
| `mimichost mine` | Mine workflow DAG templates and UI target maps from authorised session traces into reviewable JSON (`draft` by default). |
| `mimichost learn` | Run validation-gated self-learning cycles (`--trace` or `--watch`), staging only improved `draft` models. |
| `mimichost review-mined` | Inspect, approve, or reject mined workflow and UI target map artifacts. |
| `mimichost run-mined` | Simulate (and optionally replay) explicitly approved mined workflows and UI target maps. |
| `mimichost score` | Compare a plan against a reference plan or synthetic baseline. |
| `mimichost ingest` | Normalise EVTX / CSV / JSONL into DuckDB. |
| `mimichost export-telemetry` | Project a plan onto Sysmon-shaped events. |
| `mimichost demo` | Full persona -> simulation -> score demonstration. |
| `mimichost serve` | Dashboard and JSON API. |
| `mimichost settings` | Manage layered user/project TOML preferences (`show`, `path`, `get`, `set`, `unset`, `reset`, `validate`). |

## Scoring

Every feature with at least 8 samples (`MIN_SAMPLES = 8`) is compared with two
non-parametric statistics implemented in NumPy:

* **Kolmogorov–Smirnov** — maximum distance between empirical CDFs, with a
  p-value from the asymptotic Kolmogorov distribution (Stephens correction).
* **Wasserstein-1** — exact earth-mover distance integrated over ECDF intervals,
  scaled by `scale_estimate` (the mean of each group's own IQR) so a 20 ms
  shift in click dwell and a 20 s shift in task duration are comparable even
  when distributions do not overlap.

Scores are weighted by detector evidence (keystroke intervals and process
inter-arrival weigh most) and sample-size reliability (`reliability_floor = 30`).
The composite **Turing score** is:

```text
feature_score = 100 · exp(-min(6, wasserstein_scaled)) · (0.5 + 0.5 · min(1, ks_pvalue / 0.05))
reliability   = min(1, sqrt(max(1, min(n_ref, n_cand)) / 30))
turing_score  = Σ(weight · reliability · feature_score) / Σ(weight · reliability)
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
| [SELF_LEARNING.md](docs/SELF_LEARNING.md) | Validation-gated self-learning loop: algorithm, metrics, watch mode, safety/privacy. |
| [SETTINGS.md](docs/SETTINGS.md) | Layered user/project TOML preferences, precedence, CLI/API, and forbidden keys. |
| [RESPONSIBLE_USE.md](docs/RESPONSIBLE_USE.md) | Authorised use, prohibited use, safety controls, data handling. |
| [agent/MimicHost.Agent/README.md](agent/MimicHost.Agent/README.md) | Build and run the .NET 8 Windows agent. |

## Repository layout

```text
src/mimichost/
  models.py              pydantic contracts: Persona, RunPlan, InputEvent, ScoreReport
  settings.py            layered TOML settings (override > project > user > defaults)
  persona/               circadian intensity, fatigue, cohort generator, profile/calibration
  mining/                authorised session traces, deterministic DAG/UI miner, approval gate
  learning/              validation-gated self-learning loop (champion/challenger tuning)
  planner/               UI region map, workflow DAGs, softmax policy, approved mined loader
  kinematics/            minimum-jerk, WindMouse, tremor, Fitts pointer, QWERTY typing
  runner.py              single-clock integration of every subsystem
  actuation/             protocol, replay, safety policy, dry-run/agent/recording backends
  perception/            UIA/OCR/vision grounding, trajectories, screen-state verification
  office/                structured job loaders, declarative workflows, closed-loop runner
  telemetry/             EVTX/CSV/JSONL normalisation, DuckDB store, KS/Wasserstein metrics
  server/                FastAPI app + static operator dashboard
  cli.py                 Typer entry point
agent/
  MimicHost.Agent/       .NET 8 Windows actuation agent (SendInput/Interception, UIA, capture, DPI)
  MimicHost.Agent.Tests/ automated xUnit tests for policy, server lifecycle, and launchers
examples/office/         sample invoice workflow and CSV job batch
tests/                   Python tests (kinematics, mining, learning, calibration, perception,
                         office, settings, planner, metrics, actuation, telemetry, CLI, API)
                         plus tests/fixtures/invoice_session.json
docs/                    architecture, calibration, actuation, perception, office, workflows,
                         self-learning, settings, and responsible use guides
```

## Design principles

1. **One clock.** `SimulationRunner` owns `_elapsed_ms`; wall-clock time is
   derived from it. Sub-models emit absolute run-relative timestamps, so no
   component can drift out of sync.
2. **Named RNG streams.** `Seeded.stream("typing")`, `"pointer"`, `"policy"`, …
   Adding a draw to one module never shifts another module's sequence. Runs are
   reproducible from `(persona.seed, run_seed)`.
3. **Motor output, not durations.** A task takes as long as the generated mouse
   and keyboard events take. There is no separately estimated duration to decay.
4. **Legitimate mechanisms only.** Real application launches, documented Windows
   input/UIA APIs, ordinary desktop behaviour. No process injection, no
   security-product tampering, no credential access, no malware capability.
5. **Default deny & privacy-preserving.** Process launch is off unless both the
   Python safety policy and the agent policy allow a named executable; live
   replay requires `--arm`; calibration requires explicit consent and strips raw
   content keys; workflow mining/learning reject unauthorised traces and refuse
   unapproved or invalid templates; TOML settings reject secrets and safety
   interlocks.

## Limitations

* Raw `.evtx` parsing requires `python-evtx`; on analyst workstations the CSV
  export path from EvtxECmd is the practical route.
* The C# agent targets `net8.0-windows` and `WindowsOcrEngine` uses WinRT
  `Windows.Media.Ocr` (Windows 10/11); Linux hosts run the Python core and can
  use `TesseractOcrEngine` or `DryRunBackend`.
* The corpus comparison is only as good as the reference. A synthetic reference
  measures *self-consistency*, not fidelity to a specific organisation.
* Parent-process spoofing (`--spoof-parent`) is a documented Windows facility,
  but it is deliberately opt-in and logged; see [docs/ACTUATION.md](docs/ACTUATION.md).
* Calibration currently buckets timezone-aware timestamps in **UTC** (see
  [docs/CALIBRATION.md](docs/CALIBRATION.md)), and the self-learning workspace
  is single-writer (run one learning cycle at a time).

## References and prior art

MimicHost builds on ideas from CMU SEI **GHOSTS**, the **Interception** driver,
**WindMouse**, the OTRF **Security-Datasets** corpus, and Microsoft **SimuLand**.
It is an independent implementation and is not affiliated with those projects.

## Contributing

Issues and pull requests are welcome. Before opening a PR:

```bash
make check        # ruff check src tests + mypy src + pytest
```

On Windows, build and test the .NET 8 agent as well:

```powershell
dotnet build agent\MimicHost.Agent -c Release
dotnet test agent\MimicHost.Agent.Tests\MimicHost.Agent.Tests.csproj -c Release
```

CI (`.github/workflows/ci.yml`) runs `ruff`, `mypy`, and `pytest --cov=mimichost`
across Python 3.10–3.13 on Linux, builds sdist/wheel packages, and builds,
tests, and publishes `MimicHost.Agent` (`win-x64`) on Windows. Keep new
behaviour behind the existing models, add a test for every new invariant, and
do not add capabilities that fall outside [RESPONSIBLE_USE.md](docs/RESPONSIBLE_USE.md).

## Security

MimicHost is a lab tool, not a hardened service. The agent speaks unencrypted
JSON over loopback TCP by default and `/api/settings` is unauthenticated; do not
expose either to an untrusted network. Report safety or security concerns
privately to the maintainers rather than opening a public issue with exploit
details.

## License

Apache-2.0. See [LICENSE](LICENSE).
