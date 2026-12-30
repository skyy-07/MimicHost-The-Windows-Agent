# Settings and Preferences

MimicHost supports layered, validated TOML preferences for non-sensitive defaults across the CLI, FastAPI server, and operator dashboard.

## Precedence

Highest priority wins:

1. **Explicit CLI flags / API request fields**
2. **Project config** — `.mimichost.toml` (discovered by walking upward from the current directory, stopping at the nearest `.git` directory)
3. **User config** — `$XDG_CONFIG_HOME/mimichost/config.toml` or `~/.config/mimichost/config.toml`
4. **Built-in defaults**

On Python 3.11+, TOML parsing uses the standard-library `tomllib`. On Python 3.10, `tomli` is installed automatically. User config files are written atomically with `0o600` permissions on POSIX systems.

## Security & Safety Exclusions

Settings store **non-sensitive defaults only**. Both schema validation (`extra="forbid"`) and a recursive key check reject any attempt to store:

- **Secrets & auth**: `token`, `api_key`, `secret`, `password`, `credentials`, `authorization`, `extra_headers`, `headers`, `private_key` (as well as URLs with embedded `user:pass@` credentials or token query parameters in `perception.vision_url`).
- **Live actuation interlocks**: `live`, `arm`, `armed`, `allow`, `allow_launch`, `allowed_executables`, `kill_switch`, `spoof_parent`.
- **Consent & approval bypasses**: `consent`, `consent_ref`, `acknowledge_consent`, `authorised`, `authorized`, `require_authorised`, `approved`, `auto_approve`, `skip_approval`, `pre_approved`.

## CLI Commands

```bash
mimichost settings show [--json] [--sources]   # View effective settings and provenance
mimichost settings path                        # Print user and discovered project paths
mimichost settings get <section.key>           # Print one effective value
mimichost settings set <section.key> <value> [--scope user|project]
mimichost settings unset <section.key> [--scope user|project]
mimichost settings reset [--scope user|project] [--yes]
mimichost settings validate [--path <file.toml>]
```

Examples:

```bash
# Set a user-wide default session duration
mimichost settings set general.default_hours 1.5

# Override mining support threshold for the current repo
mimichost settings set mining.min_workflow_support 3 --scope project

# Inspect merged values and which layer supplied each one
mimichost settings show --sources

# Explicitly opt out of the privacy-safe redaction default for one mining run
mimichost mine --trace session.json --no-redact-text
```

## API Endpoints

- `GET /api/settings` — returns effective `settings`, per-key `sources`, layer `paths`, and `forbidden_keys`.
- `PATCH /api/settings` — body `{ "scope": "user" | "project", "values": { "<section.key>": <value> } }`. Returns HTTP `400` on validation or forbidden-key violations. When `scope="project"` and no project config file has been discovered yet, writes to `<cwd>/.mimichost.toml`. Passing `null` removes that override from the target layer.
- `POST /api/settings/reset` — body `{ "scope": "user" | "project" }`. Removes that layer file so defaults apply.

> [!WARNING]
> `/api/settings` endpoints do not implement authentication and assume the dashboard server is bound to loopback (`127.0.0.1`) on an authorised local host. Do not bind the server to a public or untrusted network interface.

The operator dashboard includes a **Settings** panel wired to these endpoints and initializes the Session controls from the effective defaults on load.

## Keys & Built-in Defaults

| Key | Default | Description |
| --- | --- | --- |
| `general.default_seed` | `20260101` | Cohort / simulation seed |
| `general.default_hours` | `2.0` | Default session length (hours) |
| `general.default_out_dir` | `"runs"` | Default output directory |
| `general.default_db_path` | `"data/telemetry.duckdb"` | Default DuckDB telemetry path |
| `general.desktop_width` | `1920` | Default virtual desktop width (px) |
| `general.desktop_height` | `1080` | Default virtual desktop height (px) |
| `general.include_distractions` | `true` | Enable micro-distractions |
| `general.baseline_seed` | `777` | Default synthetic baseline seed |
| `server.host` | `"127.0.0.1"` | Default dashboard bind host |
| `server.port` | `8000` | Default dashboard port |
| `server.max_runs_in_memory` | `64` | API in-memory run LRU cap |
| `server.max_personas_in_memory` | `256` | API in-memory persona LRU cap |
| `agent.port` | `8787` | Windows agent loopback port |
| `agent.replay_speed` | `0.0` | Default replay speed (`0` = disabled) |
| `office.pace` | `false` | Human-cadence pacing in `run-job` |
| `office.speed` | `1.0` | Step replay speed multiplier in `run-job` |
| `office.strict_templates` | `true` | Reject missing placeholders in job records |
| `office.local_ocr` | `false` | Local OCR fallback in `run-job` |
| `office.retry_max_attempts` | `3` | Bounded retries per office step |
| `office.popup_recover` | `true` | Safe allow-listed modal dismissal |
| `mining.idle_gap_s` | `30.0` | Idle gap to split trace chunks |
| `mining.min_workflow_support` | `2` | Minimum occurrences to emit a workflow |
| `mining.min_node_support` | `2` | Minimum node occurrences per cluster |
| `mining.min_edge_support` | `1` | Minimum edge occurrences per cluster |
| `mining.min_region_support` | `2` | Minimum UI target observations |
| `mining.min_sequence_length` | `2` | Minimum nodes per workflow segment |
| `mining.split_on_app_transition` | `false` | Split segments on app switches |
| `mining.redact_text` | `true` | Redact typed literal text in mined templates |
| `perception.local_ocr` | `false` | Enable local OCR fallback |
| `perception.ocr_lang` | `null` | Optional OCR language tag |
| `perception.vision_url` | `null` | Optional `http`/`https` vision endpoint (no credentials/tokens) |
| `perception.vision_model` | `null` | Optional vision model name |
| `perception.vision_timeout_s` | `30.0` | Vision endpoint request timeout (s) |
| `calibration.desktop_width` | `1920` | Calibration desktop width (px) |
| `calibration.desktop_height` | `1080` | Calibration desktop height (px) |
| `calibration.default_format` | `"auto"` | Default input format (`auto|plan|evtx|csv|jsonl`) |
