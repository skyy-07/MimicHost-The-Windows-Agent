# Closed-loop office task runner

`mimichost run-job` executes a declarative office workflow once per structured
work item (CSV/TSV rows, JSON/JSONL tickets, Excel rows, or `.eml` messages).
Each step runs a closed loop:

```text
observe  ->  decide  ->  act  ->  verify
```

* **observe** — checks foreground focus and captures a pre-action frame when
  screen verification is enabled.
* **decide** — resolves the target via UI Automation, local OCR, or an opt-in
  vision endpoint; the step template is rendered from the current job record.
* **act** — launches/focuses windows, sets text via UIA `ValuePattern`, clicks
  through `GroundedPointerController` (human-like pointer paths), types with
  either OS Unicode text or persona-keystroke pacing, sends keys/hotkeys,
  scrolls, or waits.
* **verify** — checks the expected text, loading state, dialogs and error
  banners before advancing.

The runner reuses the existing safety model: launches are default-deny and
must be allow-listed, live execution requires `--arm`, a kill-switch file is
checked throughout, and event/duration limits apply. It never bypasses
`SafetyPolicy`.

## Quick start (dry run)

Dry run uses `DryRunBackend` and synthetic perception, so it validates the
workflow, templates and job files without sending any input or taking
screenshots.

```bash
mimichost run-job \
  --workflow examples/office/invoice_workflow.json \
  --jobs examples/office/invoices.csv \
  --speed 0 \
  --out runs/office-report.json
```

## Live execution (Windows, armed)

```powershell
mimichost run-job `
  --workflow examples\office\invoice_workflow.json `
  --jobs examples\office\invoices.csv `
  --live --arm `
  --allow notepad.exe `
  --kill-switch C:\range\STOP `
  --speed 1 `
  --pace
```

Start `MimicHost.Agent.exe` with the same `--allow` and `--token` first (see
`docs/ACTUATION.md`). Without `--arm`, or without an explicit `--allow` entry
for every launched executable, the runner refuses or denies the launch.

## Job inputs

| Source | Format | Notes |
| --- | --- | --- |
| CSV / TSV | Header row + rows | UTF-8 with optional BOM; blank rows skipped. |
| Tickets | JSON list/object (`jobs`/`records`/`items`) or JSONL | Each item is an object; nested lists/dicts are stored as JSON text. |
| Excel | `.xlsx` / `.xlsm` | Read with the standard library (no openpyxl); pick a sheet with `sheet=` in the Python API. Shared strings, inline strings and booleans are supported. |
| Email | `.eml` file or directory of `.eml` | Fields: `message_id`, `from`, `to`, `cc`, `subject`, `date`, `body`, `id`. |

A record uses `id`, `job_id` or `record_id` as its identifier when present;
duplicates and missing ids get deterministic suffixes (`A-2`, `row-3`).
Field values are available to workflow templates as `{field}` or `{{field}}`.
Referencing a missing field fails that step with `template_error` rather than
typing a literal placeholder into a business system.

## Workflow JSON

See `examples/office/invoice_workflow.json`. A workflow contains an `id`,
optional `window` to keep focused, optional `apps` mapping (app alias to
executable), and ordered `steps`. Step kinds:

`launch`, `focus`, `click`, `invoke`, `set_text`, `type_text`, `press_key`,
`hotkey`, `wait`, `wait_window`, `wait_element`, `verify`, `scroll`.

Targets use `TargetConfig` fields (`name`, `automation_id`, `control_type`,
`label`, `visual_description`, `hwnd`, `region`, ...). All string fields and
expectations are template-rendered per record.

```json
{
  "id": "approve",
  "window": "notepad.exe",
  "apps": {"notepad": "notepad.exe"},
  "steps": [
    {"id": "open", "kind": "launch", "app": "notepad", "match": "notepad.exe"},
    {"id": "customer", "kind": "type_text", "text": "Approve {customer} for {amount}"},
    {"id": "save", "kind": "hotkey", "keys": ["ctrl", "s"]},
    {
      "id": "approve",
      "kind": "click",
      "target": {"name": "Approve", "label": "Approve"},
      "expect": {"expect_text": ["Approved"], "timeout_s": 5.0}
    }
  ]
}
```

## Retries, popups and pacing

* **Bounded retry** (`RetryPolicy`): pre-action failures (focus loss, slow
  window, missing element/loading timeout) retry up to `max_attempts` with
  exponential backoff capped by `max_backoff_s`.
* **No duplicate side effects**: once an action has been performed, a
  verification failure does not repeat the action by default. Set
  `retry_action_on_verification_failure=True` only when the action is known to
  be idempotent.
* **Popup recovery** (`PopupPolicy`): allow-listed safe buttons (`OK`,
  `Continue`, `Close`, `Dismiss`) are tried via UIA and then grounded click,
  bounded per step. Dialogs matching dangerous patterns (`delete`, `overwrite`,
  `confirm`, `sign in`, `password`, `purchase`, ...) are never auto-dismissed;
  the step fails with `blocked_dialog`.
* **Pacing** (`PaceConfig`): `enabled=True` types ASCII text through the
  persona keyboard model and uses circadian fatigue to slow pointer motion;
  `fatigue_pacing` can be toggled independently. Typing is otherwise sent
  through the fast OS Unicode path.
* **Kill switch**: `--kill-switch PATH` (or `SafetyPolicy.kill_switch`) is
  checked between every pointer/keystroke event, retry pause, and step. If the
  file appears, the current job and batch stop with `aborted`.

## Perception and privacy

`--local-ocr` enables local OCR for target/state verification. Vision
endpoints are available through the Python API (`VisionEndpointClient`), are
opt-in, and upload screenshots — review `docs/PERCEPTION.md` and
`docs/RESPONSIBLE_USE.md` before enabling them on real business data.

## Report

`RunReport` (and `--out report.json`) records per-job and per-step status,
attempts, elapsed time, target source, transition status, dismissed popup
count and errors. Exit code is `0` when all processed records succeeded, `1`
when any failed/aborted, and `2` for the safety interlock.
