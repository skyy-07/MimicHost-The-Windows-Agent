# Vision, OCR and screen-state verification

Many Windows office applications — Electron/web canvases, Citrix/RDP sessions,
PDF viewers and legacy Win32 controls — expose an incomplete UI Automation
(UIA) tree.  MimicHost therefore combines native UIA with a perception fallback:

1. `GroundingResolver` tries `ui_find()` first (exact UIA name,
   automation id or control type).
2. If UIA returns no usable element, it captures a screenshot and runs a local
   OCR engine over the labels.
3. If OCR still misses, an optional vision endpoint can resolve a visual
   description or classify screen state.
4. Resolved boxes go through
   `ActuationBackend.normalised_element_center()` and
   `GroundedPointerController`, which uses `kinematics/pointer.py`
   (minimum-jerk / WindMouse trajectories) so the pointer path stays
   human-like.

`ScreenStateVerifier` checks workflow boundaries for unexpected dialogs,
error banners and loading spinners before the runner advances to the next
step.

## Optional dependencies

| Extra | Packages | Enables |
| --- | --- | --- |
| core | `numpy`, `pydantic`, `typer`, `rich` | OCR result handling, byte-hash frame comparison |
| `vision` | `pillow`, `pytesseract` | pixel-MAE frame comparison and subprocess-free Tesseract via `pytesseract` |
| `dev` | `pytest`, `ruff`, `mypy`, `pillow` | full local test suite |

```bash
pip install -e ".[vision]"
pip install -e ".[ui,analytics,dev]"
```

`compute_frame_diff()` uses pixel mean-absolute-error (MAE) when Pillow and
NumPy can decode both PNGs.  If Pillow is unavailable or a capture uses an
unsupported image format, it falls back to comparing SHA-256 digests and
reports `method="byte_hash"`.  The fallback detects any change but cannot
distinguish a one-pixel caret blink from a full-screen change.

## OCR engines

`create_default_ocr_engine()` returns the first available local engine:

* **`WindowsOcrEngine`** (Windows 10/11) — bridges `Windows.Media.Ocr` through
  PowerShell WinRT.  It is local and needs no extra Python packages.  On
  Windows the agent also runs PerMonitorV2 DPI-aware so screenshot and UIA
  coordinates are physical pixels on scaled displays.
* **`TesseractOcrEngine`** — uses `pytesseract` when installed, otherwise the
  `tesseract` CLI with TSV output.  The CLI engine needs `tesseract` on
  `PATH`.

Both consume the PNG bytes returned by `backend.screenshot()` and emit
`OcrResult` with word/line bounding boxes.  Tests can inject any
`OcrEngine` implementation without installing OCR binaries.

```python
from mimichost.perception import (
    GroundingResolver,
    ScreenStateVerifier,
    TargetSpec,
    TransitionExpectation,
    create_default_ocr_engine,
)

ocr = create_default_ocr_engine()
resolver = GroundingResolver(ocr_engine=ocr)
target = resolver.wait_for_target(
    backend, TargetSpec(label="Approve invoice", visual_description="green Approve button"),
    timeout_s=5.0,
)
```

## Vision endpoint (opt-in, uploads screenshots)

`VisionEndpointClient` calls an OpenAI-compatible multimodal chat endpoint
using the stdlib `urllib.request`.  **Every call uploads the PNG screenshot to
the configured URL.**  Treat this as data leaving the Windows host:

* leave `vision_client=None` unless you explicitly need it;
* prefer a local endpoint (for example Ollama or vLLM on `127.0.0.1`) so
  screenshots never leave the machine;
* never point it at a third-party service for screens containing personal,
  customer, credential or regulated data unless your engagement permits it;
* `VisionEndpointConfig.api_key` is omitted from `repr()` but is still sent in
  the HTTP `Authorization` header.

## Screen-state verification

`TransitionExpectation` controls what must be true at a workflow boundary:

* `expect_text` / `expect_any_text` / `expect_absent_text` — OCR text checks;
* `allowed_dialogs` — allow-list for known benign prompts;
* `require_change` / `min_diff_score` — require the screen to differ from the
  pre-action frame;
* `block_on_dialog`, `block_on_error`, `wait_for_loading` — fail-closed gates;
* `timeout_s`, `poll_s` — bounded loading waits.

`verify_transition()` never raises for expected perception failures.  It
returns a structured `TransitionResult` with status:

| Status | Meaning |
| --- | --- |
| `ok` | Transition verified |
| `unexpected_dialog` | Modal dialog detected and not allow-listed |
| `error_banner` | New error/failure text detected |
| `loading_timeout` | Busy/loading indicator did not clear in time |
| `expected_text_missing` / `unexpected_text_present` | Text expectation failed |
| `no_change` | `require_change=True` but frame did not change |
| `capture_unavailable` | Screenshot empty, backend error, or missing before-frame |
| `perception_error` | OCR/vision engine or endpoint raised or returned bad data |

### Replay integration is fail-closed

`replay_plan(..., state_verifier=verifier, verify_screen_transitions=True)`
checks `APP_LAUNCH`, `APP_SWITCH` and `MARK` boundaries.  By default
(`abort_on_state_error=True`) a failed check records the error in
`backend.stats.errors` and raises `ScreenStateTransitionError`, so the next
workflow step is never dispatched.  Pass `abort_on_state_error=False` to
record failures and continue (only for explicitly non-blocking use cases).

For `MARK` events, replay captures a fresh pre-check frame so
`TransitionExpectation(require_change=True)` cannot silently pass.
