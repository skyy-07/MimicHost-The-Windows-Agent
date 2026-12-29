"""Screen state transition verification for closed-loop desktop actuation.

Before advancing to the next workflow step, :class:`ScreenStateVerifier`
captures a fresh screenshot via ``backend.screenshot()``, compares it against
the pre-action frame, and inspects OCR text (plus an optional vision model
endpoint) for:

* unexpected modal dialogs (confirmation/crash/auth prompts, OK/Cancel pairs)
* error banners (failures, timeouts, HTTP/network/permission errors)
* loading spinners and busy states (polled until clear or ``timeout_s``)
* expected / forbidden text and visual frame transitions
"""

from __future__ import annotations

import hashlib
import io
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from mimichost.actuation.base import ActuationBackend
from mimichost.perception.ocr import (
    BoundingBox,
    OcrEngine,
    OcrLine,
    OcrResult,
    ScreenshotFrame,
    VisionEndpointClient,
    VisionStateObservation,
)

__all__ = [
    "DEFAULT_DIALOG_BUTTON_PAIRS",
    "DEFAULT_DIALOG_PATTERNS",
    "DEFAULT_ERROR_PATTERNS",
    "DEFAULT_LOADING_PATTERNS",
    "ScreenFinding",
    "ScreenStateError",
    "ScreenStateVerifier",
    "TransitionExpectation",
    "TransitionResult",
    "compute_frame_diff",
]

FindingKind = Literal[
    "dialog",
    "error_banner",
    "loading",
    "unexpected_text",
    "missing_text",
]

TransitionStatus = Literal[
    "ok",
    "unexpected_dialog",
    "error_banner",
    "loading_timeout",
    "expected_text_missing",
    "unexpected_text_present",
    "no_change",
    "capture_unavailable",
    "perception_error",
]

DEFAULT_DIALOG_PATTERNS: tuple[str, ...] = (
    "do you want to",
    "are you sure",
    "save changes",
    "not responding",
    "has stopped working",
    "unhandled exception",
    "session expired",
    "sign in required",
    "replace the file",
    "update available",
    "restart required",
    "security warning",
    "confirmation required",
    "confirm delete",
)

DEFAULT_DIALOG_BUTTON_PAIRS: tuple[tuple[str, str], ...] = (
    ("ok", "cancel"),
    ("yes", "no"),
    ("retry", "cancel"),
    ("abort", "ignore"),
    ("save", "don't save"),
)

DEFAULT_ERROR_PATTERNS: tuple[str, ...] = (
    "error:",
    "error occurred",
    "an error",
    "fatal error",
    "something went wrong",
    "failed to",
    "operation failed",
    "authentication failed",
    "cannot connect",
    "connection lost",
    "connection refused",
    "request timed out",
    "timed out",
    "access denied",
    "access is denied",
    "permission denied",
    "unauthorized",
    "forbidden",
    "internal server error",
    "bad gateway",
    "service unavailable",
    "invalid credentials",
    "network error",
    "unable to",
)

DEFAULT_LOADING_PATTERNS: tuple[str, ...] = (
    "loading",
    "please wait",
    "working on it",
    "processing",
    "syncing",
    "synchronizing",
    "connecting",
    "initializing",
    "initialising",
    "saving...",
    "uploading",
    "downloading",
    "buffering",
    "fetching",
    "almost there",
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _pattern_in_text(pattern: str, text_norm: str) -> bool:
    pat = _norm(pattern)
    if not pat:
        return False
    if re.search(r"[^a-z0-9\s]", pat):
        return pat in text_norm
    return re.search(rf"\b{re.escape(pat)}\b", text_norm) is not None


def _matches_any(label: str, text: str, allowlist: tuple[str, ...]) -> bool:
    combined = _norm(f"{label} {text}")
    return any(_pattern_in_text(item, combined) for item in allowlist)


@dataclass(frozen=True, slots=True)
class ScreenFinding:
    """One detected screen condition or expectation failure."""

    kind: FindingKind
    label: str
    text: str = ""
    confidence: float = 1.0
    bbox: BoundingBox | None = None


@dataclass(frozen=True, slots=True)
class TransitionExpectation:
    """Conditions verified before advancing to the next workflow step."""

    expect_text: tuple[str, ...] = ()
    expect_any_text: tuple[str, ...] = ()
    expect_absent_text: tuple[str, ...] = ()
    allowed_dialogs: tuple[str, ...] = ()
    require_change: bool = False
    min_diff_score: float = 0.002
    block_on_dialog: bool = True
    block_on_error: bool = True
    wait_for_loading: bool = True
    diff_against_before: bool = True
    timeout_s: float = 5.0
    poll_s: float = 0.25
    context: str = ""


class ScreenStateError(RuntimeError):
    """Raised when a screen state transition fails verification."""


@dataclass(frozen=True, slots=True)
class TransitionResult:
    """Outcome of verifying a screen transition after a workflow step."""

    ok: bool
    status: TransitionStatus
    findings: tuple[ScreenFinding, ...] = ()
    changed: bool | None = None
    diff_score: float | None = None
    diff_method: str | None = None
    attempts: int = 1
    elapsed_s: float = 0.0
    ocr_result: OcrResult | None = None
    message: str = ""

    def raise_for_status(self) -> None:
        if not self.ok:
            raise ScreenStateError(self.message or self.status)


def compute_frame_diff(
    before: ScreenshotFrame,
    after: ScreenshotFrame,
    *,
    min_diff_score: float = 0.002,
) -> tuple[bool, float, str]:
    """Compare two PNG captures and return ``(changed, score, method)``."""
    if before.png_bytes == after.png_bytes:
        return (False, 0.0, "identical")

    try:
        import numpy as np
        from PIL import Image

        with (
            Image.open(io.BytesIO(before.png_bytes)) as img_a,
            Image.open(io.BytesIO(after.png_bytes)) as img_b,
        ):
            rgb_a = np.asarray(img_a.convert("RGB"), dtype=np.float32)
            rgb_b = np.asarray(img_b.convert("RGB"), dtype=np.float32)
        if rgb_a.shape != rgb_b.shape:
            return (True, 1.0, "shape_change")
        mae = float(np.mean(np.abs(rgb_a - rgb_b)) / 255.0)
        return (mae >= min_diff_score, mae, "pixel_mae")
    except (ImportError, OSError, ValueError):
        digest_a = hashlib.sha256(before.png_bytes).digest()
        digest_b = hashlib.sha256(after.png_bytes).digest()
        changed = digest_a != digest_b
        return (changed, 1.0 if changed else 0.0, "byte_hash")


class ScreenStateVerifier:
    """Detect dialogs, errors, spinners, and transition completion on screen."""

    def __init__(
        self,
        *,
        ocr_engine: OcrEngine | None = None,
        vision_client: VisionEndpointClient | None = None,
        dialog_patterns: tuple[str, ...] = DEFAULT_DIALOG_PATTERNS,
        dialog_button_pairs: tuple[tuple[str, str], ...] = DEFAULT_DIALOG_BUTTON_PAIRS,
        error_patterns: tuple[str, ...] = DEFAULT_ERROR_PATTERNS,
        loading_patterns: tuple[str, ...] = DEFAULT_LOADING_PATTERNS,
        min_vision_confidence: float = 0.5,
    ) -> None:
        self.ocr_engine = ocr_engine
        self.vision_client = vision_client
        self.dialog_patterns = dialog_patterns
        self.dialog_button_pairs = dialog_button_pairs
        self.error_patterns = error_patterns
        self.loading_patterns = loading_patterns
        self.min_vision_confidence = min_vision_confidence

    def capture_frame(
        self,
        backend: ActuationBackend,
        *,
        region: tuple[int, int, int, int] | None = None,
    ) -> ScreenshotFrame | None:
        """Capture and decode a screenshot frame from ``backend``."""
        if region is not None:
            x, y, width, height = region
            shot = backend.screenshot(x=x, y=y, width=width, height=height)
        else:
            shot = backend.screenshot()
        return ScreenshotFrame.from_backend_response(shot)

    def detect_findings(
        self,
        ocr_result: OcrResult | None,
        *,
        vision_obs: VisionStateObservation | None = None,
        before_ocr: OcrResult | None = None,
        expectation: TransitionExpectation | None = None,
    ) -> list[ScreenFinding]:
        """Classify dialogs, error banners, and loading states from perception output."""
        exp = expectation or TransitionExpectation()
        findings: list[ScreenFinding] = []
        seen_keys: set[tuple[str, str]] = set()

        def add_finding(finding: ScreenFinding) -> None:
            key = (finding.kind, _norm(finding.label))
            if key not in seen_keys:
                seen_keys.add(key)
                findings.append(finding)

        baseline_lines = (
            {_norm(line.text) for line in before_ocr.lines if line.text.strip()}
            if (exp.diff_against_before and before_ocr is not None)
            else set()
        )

        if ocr_result is not None:
            full_norm = _norm(ocr_result.full_text)
            for line in ocr_result.lines:
                self._scan_line(line, baseline_lines, add_finding)

            for btn_a, btn_b in self.dialog_button_pairs:
                if _pattern_in_text(btn_a, full_norm) and _pattern_in_text(btn_b, full_norm):
                    label = f"dialog buttons ({btn_a}/{btn_b})"
                    if not _matches_any(label, ocr_result.full_text, exp.allowed_dialogs):
                        add_finding(
                            ScreenFinding(
                                kind="dialog",
                                label=label,
                                text=f"{btn_a} / {btn_b}",
                                confidence=0.85,
                            )
                        )

        if vision_obs is not None:
            for item in vision_obs.findings:
                if item.confidence < self.min_vision_confidence:
                    continue
                if item.kind == "dialog" and _matches_any(
                    item.label, vision_obs.summary, exp.allowed_dialogs
                ):
                    continue
                add_finding(
                    ScreenFinding(
                        kind=item.kind,
                        label=item.label,
                        text=vision_obs.summary,
                        confidence=item.confidence,
                        bbox=item.bbox,
                    )
                )

        # Remove dialogs that match the step's explicit allow-list.
        if exp.allowed_dialogs:
            findings = [
                f
                for f in findings
                if f.kind != "dialog" or not _matches_any(f.label, f.text, exp.allowed_dialogs)
            ]

        return findings

    def _scan_line(
        self,
        line: OcrLine,
        baseline_lines: set[str],
        add_finding: Callable[[ScreenFinding], None],
    ) -> None:
        line_norm = _norm(line.text)
        if not line_norm:
            return
        in_baseline = line_norm in baseline_lines

        for pattern in self.loading_patterns:
            if _pattern_in_text(pattern, line_norm):
                add_finding(
                    ScreenFinding(
                        kind="loading",
                        label=pattern,
                        text=line.text,
                        confidence=line.confidence,
                        bbox=line.bbox,
                    )
                )

        for pattern in self.dialog_patterns:
            if _pattern_in_text(pattern, line_norm):
                add_finding(
                    ScreenFinding(
                        kind="dialog",
                        label=pattern,
                        text=line.text,
                        confidence=line.confidence,
                        bbox=line.bbox,
                    )
                )

        if not in_baseline:
            for pattern in self.error_patterns:
                if _pattern_in_text(pattern, line_norm):
                    add_finding(
                        ScreenFinding(
                            kind="error_banner",
                            label=pattern,
                            text=line.text,
                            confidence=line.confidence,
                            bbox=line.bbox,
                        )
                    )

    def verify_transition(
        self,
        backend: ActuationBackend,
        expectation: TransitionExpectation | None = None,
        *,
        before_frame: ScreenshotFrame | None = None,
        before_ocr: OcrResult | None = None,
        region: tuple[int, int, int, int] | None = None,
    ) -> TransitionResult:
        """Poll screenshots until transition checks pass, block, or time out.

        Perception failures (screenshot errors, missing OCR engine/binary,
        malformed vision response, endpoint timeout) are contained and returned
        as structured failed results rather than escaping into replay.
        """
        exp = expectation or TransitionExpectation()
        started = time.monotonic()
        deadline = started + max(0.0, exp.timeout_s)
        attempts = 0

        if exp.require_change and before_frame is None:
            return TransitionResult(
                ok=False,
                status="capture_unavailable",
                attempts=attempts,
                elapsed_s=time.monotonic() - started,
                message="before-frame is required when require_change is enabled",
            )

        if (
            before_ocr is None
            and exp.diff_against_before
            and before_frame is not None
            and self.ocr_engine is not None
        ):
            try:
                before_ocr = self.ocr_engine.recognize(before_frame.png_bytes)
            except Exception as exc:
                return TransitionResult(
                    ok=False,
                    status="perception_error",
                    attempts=attempts,
                    elapsed_s=time.monotonic() - started,
                    message=f"baseline OCR failed: {type(exc).__name__}: {exc}",
                )

        while True:
            attempts += 1
            try:
                frame = self.capture_frame(backend, region=region)
            except Exception as exc:
                return TransitionResult(
                    ok=False,
                    status="capture_unavailable",
                    attempts=attempts,
                    elapsed_s=time.monotonic() - started,
                    message=f"screenshot capture failed: {type(exc).__name__}: {exc}",
                )
            if frame is None:
                return TransitionResult(
                    ok=False,
                    status="capture_unavailable",
                    attempts=attempts,
                    elapsed_s=time.monotonic() - started,
                    message="screenshot capture returned empty PNG data",
                )

            changed: bool | None = None
            diff_score: float | None = None
            diff_method: str | None = None
            if before_frame is not None:
                try:
                    changed, diff_score, diff_method = compute_frame_diff(
                        before_frame, frame, min_diff_score=exp.min_diff_score
                    )
                except Exception as exc:
                    return TransitionResult(
                        ok=False,
                        status="perception_error",
                        attempts=attempts,
                        elapsed_s=time.monotonic() - started,
                        message=f"frame comparison failed: {type(exc).__name__}: {exc}",
                    )

            try:
                ocr_result = (
                    self.ocr_engine.recognize(frame.png_bytes)
                    if self.ocr_engine is not None
                    else None
                )
            except Exception as exc:
                return TransitionResult(
                    ok=False,
                    status="perception_error",
                    attempts=attempts,
                    elapsed_s=time.monotonic() - started,
                    message=f"OCR failed: {type(exc).__name__}: {exc}",
                )

            try:
                vision_obs = (
                    self.vision_client.inspect_state(
                        frame.png_bytes,
                        image_width=frame.width,
                        image_height=frame.height,
                        context=exp.context,
                    )
                    if self.vision_client is not None
                    else None
                )
            except Exception as exc:
                return TransitionResult(
                    ok=False,
                    status="perception_error",
                    attempts=attempts,
                    elapsed_s=time.monotonic() - started,
                    ocr_result=ocr_result,
                    message=f"vision endpoint failed: {type(exc).__name__}: {exc}",
                )

            findings = self.detect_findings(
                ocr_result,
                vision_obs=vision_obs,
                before_ocr=before_ocr,
                expectation=exp,
            )

            loading = [f for f in findings if f.kind == "loading"]
            dialogs = [f for f in findings if f.kind == "dialog"]
            errors = [f for f in findings if f.kind == "error_banner"]
            elapsed = time.monotonic() - started

            if loading and exp.wait_for_loading:
                if time.monotonic() < deadline:
                    time.sleep(max(0.01, exp.poll_s))
                    continue
                return TransitionResult(
                    ok=False,
                    status="loading_timeout",
                    findings=tuple(findings),
                    changed=changed,
                    diff_score=diff_score,
                    diff_method=diff_method,
                    attempts=attempts,
                    elapsed_s=elapsed,
                    ocr_result=ocr_result,
                    message=f"screen remained busy/loading: {loading[0].label}",
                )

            if dialogs and exp.block_on_dialog:
                return TransitionResult(
                    ok=False,
                    status="unexpected_dialog",
                    findings=tuple(findings),
                    changed=changed,
                    diff_score=diff_score,
                    diff_method=diff_method,
                    attempts=attempts,
                    elapsed_s=elapsed,
                    ocr_result=ocr_result,
                    message=f"unexpected dialog detected: {dialogs[0].label}",
                )

            if errors and exp.block_on_error:
                return TransitionResult(
                    ok=False,
                    status="error_banner",
                    findings=tuple(findings),
                    changed=changed,
                    diff_score=diff_score,
                    diff_method=diff_method,
                    attempts=attempts,
                    elapsed_s=elapsed,
                    ocr_result=ocr_result,
                    message=f"error banner detected: {errors[0].label}",
                )

            text_status, text_findings, text_msg = self._check_text_expectations(
                ocr_result, exp
            )
            if text_status is not None:
                if time.monotonic() < deadline:
                    time.sleep(max(0.01, exp.poll_s))
                    continue
                return TransitionResult(
                    ok=False,
                    status=text_status,
                    findings=tuple([*findings, *text_findings]),
                    changed=changed,
                    diff_score=diff_score,
                    diff_method=diff_method,
                    attempts=attempts,
                    elapsed_s=elapsed,
                    ocr_result=ocr_result,
                    message=text_msg,
                )

            if exp.require_change and changed is False:
                if time.monotonic() < deadline:
                    time.sleep(max(0.01, exp.poll_s))
                    continue
                return TransitionResult(
                    ok=False,
                    status="no_change",
                    findings=tuple(findings),
                    changed=changed,
                    diff_score=diff_score,
                    diff_method=diff_method,
                    attempts=attempts,
                    elapsed_s=elapsed,
                    ocr_result=ocr_result,
                    message="screen did not change after action",
                )

            return TransitionResult(
                ok=True,
                status="ok",
                findings=tuple(findings),
                changed=changed,
                diff_score=diff_score,
                diff_method=diff_method,
                attempts=attempts,
                elapsed_s=elapsed,
                ocr_result=ocr_result,
                message="screen transition verified",
            )

    @staticmethod
    def _check_text_expectations(
        ocr_result: OcrResult | None,
        exp: TransitionExpectation,
    ) -> tuple[TransitionStatus | None, list[ScreenFinding], str]:
        full_norm = _norm(ocr_result.full_text) if ocr_result is not None else ""
        findings: list[ScreenFinding] = []

        for forbidden in exp.expect_absent_text:
            if ocr_result is not None and _pattern_in_text(forbidden, full_norm):
                findings.append(
                    ScreenFinding(
                        kind="unexpected_text",
                        label=forbidden,
                        text=forbidden,
                    )
                )
        if findings:
            return (
                "unexpected_text_present",
                findings,
                f"expected text to disappear: {findings[0].label}",
            )

        missing = [
            expected
            for expected in exp.expect_text
            if ocr_result is None or not _pattern_in_text(expected, full_norm)
        ]
        if missing:
            for item in missing:
                findings.append(ScreenFinding(kind="missing_text", label=item, text=item))
            return (
                "expected_text_missing",
                findings,
                f"expected text not visible: {missing[0]}",
            )

        if exp.expect_any_text and (
            ocr_result is None
            or not any(_pattern_in_text(item, full_norm) for item in exp.expect_any_text)
        ):
            findings.append(
                ScreenFinding(
                    kind="missing_text",
                    label=" | ".join(exp.expect_any_text),
                )
            )
            return (
                "expected_text_missing",
                findings,
                f"none of the expected texts became visible: {exp.expect_any_text!r}",
            )

        return (None, [], "")
