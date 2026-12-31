"""Unit tests for OCR/vision perception, grounding, trajectories, and state verification."""

from __future__ import annotations

import base64
import importlib.util
import json
import math
import struct
import subprocess
import zlib
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from mimichost.actuation import (
    ActuationBackend,
    DryRunBackend,
    SafetyPolicy,
    ScreenStateTransitionError,
    replay_plan,
)
from mimichost.models import InputEvent, InputKind, Persona, RunPlan
from mimichost.perception import (
    BoundingBox,
    GroundedPointerController,
    GroundingResolver,
    OcrEngine,
    OcrLine,
    OcrResult,
    OcrWord,
    ScreenshotFrame,
    ScreenStateError,
    ScreenStateVerifier,
    TargetSpec,
    TesseractOcrEngine,
    TransitionExpectation,
    VisionEndpointClient,
    VisionEndpointConfig,
    WindowsOcrEngine,
    compute_frame_diff,
    extract_json_object,
    match_ocr_text,
)
from mimichost.perception.ocr import _parse_tesseract_tsv, _parse_windows_ocr_json
from mimichost.persona.generator import PersonaFactory


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _solid_png(color: tuple[int, int, int], size: tuple[int, int] = (32, 24)) -> bytes:
    """Build a valid RGB PNG with stdlib only (keeps tests Pillow-independent)."""
    width, height = size
    row = b"\x00" + bytes(color) * width
    raw = row * height
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(raw, 9))
        + _png_chunk(b"IEND", b"")
    )


class _FakeOcrEngine(OcrEngine):
    name = "fake_ocr"

    def __init__(self, responses: Sequence[OcrResult]) -> None:
        self._responses = list(responses)
        self.calls: list[bytes] = []

    def recognize(self, png_bytes: bytes) -> OcrResult:
        self.calls.append(png_bytes)
        if not self._responses:
            return OcrResult(engine=self.name)
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        return self._responses[idx]


class _MockDesktopBackend(DryRunBackend):
    def __init__(
        self,
        *,
        screenshots: Sequence[dict[str, Any]] = (),
        uia_elements: Sequence[dict[str, Any]] = (),
    ) -> None:
        super().__init__()
        self._screenshots = list(screenshots)
        self._shot_index = 0
        self._uia_elements = list(uia_elements)
        self.screenshot_calls = 0
        self.ui_find_calls = 0

    def execute(self, op: str, **args: Any) -> dict[str, Any]:
        if op == "ui_find":
            self.ui_find_calls += 1
            self.log.append({"op": op, **args})
            return {"elements": list(self._uia_elements)}
        if op == "screenshot":
            self.screenshot_calls += 1
            self.log.append({"op": op, **args})
            if not self._screenshots:
                return super().execute(op, **args)
            idx = min(self._shot_index, len(self._screenshots) - 1)
            self._shot_index += 1
            return dict(self._screenshots[idx])
        return super().execute(op, **args)


@pytest.fixture(scope="module")
def persona() -> Persona:
    return PersonaFactory(seed=17).create(persona_id="P-PERC", display_name="Perception Test")


def _ocr_result(*lines: tuple[str, list[tuple[str, int, int, int, int, float]]]) -> OcrResult:
    built: list[OcrLine] = []
    for line_text, word_tuples in lines:
        words = tuple(
            OcrWord(
                text=wt,
                bbox=BoundingBox(lx, ly, lw, lh),
                confidence=wc,
            )
            for wt, lx, ly, lw, lh, wc in word_tuples
        )
        if words:
            acc = words[0].bbox
            for w in words[1:]:
                acc = acc.union(w.bbox)
            avg_conf = sum(w.confidence for w in words) / len(words)
        else:
            acc = BoundingBox(0, 0, 100, 20)
            avg_conf = 0.9
        built.append(OcrLine(text=line_text, bbox=acc, words=words, confidence=avg_conf))
    return OcrResult(lines=tuple(built), engine="fake_ocr", image_width=1920, image_height=1080)


class TestOcrParsersAndFrames:
    def test_screenshot_frame_decoding(self) -> None:
        raw = b"\x89PNG-mock"
        frame = ScreenshotFrame.from_backend_response(
            {"png_base64": _b64(raw), "left": 100, "top": 50, "width": 800, "height": 600}
        )
        assert frame is not None
        assert frame.png_bytes == raw
        assert frame.screen_dict() == {"left": 100, "top": 50, "width": 800, "height": 600}

        prefixed = ScreenshotFrame.from_backend_response(
            {"png_base64": f"data:image/png;base64,{_b64(raw)}"}
        )
        assert prefixed is not None
        assert prefixed.png_bytes == raw

        assert ScreenshotFrame.from_backend_response({"png_base64": ""}) is None
        with pytest.raises(ValueError, match="invalid base64"):
            ScreenshotFrame.from_backend_response({"png_base64": "!!!not-base64!!!"})

    def test_parse_tesseract_tsv(self) -> None:
        tsv = "\n".join(
            [
                "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext",
                "4\t1\t1\t1\t1\t0\t10\t20\t200\t30\t-1\t",
                "5\t1\t1\t1\t1\t1\t10\t20\t80\t30\t95.0\tSubmit",
                "5\t1\t1\t1\t1\t2\t100\t22\t70\t28\t90.0\tOrder",
                "5\t1\t1\t1\t1\t3\t180\t22\t30\t28\t10.0\tnoise",
            ]
        )
        lines = _parse_tesseract_tsv(tsv, min_confidence=0.5)
        assert len(lines) == 1
        assert lines[0].text == "Submit Order"
        assert lines[0].bbox == BoundingBox(10, 20, 160, 30)
        assert len(lines[0].words) == 2
        assert lines[0].words[0].confidence == pytest.approx(0.95)

    def test_parse_windows_ocr_json_handles_single_dict_quirk(self) -> None:
        payload = json.dumps(
            {
                "width": 1920,
                "height": 1080,
                "lines": {
                    "text": "Save",
                    "words": {"text": "Save", "left": 40, "top": 60, "width": 50, "height": 20},
                },
            }
        )
        result = _parse_windows_ocr_json(payload)
        assert result.engine == "windows_media_ocr"
        assert result.image_width == 1920
        assert len(result.lines) == 1
        assert result.lines[0].words[0].bbox == BoundingBox(40, 60, 50, 20)

    def test_windows_and_tesseract_cli_use_shell_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: list[dict[str, Any]] = []

        def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            captured.append({"cmd": cmd, **kwargs})
            if "powershell" in cmd[0].lower():
                img_path = Path(kwargs["env"]["MIMICHOST_OCR_IMAGE_PATH"])
                assert img_path.exists()
                out = json.dumps(
                    {
                        "width": 200,
                        "height": 80,
                        "lines": [
                            {
                                "text": "Approve",
                                "words": [
                                    {"text": "Approve", "left": 10, "top": 20, "width": 80, "height": 24}
                                ],
                            }
                        ],
                    }
                )
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            tsv = (
                "page_num\tblock_num\tpar_num\tline_num\tleft\ttop\twidth\theight\tconf\ttext\n"
                "1\t1\t1\t1\t5\t6\t40\t12\t92\tOK\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=tsv, stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)

        win_engine = WindowsOcrEngine(language="en-US")
        win_res = win_engine.recognize(b"fake-png")
        assert win_res.full_text == "Approve"
        assert captured[0]["shell"] is False
        assert captured[0]["env"]["MIMICHOST_OCR_LANG"] == "en-US"
        assert not Path(captured[0]["env"]["MIMICHOST_OCR_IMAGE_PATH"]).exists()

        tess_engine = TesseractOcrEngine()
        tess_res = tess_engine._recognize_via_cli(b"fake-png")
        assert tess_res.full_text == "OK"
        assert captured[1]["shell"] is False
        assert not Path(captured[1]["cmd"][1]).exists()


class TestVisionEndpoint:
    def test_config_validation_and_secret_redaction(self) -> None:
        with pytest.raises(ValueError, match="http or https"):
            VisionEndpointConfig(url="file:///etc/passwd")
        with pytest.raises(ValueError, match="timeout_s"):
            VisionEndpointConfig(url="http://127.0.0.1:11434/v1/chat/completions", timeout_s=0)

        cfg = VisionEndpointConfig(
            url="https://vision.example.local/v1/chat/completions",
            api_key="super-secret-token",
        )
        assert "super-secret-token" not in repr(cfg)

    def test_extract_json_object(self) -> None:
        assert extract_json_object('{"found": true}') == {"found": True}
        fenced = 'Here is the result:\n```json\n{"found": false}\n```'
        assert extract_json_object(fenced) == {"found": False}
        with pytest.raises(ValueError, match="JSON object"):
            extract_json_object("no json here")

    def test_locate_pixel_and_normalized_coords(self) -> None:
        calls: list[dict[str, Any]] = []
        replies = iter(
            [
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "found": True,
                                        "label": "Blue Submit",
                                        "left": 0.5,
                                        "top": 0.25,
                                        "width": 0.1,
                                        "height": 0.05,
                                        "normalized": True,
                                        "confidence": 0.92,
                                    }
                                )
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {"message": {"content": '{"found": false}'}}
                    ]
                },
            ]
        )

        def transport(
            url: str, headers: dict[str, str], body: dict[str, Any], timeout_s: float
        ) -> dict[str, Any]:
            calls.append({"url": url, "headers": headers, "body": body, "timeout_s": timeout_s})
            return next(replies)

        client = VisionEndpointClient(
            VisionEndpointConfig(
                url="https://vision.example.local/v1/chat/completions",
                model="test-vlm",
                api_key="tok-123",
            ),
            transport=transport,
        )
        hit = client.locate(b"png", "blue submit button", image_width=1000, image_height=800)
        assert hit is not None
        assert hit.label == "Blue Submit"
        assert hit.bbox == BoundingBox(500, 200, 100, 40)
        assert hit.confidence == pytest.approx(0.92)
        assert calls[0]["headers"]["Authorization"] == "Bearer tok-123"
        assert "data:image/png;base64," in calls[0]["body"]["messages"][0]["content"][1]["image_url"]["url"]

        assert client.locate(b"png", "missing", image_width=1000, image_height=800) is None

    def test_inspect_state_parses_findings(self) -> None:
        def transport(
            url: str, headers: dict[str, str], body: dict[str, Any], timeout_s: float
        ) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "summary": "Spinner visible in center",
                                    "findings": [
                                        {
                                            "kind": "loading",
                                            "label": "circular spinner",
                                            "confidence": 0.88,
                                            "left": 920,
                                            "top": 500,
                                            "width": 80,
                                            "height": 80,
                                        },
                                        {"kind": "ignored_kind", "label": "nope", "confidence": 0.9},
                                    ],
                                }
                            )
                        }
                    }
                ]
            }

        client = VisionEndpointClient(
            VisionEndpointConfig(url="http://127.0.0.1:11434/v1/chat/completions"),
            transport=transport,
        )
        obs = client.inspect_state(b"png")
        assert obs.summary == "Spinner visible in center"
        assert len(obs.findings) == 1
        assert obs.findings[0].kind == "loading"
        assert obs.findings[0].bbox == BoundingBox(920, 500, 80, 80)


class TestGroundingAndPointerTrajectories:
    def test_match_ocr_text_tight_word_span_and_fuzzy(self) -> None:
        ocr = _ocr_result(
            (
                "File Edit Save Changes Cancel",
                [
                    ("File", 10, 10, 40, 20, 0.98),
                    ("Edit", 60, 10, 40, 20, 0.98),
                    ("Save", 120, 10, 50, 20, 0.95),
                    ("Changes,", 176, 10, 80, 20, 0.94),
                    ("Cancel", 280, 10, 70, 20, 0.97),
                ],
            ),
            (
                "Subm1t",
                [("Subm1t", 800, 600, 100, 36, 0.86)],
            ),
        )
        exact = match_ocr_text("save changes", ocr)
        assert exact is not None
        assert exact.bbox == BoundingBox(120, 10, 136, 20)
        assert exact.score == pytest.approx(1.0)

        fuzzy = match_ocr_text("Submit", ocr)
        assert fuzzy is not None
        assert fuzzy.text == "Subm1t"
        assert fuzzy.bbox == BoundingBox(800, 600, 100, 36)
        assert fuzzy.score >= 0.65

        assert match_ocr_text("Nonexistent Button", ocr) is None

    def test_uia_takes_precedence_over_ocr(self) -> None:
        backend = _MockDesktopBackend(
            screenshots=[{"png_base64": _b64(b"png"), "left": 0, "top": 0, "width": 1920, "height": 1080}],
            uia_elements=[
                {
                    "name": "Send",
                    "controlType": "Button",
                    "width": 120,
                    "height": 40,
                    "centerX": 960,
                    "centerY": 540,
                    "enabled": True,
                }
            ],
        )
        ocr = _FakeOcrEngine([])
        resolver = GroundingResolver(ocr_engine=ocr)
        hit = resolver.resolve(backend, TargetSpec(name="Send", control_type="Button"))
        assert hit is not None
        assert hit.source == "uia"
        assert backend.screenshot_calls == 0
        assert len(ocr.calls) == 0

    def test_ocr_fallback_with_subregion_and_negative_monitor_origin(self) -> None:
        # Sub-region captured from left secondary monitor (-1920..0)
        backend = _MockDesktopBackend(
            screenshots=[
                {
                    "png_base64": _b64(b"png"),
                    "left": -1000,
                    "top": 200,
                    "width": 400,
                    "height": 200,
                }
            ],
            uia_elements=[],
        )
        ocr = _FakeOcrEngine(
            [_ocr_result(("Export PDF", [("Export", 20, 40, 60, 24, 0.96), ("PDF", 88, 40, 40, 24, 0.94)]))]
        )
        resolver = GroundingResolver(ocr_engine=ocr)
        desktop = {"left": -1920, "top": 0, "width": 3840, "height": 1080}
        hit = resolver.resolve(
            backend,
            TargetSpec(name="Export PDF", region=(-1000, 200, 400, 200)),
            screen=desktop,
        )
        assert hit is not None
        assert hit.source == "ocr"
        # Pixel center inside capture: x=20+(108//2)=74, y=40+12=52 -> shifted (-926, 252)
        assert hit.element["center_x"] == -926
        assert hit.element["center_y"] == 252
        expected = ActuationBackend.normalised_element_center(hit.element, desktop)
        assert hit.normalised_center == expected
        assert 0.0 <= expected[0] <= 1.0
        assert 0.0 <= expected[1] <= 1.0

    def test_vision_fallback_when_uia_and_ocr_miss(self) -> None:
        backend = _MockDesktopBackend(
            screenshots=[{"png_base64": _b64(b"png"), "left": 0, "top": 0, "width": 1000, "height": 1000}],
            uia_elements=[],
        )
        ocr = _FakeOcrEngine([_ocr_result()])

        def transport(
            url: str, headers: dict[str, str], body: dict[str, Any], timeout_s: float
        ) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "found": True,
                                    "label": "gear icon",
                                    "left": 900,
                                    "top": 40,
                                    "width": 40,
                                    "height": 40,
                                    "confidence": 0.85,
                                }
                            )
                        }
                    }
                ]
            }

        vision = VisionEndpointClient(
            VisionEndpointConfig(url="http://127.0.0.1:11434/v1/chat/completions"),
            transport=transport,
        )
        resolver = GroundingResolver(ocr_engine=ocr, vision_client=vision)
        hit = resolver.resolve(
            backend,
            TargetSpec(name="Settings", visual_description="gear icon in top right"),
        )
        assert hit is not None
        assert hit.source == "vision"
        assert hit.normalised_center == pytest.approx((920 / 999, 60 / 999))

    def test_pointer_controller_routes_through_minjerk_and_windmouse(
        self, persona: Persona
    ) -> None:
        screen = {"left": 0, "top": 0, "width": 1920, "height": 1080}
        ocr_frame = _ocr_result(("Confirm", [("Confirm", 1500, 820, 120, 40, 0.99)]))
        backend = _MockDesktopBackend(
            screenshots=[{"png_base64": _b64(b"png"), **screen}],
            uia_elements=[],
        )
        resolver = GroundingResolver(ocr_engine=_FakeOcrEngine([ocr_frame]))
        controller = GroundedPointerController(
            persona,
            resolver=resolver,
            seed=1234,
            cursor_norm=(0.1, 0.2),
        )
        result = controller.click_target(
            backend,
            TargetSpec(name="Confirm"),
            trajectory="auto",
        )
        assert result.ok is True
        assert result.target is not None
        assert result.move is not None
        assert len(result.move.normalised_points) > 10
        assert result.move.normalised_points[-1] == pytest.approx(
            ActuationBackend.normalised_element_center(result.target.element, screen)
        )
        assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in result.move.normalised_points)
        assert len(result.clicks) == 2
        assert result.clicks[0].kind == "down"
        assert result.clicks[1].kind == "up"
        assert backend.stats.moves == len(result.move.normalised_points)
        assert backend.stats.clicks == 2

        # Explicit WindMouse trajectory also converges to exact normalised center.
        target2 = resolver.resolve(backend, TargetSpec(name="Confirm"))
        assert target2 is not None
        controller_wm = GroundedPointerController(
            persona,
            resolver=resolver,
            seed=99,
            cursor_norm=(0.05, 0.85),
        )
        wm_move = controller_wm.move_to_target(backend, target2, trajectory="windmouse")
        assert len(wm_move.normalised_points) > 5
        assert wm_move.normalised_points[-1] == pytest.approx(target2.normalised_center)
        xs = [p[0] for p in wm_move.normalised_points]
        ys = [p[1] for p in wm_move.normalised_points]
        assert math.hypot(xs[-1] - xs[0], ys[-1] - ys[0]) > 0.5

    def test_pointer_controller_respects_kill_switch(
        self, persona: Persona, tmp_path: Path
    ) -> None:
        flag = tmp_path / "STOP"
        flag.write_text("stop")
        screen = {"left": 0, "top": 0, "width": 1920, "height": 1080}
        resolver = GroundingResolver(
            ocr_engine=_FakeOcrEngine([_ocr_result(("Next", [("Next", 1600, 900, 80, 30, 0.99)]))])
        )
        backend = _MockDesktopBackend(screenshots=[{"png_base64": _b64(b"png"), **screen}])
        controller = GroundedPointerController(
            persona,
            resolver=resolver,
            policy=SafetyPolicy(kill_switch=flag),
            seed=7,
        )
        with pytest.raises(KeyboardInterrupt):
            controller.click_target(backend, TargetSpec(name="Next"))

    def test_wait_for_target_polls_until_visible(self) -> None:
        backend = _MockDesktopBackend(
            screenshots=[
                {"png_base64": _b64(b"f1"), "left": 0, "top": 0, "width": 1920, "height": 1080},
                {"png_base64": _b64(b"f2"), "left": 0, "top": 0, "width": 1920, "height": 1080},
            ]
        )
        ocr = _FakeOcrEngine(
            [
                _ocr_result(("Still rendering", [])),
                _ocr_result(("Ready", [("Ready", 400, 300, 80, 30, 0.95)])),
            ]
        )
        hit = GroundingResolver(ocr_engine=ocr).wait_for_target(
            backend,
            TargetSpec(name="Ready"),
            timeout_s=0.5,
            poll_s=0.01,
        )
        assert hit is not None
        assert hit.matched_text == "Ready"
        assert backend.screenshot_calls == 2


class TestScreenStateVerifier:
    def test_compute_frame_diff_pixel_mae_and_fallback(self) -> None:
        a = ScreenshotFrame(png_bytes=_solid_png((0, 0, 0)), width=32, height=24)
        b = ScreenshotFrame(png_bytes=_solid_png((0, 0, 0)), width=32, height=24)
        c = ScreenshotFrame(png_bytes=_solid_png((255, 255, 255)), width=32, height=24)
        assert compute_frame_diff(a, b) == (False, 0.0, "identical")
        changed, score, method = compute_frame_diff(a, c)
        assert changed is True
        assert score == pytest.approx(1.0)
        if importlib.util.find_spec("PIL") is not None:
            assert method == "pixel_mae"
        else:
            assert method == "byte_hash"

        fb_a = ScreenshotFrame(png_bytes=b"mock-a")
        fb_b = ScreenshotFrame(png_bytes=b"mock-b")
        assert compute_frame_diff(fb_a, fb_b) == (True, 1.0, "byte_hash")

    def test_detects_unexpected_dialog_and_allows_whitelisted(self) -> None:
        dialog_ocr = _ocr_result(
            ("Do you want to save changes?", []),
            ("OK Cancel", []),
        )
        backend = _MockDesktopBackend(screenshots=[{"png_base64": _b64(b"d1")}])
        verifier = ScreenStateVerifier(ocr_engine=_FakeOcrEngine([dialog_ocr]))
        res = verifier.verify_transition(backend, TransitionExpectation(timeout_s=0.0))
        assert res.ok is False
        assert res.status == "unexpected_dialog"
        with pytest.raises(ScreenStateError):
            res.raise_for_status()

        allowed = ScreenStateVerifier(ocr_engine=_FakeOcrEngine([dialog_ocr])).verify_transition(
            backend,
            TransitionExpectation(allowed_dialogs=("save changes", "ok/cancel"), timeout_s=0.0),
        )
        assert allowed.ok is True
        assert allowed.status == "ok"

        # Word boundaries prevent false positives on substrings ("eyes", "book").
        benign = _ocr_result(("Her eyes scanned the book without saying no.", []))
        benign_res = ScreenStateVerifier(ocr_engine=_FakeOcrEngine([benign])).verify_transition(
            backend,
            TransitionExpectation(timeout_s=0.0),
        )
        assert benign_res.ok is True

    def test_button_pair_dialog_preserves_full_ocr_text(self) -> None:
        ocr = _ocr_result(
            ("Permanently delete all invoices?", []),
            ("OK Cancel", []),
        )
        verifier = ScreenStateVerifier(ocr_engine=_FakeOcrEngine([ocr]))
        findings = verifier.detect_findings(ocr)
        dialog_findings = [f for f in findings if f.kind == "dialog"]
        assert dialog_findings
        assert "delete" in dialog_findings[0].text.lower()
        assert "permanently delete all invoices?" in dialog_findings[0].text.lower()

    def test_error_banner_ignores_preexisting_baseline_line(self) -> None:
        old_line = ("Connection lost earlier in log", [])
        backend = _MockDesktopBackend(
            screenshots=[
                {"png_base64": _b64(b"before")},
                {"png_base64": _b64(b"after")},
            ]
        )
        ocr = _FakeOcrEngine([_ocr_result(old_line), _ocr_result(old_line)])
        verifier = ScreenStateVerifier(ocr_engine=ocr)
        before = verifier.capture_frame(backend)
        res = verifier.verify_transition(
            backend,
            TransitionExpectation(diff_against_before=True, timeout_s=0.0),
            before_frame=before,
        )
        assert res.ok is True

        # A brand-new error banner fails immediately.
        backend2 = _MockDesktopBackend(screenshots=[{"png_base64": _b64(b"err")}])
        err_verifier = ScreenStateVerifier(
            ocr_engine=_FakeOcrEngine([_ocr_result(("Operation failed: 503 Service Unavailable", []))])
        )
        err_res = err_verifier.verify_transition(backend2, TransitionExpectation(timeout_s=0.0))
        assert err_res.ok is False
        assert err_res.status == "error_banner"

    def test_waits_for_loading_spinner_then_succeeds_or_times_out(self) -> None:
        backend = _MockDesktopBackend(
            screenshots=[
                {"png_base64": _b64(b"s1")},
                {"png_base64": _b64(b"s2")},
                {"png_base64": _b64(b"s3")},
            ]
        )
        ocr = _FakeOcrEngine(
            [
                _ocr_result(("Loading...", [])),
                _ocr_result(("Please wait", [])),
                _ocr_result(("Invoice Dashboard", [])),
            ]
        )
        res = ScreenStateVerifier(ocr_engine=ocr).verify_transition(
            backend,
            TransitionExpectation(expect_text=("Invoice Dashboard",), timeout_s=1.0, poll_s=0.01),
        )
        assert res.ok is True
        assert res.attempts == 3

        stuck_backend = _MockDesktopBackend(screenshots=[{"png_base64": _b64(b"spin")}])
        stuck_res = ScreenStateVerifier(
            ocr_engine=_FakeOcrEngine([_ocr_result(("Loading...", []))])
        ).verify_transition(
            stuck_backend,
            TransitionExpectation(timeout_s=0.02, poll_s=0.01),
        )
        assert stuck_res.ok is False
        assert stuck_res.status == "loading_timeout"

    def test_detects_visual_spinner_via_vision_endpoint(self) -> None:
        def transport(
            url: str, headers: dict[str, str], body: dict[str, Any], timeout_s: float
        ) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "summary": "Spinner icon active",
                                    "findings": [
                                        {"kind": "loading", "label": "spinner", "confidence": 0.91}
                                    ],
                                }
                            )
                        }
                    }
                ]
            }

        vision = VisionEndpointClient(
            VisionEndpointConfig(url="http://127.0.0.1:11434/v1/chat/completions"),
            transport=transport,
        )
        backend = _MockDesktopBackend(screenshots=[{"png_base64": _b64(b"img")}])
        res = ScreenStateVerifier(vision_client=vision).verify_transition(
            backend,
            TransitionExpectation(timeout_s=0.0),
        )
        assert res.ok is False
        assert res.status == "loading_timeout"

    def test_require_change_and_empty_capture(self) -> None:
        same = _solid_png((12, 34, 56))
        backend = _MockDesktopBackend(
            screenshots=[{"png_base64": _b64(same)}, {"png_base64": _b64(same)}]
        )
        verifier = ScreenStateVerifier()
        before = verifier.capture_frame(backend)
        res = verifier.verify_transition(
            backend,
            TransitionExpectation(require_change=True, timeout_s=0.0),
            before_frame=before,
        )
        assert res.ok is False
        assert res.status == "no_change"

        empty_res = verifier.verify_transition(DryRunBackend(), TransitionExpectation(timeout_s=0.0))
        assert empty_res.ok is False
        assert empty_res.status == "capture_unavailable"

    def test_replay_plan_verifies_screen_transitions_when_enabled(self, persona: Persona) -> None:
        now = datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc)
        app = persona.apps[0]
        plan = RunPlan(
            run_id="run-perc",
            persona_id=persona.persona_id,
            started_at=now,
            finished_at=now,
            inputs=(
                InputEvent(t_ms=0, kind=InputKind.APP_SWITCH, app=app.kind.value),
                InputEvent(t_ms=10, kind=InputKind.MARK, label="checkpoint"),
            ),
            events=(),
            seed=1,
        )

        # Disabled by default: verifier is never called.
        dry = _MockDesktopBackend(screenshots=[{"png_base64": _b64(b"png")}])
        verifier_unused = ScreenStateVerifier(
            ocr_engine=_FakeOcrEngine([_ocr_result(("Fatal error occurred", []))])
        )
        stats_off = replay_plan(
            plan,
            dry,
            persona=persona,
            speed=0,
            state_verifier=verifier_unused,
            verify_screen_transitions=False,
        )
        assert stats_off.errors == []
        assert dry.screenshot_calls == 0

        # Enabled: catches error banner on step boundaries.
        err_backend = _MockDesktopBackend(
            screenshots=[
                {"png_base64": _b64(b"before")},
                {"png_base64": _b64(b"after1")},
                {"png_base64": _b64(b"after2")},
            ]
        )
        err_verifier = ScreenStateVerifier(
            ocr_engine=_FakeOcrEngine(
                [
                    _ocr_result(("Inbox", [])),
                    _ocr_result(("Unable to connect to server", [])),
                    _ocr_result(("Inbox Ready", [])),
                ]
            )
        )
        with pytest.raises(ScreenStateTransitionError, match="error_banner"):
            replay_plan(
                plan,
                err_backend,
                persona=persona,
                speed=0,
                state_verifier=err_verifier,
                verify_screen_transitions=True,
            )
        assert len(err_backend.stats.errors) == 1
        assert "error_banner" in err_backend.stats.errors[0]
        # Blocked before the MARK boundary was reached (no third capture).
        assert err_backend.screenshot_calls == 2

        # Opt-out of fail-closed behaviour records the error and continues.
        soft_backend = _MockDesktopBackend(
            screenshots=[
                {"png_base64": _b64(b"before")},
                {"png_base64": _b64(b"after1")},
                {"png_base64": _b64(b"after2")},
            ]
        )
        soft_verifier = ScreenStateVerifier(
            ocr_engine=_FakeOcrEngine(
                [
                    _ocr_result(("Inbox", [])),
                    _ocr_result(("Unable to connect to server", [])),
                    _ocr_result(("Inbox Ready", [])),
                ]
            )
        )
        stats_soft = replay_plan(
            plan,
            soft_backend,
            persona=persona,
            speed=0,
            state_verifier=soft_verifier,
            verify_screen_transitions=True,
            abort_on_state_error=False,
        )
        assert len(stats_soft.errors) == 1
        assert "error_banner" in stats_soft.errors[0]
        assert soft_backend.screenshot_calls >= 3

    def test_mark_require_change_does_not_silently_pass(self, persona: Persona) -> None:
        now = datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc)
        plan = RunPlan(
            run_id="run-mark",
            persona_id=persona.persona_id,
            started_at=now,
            finished_at=now,
            inputs=(InputEvent(t_ms=0, kind=InputKind.MARK, label="barrier"),),
            events=(),
            seed=1,
        )
        same = _solid_png((10, 20, 30))

        class _StrictVerifier:
            def __init__(self) -> None:
                self.inner = ScreenStateVerifier()
                self.expectation = TransitionExpectation(require_change=True, timeout_s=0.0)

            def capture_frame(self, backend: ActuationBackend) -> Any:
                return self.inner.capture_frame(backend)

            def verify_transition(
                self,
                backend: ActuationBackend,
                *,
                before_frame: Any = None,
            ) -> Any:
                return self.inner.verify_transition(
                    backend, self.expectation, before_frame=before_frame
                )

        backend = _MockDesktopBackend(
            screenshots=[{"png_base64": _b64(same)}, {"png_base64": _b64(same)}]
        )
        with pytest.raises(ScreenStateTransitionError, match="no_change"):
            replay_plan(
                plan,
                backend,
                persona=persona,
                speed=0,
                state_verifier=_StrictVerifier(),
                verify_screen_transitions=True,
            )
        assert backend.screenshot_calls == 2

    def test_perception_failures_are_contained(self) -> None:
        class _ExplodingOcrEngine(OcrEngine):
            name = "exploding"

            def recognize(self, png_bytes: bytes) -> OcrResult:
                raise RuntimeError("ocr binary missing")

        class _ExplodingVision(VisionEndpointClient):
            def __init__(self) -> None:
                super().__init__(
                    VisionEndpointConfig(url="http://127.0.0.1:9/v1/chat/completions")
                )

            def inspect_state(self, png_bytes: bytes, **kwargs: Any) -> Any:
                raise TimeoutError("vision endpoint timed out")

        class _ExplodingCaptureBackend(DryRunBackend):
            def execute(self, op: str, **args: Any) -> dict[str, Any]:
                if op == "screenshot":
                    raise OSError("desktop locked")
                return super().execute(op, **args)

        shot = {"png_base64": _b64(b"png")}
        backend = _MockDesktopBackend(screenshots=[shot])

        ocr_res = ScreenStateVerifier(ocr_engine=_ExplodingOcrEngine()).verify_transition(
            backend, TransitionExpectation(timeout_s=0.0)
        )
        assert ocr_res.ok is False
        assert ocr_res.status == "perception_error"
        assert "OCR failed" in ocr_res.message

        baseline_res = ScreenStateVerifier(
            ocr_engine=_ExplodingOcrEngine()
        ).verify_transition(
            backend,
            TransitionExpectation(timeout_s=0.0),
            before_frame=ScreenshotFrame(png_bytes=b"before", width=32, height=24),
        )
        assert baseline_res.ok is False
        assert baseline_res.status == "perception_error"
        assert "baseline OCR failed" in baseline_res.message

        vision_res = ScreenStateVerifier(vision_client=_ExplodingVision()).verify_transition(
            backend, TransitionExpectation(timeout_s=0.0)
        )
        assert vision_res.ok is False
        assert vision_res.status == "perception_error"
        assert "vision endpoint failed" in vision_res.message

        capture_res = ScreenStateVerifier().verify_transition(
            _ExplodingCaptureBackend(), TransitionExpectation(timeout_s=0.0)
        )
        assert capture_res.ok is False
        assert capture_res.status == "capture_unavailable"
        assert "screenshot capture failed" in capture_res.message


def test_grounding_resolver_contains_perception_failures(persona: Persona) -> None:
    class _BrokenBackend(DryRunBackend):
        def execute(self, op: str, **args: Any) -> dict[str, Any]:
            if op in {"ui_find", "screenshot"}:
                raise OSError("desktop unavailable")
            return super().execute(op, **args)

    class _BrokenOcr(OcrEngine):
        name = "broken"

        def recognize(self, png_bytes: bytes) -> OcrResult:
            raise RuntimeError("ocr crashed")

    class _BrokenVision(VisionEndpointClient):
        def __init__(self) -> None:
            super().__init__(VisionEndpointConfig(url="http://127.0.0.1:9/x"))

        def locate(self, png_bytes: bytes, description: str, **kwargs: Any) -> Any:
            raise TimeoutError("vision down")

    backend = _BrokenBackend()
    resolver = GroundingResolver(ocr_engine=_BrokenOcr(), vision_client=_BrokenVision())
    spec = TargetSpec(name="Approve", label="Approve")
    assert resolver.resolve(backend, spec) is None
    assert resolver.wait_for_target(backend, spec, timeout_s=0.0) is None

    controller = GroundedPointerController(persona=persona, resolver=resolver)
    result = controller.click_target(backend, spec)
    assert result.ok is False
    assert "target could not be resolved" in result.error
