"""Visual/OCR UI target grounding and human-like pointer execution.

When ``backend.ui_find()`` returns no match (custom Electron/web canvases,
Citrix/RDP sessions, PDF viewers, legacy Win32 controls),
:class:`GroundingResolver` falls back to:

1. ``backend.screenshot()`` PNG fed into an :class:`OcrEngine` to match text
   labels (exact, multi-word span, or fuzzy).
2. A configurable :class:`VisionEndpointClient` to resolve visual
   descriptions when OCR finds no match.

Resolved coordinates are normalised through
:meth:`ActuationBackend.normalised_element_center` and moved along
minimum-jerk / WindMouse trajectories produced by
:mod:`mimichost.kinematics.pointer`.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Literal

from mimichost.actuation.base import ActuationBackend, SafetyPolicy
from mimichost.kinematics.pointer import Desktop, MouseEvent, PointerModel, PointingResult
from mimichost.kinematics.windmouse import windmouse_params_for_distance, windmouse_path
from mimichost.models import Persona, Seeded, clamp
from mimichost.perception.ocr import (
    BoundingBox,
    OcrEngine,
    OcrResult,
    ScreenshotFrame,
    VisionEndpointClient,
)
from mimichost.perception.state import (
    ScreenStateVerifier,
    TransitionExpectation,
    TransitionResult,
)

__all__ = [
    "DEFAULT_SCREEN",
    "GroundedActionResult",
    "GroundedMoveResult",
    "GroundedPointerController",
    "GroundedTarget",
    "GroundingResolver",
    "OcrMatch",
    "TargetSpec",
    "match_ocr_text",
]

DEFAULT_SCREEN: dict[str, int] = {
    "left": 0,
    "top": 0,
    "width": 1920,
    "height": 1080,
}

_MAX_SLEEP_CHUNK_S = 0.5
_EDGE_PUNCT_RE = re.compile(r"^[\W_]+|[\W_]+$")


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _norm_token(text: str) -> str:
    return _EDGE_PUNCT_RE.sub("", text.strip().lower())


def _union_bboxes(boxes: list[BoundingBox]) -> BoundingBox:
    acc = boxes[0]
    for box in boxes[1:]:
        acc = acc.union(box)
    return acc


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """Description of a UI target resolved via UIA, OCR, or a vision model."""

    name: str | None = None
    automation_id: str | None = None
    control_type: str | None = None
    label: str | None = None
    visual_description: str | None = None
    hwnd: int | None = None
    region: tuple[int, int, int, int] | None = None
    min_confidence: float = 0.35
    min_match_score: float = 0.65
    prefer_visual: bool = False

    @property
    def search_label(self) -> str | None:
        return self.label if self.label is not None else self.name


@dataclass(frozen=True, slots=True)
class OcrMatch:
    """Best OCR text match with tight bounding box and quality scores."""

    text: str
    bbox: BoundingBox
    confidence: float
    score: float


@dataclass(frozen=True, slots=True)
class GroundedTarget:
    """Resolved target in both pixel element form and normalised ``[0, 1]`` space."""

    source: Literal["uia", "ocr", "vision"]
    element: dict[str, Any]
    screen: dict[str, int]
    normalised_center: tuple[float, float]
    width_px: float
    height_px: float
    confidence: float = 1.0
    match_score: float = 1.0
    matched_text: str = ""


@dataclass(frozen=True, slots=True)
class GroundedMoveResult:
    """Telemetry for a human-like pointer move to a grounded target."""

    target: GroundedTarget
    pointing: PointingResult
    normalised_points: tuple[tuple[float, float], ...]
    trajectory: Literal["auto", "windmouse"]


@dataclass(frozen=True, slots=True)
class GroundedActionResult:
    """Result of resolving, moving to, clicking, and optionally verifying a target."""

    ok: bool
    target: GroundedTarget | None = None
    move: GroundedMoveResult | None = None
    clicks: tuple[MouseEvent, ...] = ()
    transition: TransitionResult | None = None
    error: str = ""


def _score_pair(query_norm: str, candidate_norm: str) -> float:
    if not query_norm or not candidate_norm:
        return 0.0
    if query_norm == candidate_norm:
        return 1.0
    return SequenceMatcher(None, query_norm, candidate_norm).ratio()


def match_ocr_text(
    query: str,
    ocr_result: OcrResult,
    *,
    min_confidence: float = 0.35,
    min_match_score: float = 0.65,
) -> OcrMatch | None:
    """Find the tightest OCR word span or line matching ``query``."""
    query_norm = _norm_text(query)
    if not query_norm:
        return None
    query_tokens = [_norm_token(tok) for tok in query_norm.split()]
    query_tokens = [tok for tok in query_tokens if tok]
    query_tok_str = " ".join(query_tokens)
    q_len = len(query_tokens)

    best: tuple[float, int, float, int, OcrMatch] | None = None

    def consider(match: OcrMatch, *, is_fallback: bool) -> None:
        nonlocal best
        if match.confidence < min_confidence or match.score < min_match_score:
            return
        area = max(0, match.bbox.width) * max(0, match.bbox.height)
        rank = (round(match.score, 6), 0 if not is_fallback else -1, round(match.confidence, 6), -area)
        if best is None or rank > best[:4]:
            best = (*rank, match)

    for line in ocr_result.lines:
        words = line.words
        if words and q_len > 0:
            norm_words = [_norm_token(w.text) for w in words]
            # Evaluate contiguous word windows sized close to the query length.
            span_lengths = sorted(
                {n for n in (q_len - 1, q_len, q_len + 1) if 1 <= n <= len(words)}
            )
            for span_len in span_lengths:
                for start in range(len(words) - span_len + 1):
                    window_words = words[start : start + span_len]
                    cand_norm = " ".join(
                        tok for tok in norm_words[start : start + span_len] if tok
                    )
                    if not cand_norm:
                        continue
                    score = _score_pair(query_tok_str, cand_norm)
                    if score < min_match_score:
                        continue
                    bbox = _union_bboxes([w.bbox for w in window_words])
                    avg_conf = sum(w.confidence for w in window_words) / len(window_words)
                    consider(
                        OcrMatch(
                            text=" ".join(w.text for w in window_words),
                            bbox=bbox,
                            confidence=avg_conf,
                            score=score,
                        ),
                        is_fallback=False,
                    )

        # Evaluate the whole line (tight fallback when OCR omits word boxes).
        line_norm = _norm_text(line.text)
        if not line_norm:
            continue
        score = _score_pair(query_norm, line_norm)
        is_fallback = False
        if score < min_match_score and not words and query_norm in line_norm:
            score = 0.9
            is_fallback = True
        consider(
            OcrMatch(
                text=line.text,
                bbox=line.bbox,
                confidence=line.confidence,
                score=score,
            ),
            is_fallback=is_fallback,
        )

    return best[4] if best is not None else None


def _screen_from_backend(
    backend: ActuationBackend,
    explicit: dict[str, int] | None,
    default_screen: dict[str, int],
) -> dict[str, int]:
    if explicit is not None:
        return dict(explicit)
    info = getattr(backend, "info", None)
    if isinstance(info, dict):
        raw_screen = info.get("screen")
        if isinstance(raw_screen, dict) and {"width", "height"} <= set(raw_screen.keys()):
            return {
                "left": int(raw_screen.get("left", 0)),
                "top": int(raw_screen.get("top", 0)),
                "width": max(1, int(raw_screen["width"])),
                "height": max(1, int(raw_screen["height"])),
            }
    return dict(default_screen)


def _element_dimensions(element: dict[str, Any]) -> tuple[float, float]:
    width = float(element.get("width", 24.0) or 24.0)
    height = float(element.get("height", 24.0) or 24.0)
    return (max(4.0, width), max(4.0, height))


def _ensure_center_keys(element: dict[str, Any]) -> dict[str, Any]:
    if "center_x" in element or "centerX" in element:
        return element
    left = int(element.get("left", 0))
    top = int(element.get("top", 0))
    width = max(0, int(element.get("width", 0)))
    height = max(0, int(element.get("height", 0)))
    enriched = dict(element)
    enriched["center_x"] = left + width // 2
    enriched["center_y"] = top + height // 2
    return enriched


class GroundingResolver:
    """Resolve UI element coordinates via UIA first, then OCR and vision fallback."""

    def __init__(
        self,
        *,
        ocr_engine: OcrEngine | None = None,
        vision_client: VisionEndpointClient | None = None,
        default_screen: dict[str, int] | None = None,
        on_resolved: Callable[[GroundedTarget, TargetSpec], None] | None = None,
    ) -> None:
        self.ocr_engine = ocr_engine
        self.vision_client = vision_client
        self.default_screen = dict(default_screen or DEFAULT_SCREEN)
        self.on_resolved = on_resolved

    def _emit_resolved(self, grounded: GroundedTarget, target: TargetSpec) -> GroundedTarget:
        if self.on_resolved is not None:
            self.on_resolved(grounded, target)
        return grounded

    def resolve(
        self,
        backend: ActuationBackend,
        target: TargetSpec,
        *,
        screen: dict[str, int] | None = None,
    ) -> GroundedTarget | None:
        """Resolve ``target`` to a :class:`GroundedTarget`, or ``None`` if absent."""
        # 1. Try native UI Automation first unless caller requested visual-only.
        if not target.prefer_visual and (
            target.name is not None
            or target.automation_id is not None
            or target.control_type is not None
        ):
            try:
                uia_hit = self._resolve_uia(backend, target, screen=screen)
            except Exception:
                uia_hit = None
            if uia_hit is not None:
                return self._emit_resolved(uia_hit, target)

        # 2. Fall back to screenshot capture for OCR and/or vision grounding.
        if self.ocr_engine is None and self.vision_client is None:
            return None

        try:
            if target.region is not None:
                rx, ry, rw, rh = target.region
                shot = backend.screenshot(x=rx, y=ry, width=rw, height=rh)
            else:
                shot = backend.screenshot()
            frame = ScreenshotFrame.from_backend_response(shot)
        except Exception:
            frame = None
        if frame is None:
            return None

        if screen is not None:
            desktop_screen = dict(screen)
        elif target.region is None:
            desktop_screen = frame.screen_dict()
        else:
            desktop_screen = _screen_from_backend(backend, None, self.default_screen)

        # 3. Try local OCR label matching.
        search_label = target.search_label
        if self.ocr_engine is not None and search_label:
            try:
                ocr_result = self.ocr_engine.recognize(frame.png_bytes)
            except Exception:
                ocr_result = None
            match = (
                match_ocr_text(
                    search_label,
                    ocr_result,
                    min_confidence=target.min_confidence,
                    min_match_score=target.min_match_score,
                )
                if ocr_result is not None
                else None
            )
            if match is not None:
                elem = match.bbox.to_element_dict(
                    name=match.text,
                    control_type=target.control_type or "Text",
                    offset_x=frame.left,
                    offset_y=frame.top,
                    confidence=match.confidence,
                    source="ocr",
                )
                norm = ActuationBackend.normalised_element_center(elem, desktop_screen)
                width_px, height_px = _element_dimensions(elem)
                return self._emit_resolved(
                    GroundedTarget(
                        source="ocr",
                        element=elem,
                        screen=desktop_screen,
                        normalised_center=norm,
                        width_px=width_px,
                        height_px=height_px,
                        confidence=match.confidence,
                        match_score=match.score,
                        matched_text=match.text,
                    ),
                    target,
                )

        # 4. Try configurable vision model endpoint for descriptions or missed labels.
        description = target.visual_description or search_label
        if self.vision_client is not None and description:
            try:
                vision_match = self.vision_client.locate(
                    frame.png_bytes,
                    description,
                    image_width=frame.width,
                    image_height=frame.height,
                )
            except Exception:
                vision_match = None
            if vision_match is not None and vision_match.confidence >= target.min_confidence:
                elem = vision_match.bbox.to_element_dict(
                    name=vision_match.label,
                    control_type=target.control_type or "Custom",
                    offset_x=frame.left,
                    offset_y=frame.top,
                    confidence=vision_match.confidence,
                    source="vision",
                )
                norm = ActuationBackend.normalised_element_center(elem, desktop_screen)
                width_px, height_px = _element_dimensions(elem)
                return self._emit_resolved(
                    GroundedTarget(
                        source="vision",
                        element=elem,
                        screen=desktop_screen,
                        normalised_center=norm,
                        width_px=width_px,
                        height_px=height_px,
                        confidence=vision_match.confidence,
                        match_score=vision_match.confidence,
                        matched_text=vision_match.label,
                    ),
                    target,
                )

        return None

    def wait_for_target(
        self,
        backend: ActuationBackend,
        target: TargetSpec,
        *,
        screen: dict[str, int] | None = None,
        timeout_s: float = 5.0,
        poll_s: float = 0.25,
    ) -> GroundedTarget | None:
        """Poll :meth:`resolve` until ``target`` appears or ``timeout_s`` expires."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            hit = self.resolve(backend, target, screen=screen)
            if hit is not None:
                return hit
            if time.monotonic() >= deadline:
                return None
            time.sleep(max(0.01, poll_s))

    def _resolve_uia(
        self,
        backend: ActuationBackend,
        target: TargetSpec,
        *,
        screen: dict[str, int] | None,
    ) -> GroundedTarget | None:
        resp = backend.ui_find(
            name=target.name,
            automation_id=target.automation_id,
            control_type=target.control_type,
            hwnd=target.hwnd,
            max_results=5,
        )
        desktop_screen = _screen_from_backend(backend, screen, self.default_screen)
        for raw_elem in resp.get("elements", []):
            if not isinstance(raw_elem, dict):
                continue
            if not raw_elem.get("enabled", True) or raw_elem.get("offscreen", False):
                continue
            elem = _ensure_center_keys(raw_elem)
            norm = ActuationBackend.normalised_element_center(elem, desktop_screen)
            width_px, height_px = _element_dimensions(elem)
            return GroundedTarget(
                source="uia",
                element=elem,
                screen=desktop_screen,
                normalised_center=norm,
                width_px=width_px,
                height_px=height_px,
                confidence=1.0,
                match_score=1.0,
                matched_text=str(elem.get("name", "")),
            )
        return None


def _sleep_with_policy(seconds: float, policy: SafetyPolicy | None) -> None:
    remaining = seconds
    while remaining > 0:
        if policy is not None and policy.kill_switch is not None:
            time.sleep(min(remaining, _MAX_SLEEP_CHUNK_S))
            policy.check_aborted()
            remaining -= _MAX_SLEEP_CHUNK_S
        else:
            time.sleep(remaining)
            break


def _pixel_to_norm(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    denom_x = max(1, width - 1)
    denom_y = max(1, height - 1)
    return (clamp(x / denom_x, 0.0, 1.0), clamp(y / denom_y, 0.0, 1.0))


@dataclass
class GroundedPointerController:
    """Move and click grounded UI targets along human-like kinematic paths."""

    persona: Persona
    resolver: GroundingResolver = field(default_factory=GroundingResolver)
    seed: int | None = None
    policy: SafetyPolicy | None = None
    state_verifier: ScreenStateVerifier | None = None
    cursor_norm: tuple[float, float] = (0.5, 0.5)
    _pointer: PointerModel = field(init=False, repr=False)
    _rng: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        effective_seed = self.seed if self.seed is not None else self.persona.seed
        self._rng = Seeded(effective_seed).stream("pointer")
        self._pointer = PointerModel(
            self.persona,
            self._rng,
            desktop=Desktop(DEFAULT_SCREEN["width"], DEFAULT_SCREEN["height"]),
        )

    def _sync_desktop(self, screen: dict[str, int]) -> tuple[int, int]:
        width = max(1, int(screen.get("width", DEFAULT_SCREEN["width"])))
        height = max(1, int(screen.get("height", DEFAULT_SCREEN["height"])))
        if self._pointer.desktop.width != width or self._pointer.desktop.height != height:
            self._pointer.desktop = Desktop(width, height)
        return (width, height)

    def _windmouse_move(
        self,
        start_px: tuple[float, float],
        target_px: tuple[float, float],
        *,
        target_width_px: float,
        fatigue: float,
    ) -> PointingResult:
        distance = math.dist(start_px, target_px)
        result = PointingResult()
        if distance < 1.0:
            result.events = [MouseEvent(0.0, target_px[0], target_px[1])]
            return result

        result.reaction_ms = self._pointer.reaction_ms()
        total = self._pointer.fitts_duration_ms(distance, target_width_px)
        total *= 1.0 + 0.35 * clamp(fatigue, 0.0, 1.0)
        result.ballistic_ms = total

        params = windmouse_params_for_distance(distance)
        path = list(windmouse_path(start_px, target_px, params, self._rng))
        if not path:
            path = [start_px, target_px]

        step = total / max(1, len(path))
        t = result.reaction_ms
        t0 = t
        events: list[MouseEvent] = []
        for idx, (px, py) in enumerate(path):
            if idx > 0:
                t += step * self._rng.uniform(0.7, 1.3)
            dx, dy = self._pointer.tremor.offset(t - t0, fatigue)
            cx, cy = self._pointer.desktop.clamp_point((px + dx, py + dy))
            events.append(MouseEvent(t, cx, cy))
        events[-1] = MouseEvent(events[-1].t_ms, target_px[0], target_px[1])
        self._pointer.tremor.advance(result.duration_ms)
        result.events = events
        return result

    def move_to_target(
        self,
        backend: ActuationBackend,
        target: GroundedTarget,
        *,
        speed: float = 0.0,
        fatigue: float = 0.0,
        trajectory: Literal["auto", "windmouse"] = "auto",
    ) -> GroundedMoveResult:
        """Route ``target`` through ``normalised_element_center`` and ``PointerModel``."""
        if speed < 0:
            raise ValueError("speed must be >= 0")

        width, height = self._sync_desktop(target.screen)
        denom_x = max(1, width - 1)
        denom_y = max(1, height - 1)
        target_norm = ActuationBackend.normalised_element_center(target.element, target.screen)
        start_px = (self.cursor_norm[0] * denom_x, self.cursor_norm[1] * denom_y)
        target_px = (target_norm[0] * denom_x, target_norm[1] * denom_y)

        if trajectory == "windmouse":
            pointing = self._windmouse_move(
                start_px,
                target_px,
                target_width_px=max(4.0, target.width_px),
                fatigue=fatigue,
            )
        else:
            pointing = self._pointer.move_to(
                start_px,
                target_px,
                start_ms=0.0,
                target_width_px=max(4.0, target.width_px),
                fatigue=fatigue,
            )

        norm_points: list[tuple[float, float]] = []
        prev_t = 0.0
        for ev in pointing.events:
            if self.policy is not None:
                self.policy.check_aborted()
            if speed > 0 and ev.t_ms > prev_t:
                _sleep_with_policy((ev.t_ms - prev_t) / 1000.0 / speed, self.policy)
            prev_t = ev.t_ms
            nx, ny = _pixel_to_norm(ev.x, ev.y, width, height)
            backend.move(nx, ny)
            norm_points.append((nx, ny))

        self.cursor_norm = norm_points[-1] if norm_points else target_norm
        return GroundedMoveResult(
            target=target,
            pointing=pointing,
            normalised_points=tuple(norm_points),
            trajectory=trajectory,
        )

    def click_target(
        self,
        backend: ActuationBackend,
        target: TargetSpec | GroundedTarget,
        *,
        button: Literal["left", "right", "middle"] = "left",
        double: bool = False,
        speed: float = 0.0,
        fatigue: float = 0.0,
        trajectory: Literal["auto", "windmouse"] = "auto",
        screen: dict[str, int] | None = None,
        expect: TransitionExpectation | None = None,
        before_frame: ScreenshotFrame | None = None,
        on_event: Callable[[MouseEvent], None] | None = None,
    ) -> GroundedActionResult:
        """Resolve (if needed), move along a human trajectory, click, and verify state."""
        try:
            resolved = (
                target
                if isinstance(target, GroundedTarget)
                else self.resolver.resolve(backend, target, screen=screen)
            )
        except Exception as exc:
            return GroundedActionResult(
                ok=False,
                error=f"target resolution failed: {type(exc).__name__}: {exc}",
            )
        if resolved is None:
            return GroundedActionResult(ok=False, error="target could not be resolved")

        if self.state_verifier is not None and expect is not None and before_frame is None:
            try:
                before_frame = self.state_verifier.capture_frame(backend)
            except Exception as exc:
                return GroundedActionResult(
                    ok=False,
                    target=resolved,
                    error=f"pre-action screenshot failed: {type(exc).__name__}: {exc}",
                )

        move_result = self.move_to_target(
            backend,
            resolved,
            speed=speed,
            fatigue=fatigue,
            trajectory=trajectory,
        )

        width, height = self._sync_desktop(resolved.screen)
        target_px = (
            resolved.normalised_center[0] * max(1, width - 1),
            resolved.normalised_center[1] * max(1, height - 1),
        )
        clicks = self._pointer.click(target_px, t_ms=0.0, double=double, button=button)
        prev_t = 0.0
        for ev in clicks:
            if self.policy is not None:
                self.policy.check_aborted()
            if speed > 0 and ev.t_ms > prev_t:
                _sleep_with_policy((ev.t_ms - prev_t) / 1000.0 / speed, self.policy)
            prev_t = ev.t_ms
            nx, ny = _pixel_to_norm(ev.x, ev.y, width, height)
            backend.button(ev.button or button, ev.kind == "down", nx, ny)
            if on_event is not None:
                on_event(ev)

        transition: TransitionResult | None = None
        if self.state_verifier is not None and expect is not None:
            try:
                transition = self.state_verifier.verify_transition(
                    backend,
                    expect,
                    before_frame=before_frame,
                )
            except Exception as exc:
                transition = TransitionResult(
                    ok=False,
                    status="perception_error",
                    message=f"verification failed: {type(exc).__name__}: {exc}",
                )
            return GroundedActionResult(
                ok=transition.ok,
                target=resolved,
                move=move_result,
                clicks=tuple(clicks),
                transition=transition,
                error="" if transition.ok else transition.message,
            )

        return GroundedActionResult(
            ok=True,
            target=resolved,
            move=move_result,
            clicks=tuple(clicks),
        )
