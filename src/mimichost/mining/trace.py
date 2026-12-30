"""Pydantic models and IO helpers for authorised session traces.

A session trace captures observed desktop work in a structured, deterministic
form suitable for workflow mining:

* application launches and window focus switches (including window titles)
* UI Automation element identities (name, automation id, control type)
* OCR / vision grounding target labels, bounds and confidences
* pointer, keyboard, scroll, wait and hotkey actions with run-relative timing

Traces are default-deny: ``authorised`` defaults to ``False`` so miners and
loaders can refuse to process sessions that were not explicitly authorised.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from mimichost.models import AppKind

__all__ = [
    "APP_KEYWORDS",
    "SessionTrace",
    "SessionTraceEvent",
    "TargetIdentity",
    "TraceEventKind",
    "infer_app_kind",
    "load_session_trace",
    "load_session_traces",
    "printable_key_char",
    "redact_session_trace",
    "save_session_trace",
    "slugify_identifier",
    "trace_event_from_grounded_target",
]

_SLUG_RE = re.compile(r"[^a-z0-9]+")

#: Ordered hints used to map executable names or window titles onto ``AppKind``.
APP_KEYWORDS: tuple[tuple[str, AppKind], ...] = (
    ("excel", AppKind.SPREADSHEET),
    ("calc", AppKind.SPREADSHEET),
    ("spreadsheet", AppKind.SPREADSHEET),
    ("sheet", AppKind.SPREADSHEET),
    ("winword", AppKind.WORD_PROCESSOR),
    ("word", AppKind.WORD_PROCESSOR),
    ("notepad", AppKind.WORD_PROCESSOR),
    ("writer", AppKind.WORD_PROCESSOR),
    ("acrobat", AppKind.PDF_READER),
    ("sumatrapdf", AppKind.PDF_READER),
    ("foxit", AppKind.PDF_READER),
    ("pdf", AppKind.PDF_READER),
    ("outlook", AppKind.EMAIL),
    ("thunderbird", AppKind.EMAIL),
    ("mail", AppKind.EMAIL),
    ("inbox", AppKind.EMAIL),
    ("teams", AppKind.CHAT),
    ("slack", AppKind.CHAT),
    ("discord", AppKind.CHAT),
    ("chat", AppKind.CHAT),
    ("powershell", AppKind.TERMINAL),
    ("wt.exe", AppKind.TERMINAL),
    ("windowsterminal", AppKind.TERMINAL),
    ("cmd.exe", AppKind.TERMINAL),
    ("terminal", AppKind.TERMINAL),
    ("bash", AppKind.TERMINAL),
    ("explorer", AppKind.FILE_MANAGER),
    ("files", AppKind.FILE_MANAGER),
    ("sap", AppKind.ERP),
    ("netsuite", AppKind.ERP),
    ("erp", AppKind.ERP),
    ("chrome", AppKind.BROWSER),
    ("msedge", AppKind.BROWSER),
    ("edge", AppKind.BROWSER),
    ("firefox", AppKind.BROWSER),
    ("browser", AppKind.BROWSER),
)


def slugify_identifier(text: str, *, default: str = "item", max_length: int = 48) -> str:
    """Normalise arbitrary labels into stable lowercase snake_case keys."""
    cleaned = _SLUG_RE.sub("_", text.strip().lower()).strip("_")
    if not cleaned:
        return default
    return cleaned[:max_length].rstrip("_") or default


def infer_app_kind(
    app: str | AppKind | None = None,
    *,
    executable: str | None = None,
    process: str | None = None,
    window_title: str | None = None,
) -> AppKind | None:
    """Best-effort mapping from explicit app, process, or window title to ``AppKind``."""
    if isinstance(app, AppKind):
        return app
    if isinstance(app, str) and app.strip():
        raw = app.strip().lower()
        try:
            return AppKind(raw)
        except ValueError:
            pass
    haystacks = [
        value.lower()
        for value in (app, process, executable, window_title)
        if value and value.strip()
    ]
    for text in haystacks:
        for keyword, kind in APP_KEYWORDS:
            if keyword in text:
                return kind
    return None


class TraceEventKind(str, Enum):
    """Semantic and low-level event types recorded in a session trace."""

    APP_LAUNCH = "app_launch"
    APP_SWITCH = "app_switch"
    WINDOW_CHANGE = "window_change"
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    SCROLL = "scroll"
    TYPE_TEXT = "type_text"
    PRESS_KEY = "press_key"
    HOTKEY = "hotkey"
    WAIT = "wait"
    READ = "read"
    MOUSE_MOVE = "mouse_move"
    TARGET_OBSERVED = "target_observed"
    TASK_BOUNDARY = "task_boundary"


class TargetIdentity(BaseModel):
    """Semantic identity and normalised bounds of a UI target.

    Combines UI Automation identifiers, OCR text labels, and vision model
    descriptions into one reviewable, serialisable structure.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Logical source that identified this target.
    source: Literal["uia", "ocr", "vision", "heuristic", "manual"] = "heuristic"
    #: UIA ``Name`` property if available.
    name: str | None = None
    #: UIA ``AutomationId`` property if available.
    automation_id: str | None = None
    #: UIA ``ControlType`` (e.g. ``Button``, ``Edit``) if available.
    control_type: str | None = None
    #: OCR or human-assigned label text.
    label: str | None = None
    #: Vision-model description when text labels are unavailable.
    visual_description: str | None = None
    #: Normalised bounding box ``(cx, cy, w, h)`` in ``[0, 1]`` desktop space.
    bbox: tuple[float, float, float, float] | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    matched_text: str = ""

    def best_label(self) -> str | None:
        """Return the most informative human-readable label for this target."""
        for candidate in (
            self.label,
            self.name,
            self.matched_text,
            self.visual_description,
            self.automation_id,
        ):
            if candidate and candidate.strip():
                return candidate.strip()
        return None

    def canonical_key(self) -> str | None:
        """Return a deterministic identifier preferring stable UIA ids."""
        for candidate in (
            self.automation_id,
            self.label,
            self.name,
            self.matched_text,
            self.visual_description,
        ):
            if candidate and candidate.strip():
                return slugify_identifier(candidate)
        return None


class SessionTraceEvent(BaseModel):
    """Single observed event in run-relative milliseconds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Milliseconds elapsed since trace start.
    t_ms: float = Field(ge=0.0)
    kind: TraceEventKind
    #: Optional duration of the action/dwell in milliseconds.
    duration_ms: float = Field(default=0.0, ge=0.0)
    app: AppKind | None = None
    executable: str | None = None
    window_title: str | None = None
    #: Normalised desktop coordinates ``[0, 1]`` when applicable.
    x: float | None = Field(default=None, ge=0.0, le=1.0)
    y: float | None = Field(default=None, ge=0.0, le=1.0)
    button: Literal["left", "right", "middle"] | None = None
    wheel_delta: int | None = None
    key: str | None = None
    keys: tuple[str, ...] = ()
    text: str | None = None
    target: TargetIdentity | None = None
    #: Free-form annotation / extra context preserved for auditability.
    metadata: dict[str, Any] = Field(default_factory=dict)

    def resolved_app(self) -> AppKind | None:
        """Return ``self.app`` or infer it from executable / window title."""
        return infer_app_kind(
            self.app,
            executable=self.executable,
            window_title=self.window_title,
        )


class SessionTrace(BaseModel):
    """Authorised recording of an observed work session."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "1.0"
    session_id: str = Field(min_length=1)
    #: Explicit authorisation flag; miners default-deny unauthorised traces.
    authorised: bool = False
    persona_id: str | None = None
    source: str = "observed"
    desktop: tuple[int, int] = (1920, 1080)
    started_at: datetime | None = None
    events: tuple[SessionTraceEvent, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        if not self.events:
            return 0.0
        return max(e.t_ms + e.duration_ms for e in self.events)


def redact_session_trace(
    trace: SessionTrace,
    *,
    typing_coalesce_gap_ms: float = 1_500.0,
) -> SessionTrace:
    """Return a copy of ``trace`` with typed content replaced by a placeholder.

    Literal :class:`TraceEventKind.TYPE_TEXT` text is replaced with
    ``"{input_text}"``. Runs of consecutive printable single-character
    ``PRESS_KEY`` events are coalesced into one redacted ``TYPE_TEXT`` event so
    that raw keystrokes cannot be reconstructed from a stored learning trace.
    Non-character keys (for example ``enter``) and hotkeys are preserved.

    The returned trace is deterministic and safe to persist inside a learning
    workspace when raw typed content must not be retained.
    """
    placeholder = "{input_text}"
    events = list(trace.events)
    out: list[SessionTraceEvent] = []
    idx = 0
    while idx < len(events):
        ev = events[idx]
        if ev.kind is TraceEventKind.PRESS_KEY and _is_printable_char_key(ev):
            run = [ev]
            prev_end = ev.t_ms + ev.duration_ms
            j = idx + 1
            while j < len(events):
                nxt = events[j]
                if not (nxt.kind is TraceEventKind.PRESS_KEY and _is_printable_char_key(nxt)):
                    break
                if nxt.app != ev.app or nxt.window_title != ev.window_title:
                    break
                gap = nxt.t_ms - prev_end
                if gap < 0.0 or gap > typing_coalesce_gap_ms:
                    break
                run.append(nxt)
                prev_end = max(prev_end, nxt.t_ms + nxt.duration_ms)
                j += 1
            first = run[0]
            last = run[-1]
            out.append(
                SessionTraceEvent(
                    t_ms=first.t_ms,
                    kind=TraceEventKind.TYPE_TEXT,
                    duration_ms=max(0.0, (last.t_ms + last.duration_ms) - first.t_ms),
                    app=first.app,
                    executable=first.executable,
                    window_title=first.window_title,
                    text=placeholder,
                    metadata={"redacted": True},
                )
            )
            idx = j
            continue
        if ev.text:
            ev = ev.model_copy(update={"text": placeholder})
        out.append(ev)
        idx += 1
    return trace.model_copy(update={"events": tuple(out)})


def printable_key_char(key: str | None) -> str | None:
    """Return the character produced by a printable logical key, if any.

    The actuation protocol spells the space bar as ``"space"``; traces and
    typing runs represent it as a literal space so keyboard capture from replay
    coalesces into the same text runs as observed typing.
    """
    if key == "space":
        return " "
    if key and len(key) == 1 and key.isprintable():
        return key
    return None


def _is_printable_char_key(ev: SessionTraceEvent) -> bool:
    return printable_key_char(ev.key) is not None


def trace_event_from_grounded_target(
    grounded: Any,
    spec: Any | None = None,
    *,
    t_ms: float = 0.0,
    app: AppKind | None = None,
    window_title: str | None = None,
) -> SessionTraceEvent:
    """Convert a ``GroundedTarget`` (and optional ``TargetSpec``) into a trace event."""
    elem = getattr(grounded, "element", {}) or {}
    screen = getattr(grounded, "screen", {}) or {}
    screen_w = max(1.0, float(screen.get("width", 1920)))
    screen_h = max(1.0, float(screen.get("height", 1080)))
    norm_center = getattr(grounded, "normalised_center", (0.5, 0.5))
    cx = max(0.0, min(1.0, float(norm_center[0])))
    cy = max(0.0, min(1.0, float(norm_center[1])))
    width_px = max(1.0, float(getattr(grounded, "width_px", elem.get("width", 24.0)) or 24.0))
    height_px = max(1.0, float(getattr(grounded, "height_px", elem.get("height", 24.0)) or 24.0))
    w_norm = max(0.002, min(1.0, width_px / screen_w))
    h_norm = max(0.002, min(1.0, height_px / screen_h))
    source = str(getattr(grounded, "source", "uia"))
    if source not in ("uia", "ocr", "vision"):
        source = "heuristic"
    matched_text = str(getattr(grounded, "matched_text", "") or "")
    confidence = max(0.0, min(1.0, float(getattr(grounded, "confidence", 1.0))))

    name = elem.get("name")
    automation_id = elem.get("automationId") or elem.get("automation_id")
    control_type = elem.get("controlType") or elem.get("control_type")
    label = getattr(spec, "label", None) if spec is not None else None
    visual_description = getattr(spec, "visual_description", None) if spec is not None else None
    if name is None and spec is not None:
        name = getattr(spec, "name", None)
    if automation_id is None and spec is not None:
        automation_id = getattr(spec, "automation_id", None)
    if control_type is None and spec is not None:
        control_type = getattr(spec, "control_type", None)

    target = TargetIdentity(
        source=source,  # type: ignore[arg-type]
        name=str(name) if name is not None else None,
        automation_id=str(automation_id) if automation_id else None,
        control_type=str(control_type) if control_type else None,
        label=str(label) if label else (matched_text or None),
        visual_description=str(visual_description) if visual_description else None,
        bbox=(cx, cy, w_norm, h_norm),
        confidence=confidence,
        matched_text=matched_text,
    )
    return SessionTraceEvent(
        t_ms=max(0.0, t_ms),
        kind=TraceEventKind.TARGET_OBSERVED,
        app=app,
        window_title=window_title,
        x=cx,
        y=cy,
        target=target,
        metadata={"match_score": float(getattr(grounded, "match_score", 1.0))},
    )


def save_session_trace(trace: SessionTrace, path: str | Path) -> Path:
    """Write a :class:`SessionTrace` as JSON or JSONL (header + event lines)."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() in (".jsonl", ".ndjson"):
        meta = trace.model_dump(mode="json", exclude={"events"})
        with dest.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps({"record_type": "session_meta", **meta}) + "\n")
            for ev in trace.events:
                fh.write(
                    json.dumps({"record_type": "event", **ev.model_dump(mode="json")}) + "\n"
                )
    else:
        dest.write_text(trace.model_dump_json(indent=2), encoding="utf-8")
    return dest


def load_session_trace(path: str | Path) -> SessionTrace:
    """Load a :class:`SessionTrace` from JSON or JSONL."""
    src = Path(path)
    raw = src.read_text(encoding="utf-8-sig")
    if src.suffix.lower() in (".jsonl", ".ndjson"):
        meta: dict[str, Any] = {}
        events: list[SessionTraceEvent] = []
        for line_no, line in enumerate(raw.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{src}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"{src}:{line_no}: expected a JSON object")
            rec_type = payload.pop("record_type", None)
            if rec_type == "session_meta":
                meta = payload
            elif rec_type == "event" or ("kind" in payload and "t_ms" in payload):
                events.append(SessionTraceEvent.model_validate(payload))
            else:
                # Ignore unrelated legacy lines cleanly? Reject unexpected schema explicitly.
                raise ValueError(f"{src}:{line_no}: unrecognised session trace record")
        if "session_id" not in meta:
            meta["session_id"] = src.stem
        meta["events"] = tuple(events)
        return SessionTrace.model_validate(meta)

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{src}: invalid JSON: {exc}") from exc
    return SessionTrace.model_validate(payload)


def load_session_traces(paths: Iterable[str | Path]) -> list[SessionTrace]:
    """Load multiple session traces, sorted stably by ``session_id``."""
    traces = [load_session_trace(p) for p in paths]
    traces.sort(key=lambda t: t.session_id)
    return traces
