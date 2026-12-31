"""Actuation backends and timeline replay.

The core never touches the operating system directly.  It emits a
:class:`RunPlan`; a backend replays it.  Three implementations exist:

* :class:`DryRunBackend` — records the commands, changes nothing.  Used by
  tests, CI and the dashboard's preview mode.
* :class:`AgentBackend` — streams commands to the Windows agent over the
  loopback protocol.
* :class:`RecordingBackend` — wraps another backend and writes everything to
  a JSONL trace for evidence and debugging.

Replay lives here rather than in the agent because the timeline is a
*simulation* artefact: the agent's job is to execute individual input
primitives as fast as possible, and pacing belongs to the model that produced
the timing in the first place.
"""

from __future__ import annotations

import contextlib
import json
import ntpath
import posixpath
import socket
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from mimichost.actuation.protocol import PROTOCOL_VERSION, AgentError, Reply, Request
from mimichost.models import AppKind, InputEvent, InputKind, Persona, RunPlan

if TYPE_CHECKING:
    from mimichost.mining.trace import SessionTrace, SessionTraceEvent

__all__ = [
    "ActuationBackend",
    "AgentBackend",
    "BackendStats",
    "DryRunBackend",
    "RecordingBackend",
    "SafetyPolicy",
    "ScreenStateTransitionError",
    "canonicalise_executable",
    "replay_plan",
]


def canonicalise_executable(raw: str) -> str:
    """Normalise an executable path for strict allow-list comparison.

    Rejects UNC/device paths (``\\\\server\\share\\...``, ``\\\\?\\...``,
    ``\\\\.\\...``) and control characters.  Windows and POSIX absolute paths
    keep their full directory prefix (with ``.``/``..`` resolved) so
    allow-listing ``C:\\Windows\\System32\\notepad.exe`` never permits
    ``C:\\Temp\\notepad.exe``.  Bare names remain bare names and only match
    exact bare entries.
    """
    cleaned = raw.strip()
    if not cleaned:
        raise PermissionError("executable path must not be empty")
    if any(ch in cleaned for ch in ("\r", "\n", "\x00")):
        raise PermissionError("executable path must not contain control characters")
    win = cleaned.replace("/", "\\")
    if win.startswith("\\\\"):
        raise PermissionError(f"UNC or device path {raw!r} is not allowed")
    # Windows drive-letter path (e.g. C:\Windows\System32\notepad.exe)
    if len(win) >= 3 and win[0].isalpha() and win[1] == ":" and win[2] == "\\":
        norm = ntpath.normpath(win)
        if norm.startswith("\\\\"):
            raise PermissionError(f"UNC or device path {raw!r} is not allowed")
        return norm.lower()
    # POSIX absolute path (e.g. /usr/bin/env)
    if cleaned.startswith("/"):
        return posixpath.normpath(cleaned)
    # Relative path with directory separator -> normalise without stripping dirs.
    if "\\" in win:
        return ntpath.normpath(win).lower()
    return win.lower()


# --------------------------------------------------------------------------- #
# Safety
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SafetyPolicy:
    """Guard rails that every armed run must satisfy.

    Default-deny on process launches is intentional: a simulation engine that
    can start any binary is a liability, not a tool.
    """

    allowed_executables: frozenset[str] = frozenset()
    max_duration_s: float = 8 * 3600.0
    max_events: int = 500_000
    allow_launch: bool = False
    kill_switch: Path | None = None

    def check_launch(self, executable: str) -> None:
        if not self.allow_launch:
            raise PermissionError("process launching is disabled by the safety policy")
        target = canonicalise_executable(executable)
        allowed = {canonicalise_executable(entry) for entry in self.allowed_executables}
        if target not in allowed:
            raise PermissionError(
                f"{target!r} is not in the allow-list: {sorted(allowed)}"
            )

    def check_aborted(self) -> None:
        if self.kill_switch is not None and self.kill_switch.exists():
            raise KeyboardInterrupt("kill switch file present")

    def validate_plan(self, plan: RunPlan) -> None:
        if plan.duration_s > self.max_duration_s:
            raise ValueError(f"plan duration {plan.duration_s:.0f}s exceeds policy limit")
        if len(plan.inputs) > self.max_events:
            raise ValueError(f"plan has {len(plan.inputs)} events, policy limit {self.max_events}")


class ScreenStateVerifierLike(Protocol):
    """Structural interface so ``replay_plan`` can verify screen transitions."""

    def capture_frame(self, backend: ActuationBackend) -> Any: ...

    def verify_transition(
        self,
        backend: ActuationBackend,
        *,
        before_frame: Any = None,
    ) -> Any: ...


class ScreenStateTransitionError(RuntimeError):
    """Raised when a screen-state transition check fails during replay.

    Replay is fail-closed by default: an unexpected dialog, error banner,
    loading timeout, or perception failure stops the plan before the next
    workflow step.  Pass ``abort_on_state_error=False`` to record the error and
    continue instead.
    """


@dataclass
class BackendStats:
    commands: int = 0
    moves: int = 0
    clicks: int = 0
    keys: int = 0
    launches: int = 0
    wall_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)


class ActuationBackend(ABC):
    """Minimal command surface shared by every backend."""

    def __init__(self) -> None:
        self.stats = BackendStats()

    # -- primitives --------------------------------------------------------
    @abstractmethod
    def execute(self, op: str, **args: Any) -> dict[str, Any]: ...

    def record_task_boundary(self, label: str = "") -> None:
        """Optional observer hook for recording wrappers; other backends ignore it."""
        return None

    def move(self, x: float, y: float) -> dict[str, Any]:
        self.stats.moves += 1
        return self.execute("move", x=x, y=y)

    def button(self, button: str, down: bool, x: float | None = None, y: float | None = None) -> dict[str, Any]:
        self.stats.clicks += 1
        return self.execute("button", button=button, down=down, x=x, y=y)

    def wheel(self, delta: int) -> dict[str, Any]:
        return self.execute("wheel", delta=delta)

    def key(self, key: str, down: bool) -> dict[str, Any]:
        self.stats.keys += 1
        return self.execute("key", key=key, down=down)

    def text(self, text: str) -> dict[str, Any]:
        """Send literal text via the OS Unicode path (fast, non-kinematic)."""
        self.stats.keys += len(text)
        return self.execute("text", text=text)

    def launch(self, executable: str, arguments: str = "") -> dict[str, Any]:
        self.stats.launches += 1
        return self.execute("launch", executable=executable, arguments=arguments)

    def focus(self, match: str) -> dict[str, Any]:
        return self.execute("focus", match=match)

    def windows(self) -> dict[str, Any]:
        return self.execute("windows")

    def active_window(self) -> dict[str, Any]:
        return self.execute("active_window")

    def screenshot(
        self,
        *,
        x: int | None = None,
        y: int | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {}
        if x is not None:
            args["x"] = x
        if y is not None:
            args["y"] = y
        if width is not None:
            args["width"] = width
        if height is not None:
            args["height"] = height
        return self.execute("screenshot", **args)

    def wait_for_window(
        self,
        match: str,
        *,
        timeout_s: float = 5.0,
        poll_s: float = 0.25,
    ) -> dict[str, Any] | None:
        """Poll ``windows()`` until a matching visible window appears."""
        needle = match.replace("/", "\\").rsplit("\\", 1)[-1].lower()
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            resp = self.windows()
            for win in resp.get("windows", []):
                proc = str(win.get("process", "")).lower()
                title = str(win.get("title", "")).lower()
                if needle and (needle == proc or needle in title or needle in proc):
                    return dict(win)
            if time.monotonic() >= deadline:
                return None
            time.sleep(max(0.01, poll_s))

    def verify_focus(
        self,
        match: str,
        *,
        retries: int = 2,
        delay_s: float = 0.25,
    ) -> bool:
        """Verify that ``match`` is the foreground window, retrying focus if needed."""
        needle = match.replace("/", "\\").rsplit("\\", 1)[-1].lower()
        for attempt in range(max(1, retries + 1)):
            active = self.active_window().get("window")
            if isinstance(active, dict):
                proc = str(active.get("process", "")).lower()
                title = str(active.get("title", "")).lower()
                if needle and (needle == proc or needle in title or needle in proc):
                    return True
            if attempt < retries:
                try:
                    self.focus(match)
                except AgentError as exc:
                    self.stats.errors.append(str(exc))
                time.sleep(max(0.01, delay_s))
        return False

    def ui_tree(
        self,
        *,
        hwnd: int | None = None,
        max_depth: int = 4,
        max_nodes: int = 200,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"max_depth": max_depth, "max_nodes": max_nodes}
        if hwnd is not None:
            args["hwnd"] = hwnd
        return self.execute("ui_tree", **args)

    def ui_find(
        self,
        *,
        name: str | None = None,
        automation_id: str | None = None,
        control_type: str | None = None,
        hwnd: int | None = None,
        max_depth: int = 6,
        max_results: int = 20,
        exact_name: bool = False,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"max_depth": max_depth, "max_results": max_results}
        if name is not None:
            args["name"] = name
        if automation_id is not None:
            args["automation_id"] = automation_id
        if control_type is not None:
            args["control_type"] = control_type
        if hwnd is not None:
            args["hwnd"] = hwnd
        if exact_name:
            args["exact_name"] = True
        return self.execute("ui_find", **args)

    def ui_invoke(
        self,
        *,
        name: str | None = None,
        automation_id: str | None = None,
        control_type: str | None = None,
        hwnd: int | None = None,
        exact_name: bool = False,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {}
        if name is not None:
            args["name"] = name
        if automation_id is not None:
            args["automation_id"] = automation_id
        if control_type is not None:
            args["control_type"] = control_type
        if hwnd is not None:
            args["hwnd"] = hwnd
        if exact_name:
            args["exact_name"] = True
        return self.execute("ui_invoke", **args)

    def ui_set_text(
        self,
        text: str,
        *,
        name: str | None = None,
        automation_id: str | None = None,
        control_type: str | None = None,
        hwnd: int | None = None,
        exact_name: bool = False,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {"text": text}
        if name is not None:
            args["name"] = name
        if automation_id is not None:
            args["automation_id"] = automation_id
        if control_type is not None:
            args["control_type"] = control_type
        if hwnd is not None:
            args["hwnd"] = hwnd
        if exact_name:
            args["exact_name"] = True
        return self.execute("ui_set_text", **args)

    def wait_for_element(
        self,
        *,
        name: str | None = None,
        automation_id: str | None = None,
        control_type: str | None = None,
        hwnd: int | None = None,
        timeout_s: float = 5.0,
        poll_s: float = 0.25,
    ) -> dict[str, Any] | None:
        """Poll ``ui_find()`` until a matching enabled UI element appears."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            resp = self.ui_find(
                name=name,
                automation_id=automation_id,
                control_type=control_type,
                hwnd=hwnd,
                max_results=5,
            )
            for elem in resp.get("elements", []):
                if elem.get("enabled", True):
                    return dict(elem)
            if time.monotonic() >= deadline:
                return None
            time.sleep(max(0.01, poll_s))

    @staticmethod
    def normalised_element_center(
        element: dict[str, Any],
        screen: dict[str, Any],
    ) -> tuple[float, float]:
        """Convert UIA, OCR, or vision pixel center coordinates to normalised ``[0, 1]`` space."""
        left = int(screen.get("left", 0))
        top = int(screen.get("top", 0))
        width = max(1, int(screen.get("width", 1920)) - 1)
        height = max(1, int(screen.get("height", 1080)) - 1)
        cx = int(element.get("center_x", element.get("centerX", left)))
        cy = int(element.get("center_y", element.get("centerY", top)))
        nx = max(0.0, min(1.0, (cx - left) / width))
        ny = max(0.0, min(1.0, (cy - top) / height))
        return (nx, ny)

    def close(self) -> None:
        return None

    def __enter__(self) -> ActuationBackend:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# Dry run
# --------------------------------------------------------------------------- #


class DryRunBackend(ActuationBackend):
    """Record commands without touching the machine."""

    def __init__(self, *, pace: bool = False) -> None:
        super().__init__()
        self.pace = pace
        self.log: list[dict[str, Any]] = []
        self._last = time.monotonic()

    def execute(self, op: str, **args: Any) -> dict[str, Any]:
        self.stats.commands += 1
        entry = {"t": round(time.monotonic() - self._last, 4), "op": op, **args}
        self.log.append(entry)
        if op == "windows":
            return {"windows": []}
        if op == "active_window":
            return {"window": None}
        if op == "screenshot":
            return {
                "png_base64": "",
                "left": args.get("x", 0),
                "top": args.get("y", 0),
                "width": args.get("width", 1920),
                "height": args.get("height", 1080),
            }
        if op in ("ui_tree", "ui_find"):
            return {"elements": []}
        if op == "ui_invoke":
            return {"invoked": True, "method": "dryrun"}
        if op == "ui_set_text":
            return {"set": True}
        return {"recorded": True, "index": len(self.log) - 1}


# --------------------------------------------------------------------------- #
# Recording wrapper
# --------------------------------------------------------------------------- #

_MODIFIER_KEYS = frozenset({"ctrl", "control", "alt", "win", "meta", "cmd", "command", "super"})


@dataclass(slots=True)
class _PendingKey:
    """A logical key hold awaiting its key-up event."""

    down_t: float
    shift_held: bool = False
    modifiers: tuple[str, ...] = ()
    start_t: float = 0.0


class RecordingBackend(ActuationBackend):
    """Transparent wrapper that appends every command to a JSONL file.

    When ``session_trace`` (or ``record_session=True``) is supplied, it also
    captures a structured :class:`~mimichost.mining.SessionTrace` enriched with
    pointer trajectories (``mouse_move``), key press durations and modifier
    chords, active window titles, UIA element identities, and grounded
    perception observations while preserving the legacy
    ``{"op": op, **args}`` JSONL log.
    """

    def __init__(
        self,
        inner: ActuationBackend,
        path: str | Path,
        *,
        session_trace: str | Path | None = None,
        record_session: bool = False,
        session_id: str | None = None,
        authorised: bool = False,
        persona_id: str | None = None,
        desktop: tuple[int, int] = (1920, 1080),
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        super().__init__()
        self.inner = inner
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

        self.session_trace_path: Path | None = Path(session_trace) if session_trace is not None else None
        self._record_session = bool(record_session or self.session_trace_path is not None)
        self._session_id = session_id or self.path.stem
        self._authorised = authorised
        self._persona_id = persona_id
        self._desktop = desktop
        self._clock_fn = clock_fn
        self._pinned_trace_ms: float | None = None
        self._trace_origin = time.monotonic()
        self._session_events: list[SessionTraceEvent] = []
        self._current_app: AppKind | None = None
        self._current_window: str | None = None
        self._mouse_down_at: dict[str, tuple[float, float | None, float | None]] = {}
        # Key-down timestamps are kept until key-up so PRESS_KEY carries the
        # full hold duration; modifier chords become HOTKEY events.  Per-key
        # queues preserve overlapping presses (fast repeats / rolling keys).
        # Each modifier entry is (down_t, used_in_chord_or_shifted_key).
        self._modifier_downs: dict[str, list[tuple[float, bool]]] = {}
        self._key_down_at: dict[str, list[_PendingKey]] = {}
        self._shift_downs: list[tuple[float, bool]] = []

    def set_trace_time(self, t_ms: float) -> None:
        """Pin session-trace timestamps to an external timeline (e.g. replay ``t_ms``).

        Replay with ``speed <= 0`` executes commands in a tight loop, so wall
        clock deltas collapse to near zero.  The CLI calls this before each
        dispatched :class:`~mimichost.models.InputEvent` so captured hold
        durations, pointer trajectories, and idle gaps retain the plan's
        run-relative timing.
        """
        self._pinned_trace_ms = max(0.0, float(t_ms))

    def _trace_ms(self) -> float:
        if self._pinned_trace_ms is not None:
            return self._pinned_trace_ms
        if self._clock_fn is not None:
            return max(0.0, float(self._clock_fn()))
        return max(0.0, (time.monotonic() - self._trace_origin) * 1000.0)

    def record_event(self, event: SessionTraceEvent) -> None:
        """Append an explicit structured session trace event."""
        if not self._record_session:
            return
        self._session_events.append(event)

    def record_task_boundary(self, label: str = "") -> None:
        """Mark a task/job boundary so mining can segment repeated work items."""
        if not self._record_session:
            return
        from mimichost.mining.trace import SessionTraceEvent, TraceEventKind

        self._session_events.append(
            SessionTraceEvent(
                t_ms=self._trace_ms(),
                kind=TraceEventKind.TASK_BOUNDARY,
                app=self._current_app,
                window_title=self._current_window,
                metadata={"label": label} if label else {},
            )
        )

    def record_target_observation(
        self,
        *,
        label: str,
        x: float | None = None,
        y: float | None = None,
        source: str = "heuristic",
        automation_id: str | None = None,
        confidence: float = 0.85,
    ) -> None:
        """Record a target observation derived from replay metadata.

        Used by CLI replay to attach the workflow UI-region key (carried on
        :class:`~mimichost.models.InputEvent.label`) to pointer actions when no
        live :class:`GroundingResolver` is in the loop. Live and office runs
        should prefer :meth:`record_perception` with real UIA/OCR/vision output.
        """
        if not self._record_session or not label:
            return
        from mimichost.mining.trace import (
            SessionTraceEvent,
            TargetIdentity,
            TraceEventKind,
        )

        nx = max(0.0, min(1.0, float(x))) if x is not None else None
        ny = max(0.0, min(1.0, float(y))) if y is not None else None
        bbox = (nx, ny, 0.04, 0.025) if nx is not None and ny is not None else None
        target_source = source if source in ("uia", "ocr", "vision", "heuristic", "manual") else "heuristic"
        target = TargetIdentity(
            source=target_source,  # type: ignore[arg-type]
            name=label,
            label=label,
            automation_id=automation_id or None,
            bbox=bbox,
            confidence=max(0.0, min(1.0, confidence)),
            matched_text=label,
        )
        self._session_events.append(
            SessionTraceEvent(
                t_ms=self._trace_ms(),
                kind=TraceEventKind.TARGET_OBSERVED,
                app=self._current_app,
                window_title=self._current_window,
                x=nx,
                y=ny,
                target=target,
            )
        )

    def record_perception(self, grounded: Any, spec: Any | None = None) -> None:
        """Record a grounded UIA/OCR/vision target observation on the trace."""
        if not self._record_session:
            return
        from mimichost.mining.trace import trace_event_from_grounded_target

        ev = trace_event_from_grounded_target(
            grounded,
            spec,
            t_ms=self._trace_ms(),
            app=self._current_app,
            window_title=self._current_window,
        )
        self._session_events.append(ev)

    def __enter__(self) -> RecordingBackend:
        return self

    def build_session_trace(self) -> SessionTrace:
        """Build the captured :class:`SessionTrace` from recorded events."""
        from mimichost.mining.trace import SessionTrace

        # Key-up events carry the original key-down timestamp, so sort stably
        # to keep the exported trace chronological for auditing and redaction.
        ordered = sorted(self._session_events, key=lambda event: event.t_ms)
        return SessionTrace(
            session_id=self._session_id,
            authorised=self._authorised,
            persona_id=self._persona_id,
            source="recording_backend",
            desktop=self._desktop,
            events=tuple(ordered),
        )

    def execute(self, op: str, **args: Any) -> dict[str, Any]:
        self._fh.write(json.dumps({"op": op, **args}, default=str) + "\n")
        self._fh.flush()
        self.stats.commands += 1
        before_errors = len(self.inner.stats.errors)
        t_ms = self._trace_ms() if self._record_session else 0.0
        try:
            response = self.inner.execute(op, **args)
        finally:
            if len(self.inner.stats.errors) > before_errors:
                self.stats.errors.extend(self.inner.stats.errors[before_errors:])
        if self._record_session:
            self._capture_session_event(op, args, response, t_ms)
        return response

    def _emit_press_key(
        self,
        key: str,
        down_t: float,
        up_t: float,
        *,
        modifiers: tuple[str, ...] = (),
        modifier_key: bool = False,
    ) -> None:
        from mimichost.mining.trace import SessionTraceEvent, TraceEventKind

        metadata: dict[str, Any] = {}
        if modifiers:
            metadata["modifiers"] = list(modifiers)
        if modifier_key:
            metadata["modifier"] = True
        self._session_events.append(
            SessionTraceEvent(
                t_ms=down_t,
                duration_ms=max(0.0, up_t - down_t),
                kind=TraceEventKind.PRESS_KEY,
                app=self._current_app,
                window_title=self._current_window,
                key=key,
                metadata=metadata,
            )
        )

    def _active_modifiers(self) -> list[tuple[str, float]]:
        active: list[tuple[str, float]] = []
        for name, downs in self._modifier_downs.items():
            if downs:
                active.append((name, downs[0][0]))
        return sorted(active, key=lambda item: (item[1], item[0]))

    def _mark_active_modifiers_used(self) -> None:
        for name, downs in list(self._modifier_downs.items()):
            if downs:
                self._modifier_downs[name] = [(down_t, True) for down_t, _ in downs]
        if self._shift_downs:
            self._shift_downs = [(down_t, True) for down_t, _ in self._shift_downs]

    def _capture_key_event(self, args: dict[str, Any], t_ms: float) -> None:
        from mimichost.mining.trace import SessionTraceEvent, TraceEventKind

        key = str(args.get("key", ""))
        if not key:
            return
        down = bool(args.get("down", False))

        # Shift is recorded as modifier metadata on the produced key/chord
        # rather than as standalone PRESS_KEY noise around every capital.  A
        # shift tap that produces no key is still preserved on release.
        if key == "shift":
            if down:
                self._shift_downs.append((t_ms, False))
            elif self._shift_downs:
                down_t, used = self._shift_downs.pop(0)
                if not used:
                    self._emit_press_key(key, down_t, t_ms, modifier_key=True)
            return

        if key in _MODIFIER_KEYS:
            if down:
                self._modifier_downs.setdefault(key, []).append((t_ms, False))
                return
            downs = self._modifier_downs.get(key)
            if not downs:
                return
            down_t, used = downs.pop(0)
            if not downs:
                self._modifier_downs.pop(key, None)
            if not used:
                self._emit_press_key(key, down_t, t_ms, modifier_key=True)
            return

        if down:
            active = self._active_modifiers()
            mods = tuple(name for name, _ in active)
            shift_held = bool(self._shift_downs)
            starts = [t_ms, *(down for _, down in active)]
            if shift_held:
                starts.append(self._shift_downs[0][0])
            # Mark every currently held modifier as consumed by this key so
            # its eventual key-up does not also look like a standalone tap.
            if mods or shift_held:
                self._mark_active_modifiers_used()
            self._key_down_at.setdefault(key, []).append(
                _PendingKey(
                    down_t=t_ms,
                    shift_held=shift_held,
                    modifiers=mods,
                    start_t=min(starts),
                )
            )
            return

        presses = self._key_down_at.get(key)
        if not presses:
            return
        pending = presses.pop(0)
        if not presses:
            self._key_down_at.pop(key, None)
        if pending.modifiers:
            chord = list(pending.modifiers)
            if pending.shift_held:
                chord.append("shift")
            chord.append(key)
            self._session_events.append(
                SessionTraceEvent(
                    t_ms=pending.start_t,
                    duration_ms=max(0.0, t_ms - pending.start_t),
                    kind=TraceEventKind.HOTKEY,
                    app=self._current_app,
                    window_title=self._current_window,
                    keys=tuple(chord),
                )
            )
            return
        modifiers = ("shift",) if pending.shift_held else ()
        self._emit_press_key(key, pending.down_t, t_ms, modifiers=modifiers)

    def _flush_pending_keys(self, t_ms: float) -> None:
        for key, presses in sorted(
            self._key_down_at.items(),
            key=lambda item: (min(p.down_t for p in item[1]), item[0]),
        ):
            for pending in presses:
                up_t = max(t_ms, pending.down_t)
                if pending.modifiers:
                    chord = list(pending.modifiers)
                    if pending.shift_held:
                        chord.append("shift")
                    chord.append(key)
                    from mimichost.mining.trace import SessionTraceEvent, TraceEventKind

                    self._session_events.append(
                        SessionTraceEvent(
                            t_ms=pending.start_t,
                            duration_ms=max(0.0, up_t - pending.start_t),
                            kind=TraceEventKind.HOTKEY,
                            app=self._current_app,
                            window_title=self._current_window,
                            keys=tuple(chord),
                        )
                    )
                else:
                    self._emit_press_key(
                        key,
                        pending.down_t,
                        up_t,
                        modifiers=("shift",) if pending.shift_held else (),
                    )
        self._key_down_at.clear()
        for key, downs in sorted(self._modifier_downs.items()):
            for down_t, used in downs:
                if not used:
                    self._emit_press_key(key, down_t, max(t_ms, down_t), modifier_key=True)
        self._modifier_downs.clear()
        for down_t, used in self._shift_downs:
            if not used:
                self._emit_press_key("shift", down_t, max(t_ms, down_t), modifier_key=True)
        self._shift_downs.clear()

    def _capture_session_event(
        self,
        op: str,
        args: dict[str, Any],
        response: dict[str, Any],
        t_ms: float,
    ) -> None:
        from mimichost.mining.trace import (
            SessionTraceEvent,
            TargetIdentity,
            TraceEventKind,
            infer_app_kind,
        )

        if op == "launch":
            exe = str(args.get("executable", ""))
            app = infer_app_kind(executable=exe)
            if app is not None:
                self._current_app = app
            self._session_events.append(
                SessionTraceEvent(
                    t_ms=t_ms,
                    kind=TraceEventKind.APP_LAUNCH,
                    app=self._current_app,
                    executable=exe or None,
                    window_title=self._current_window,
                )
            )
            return

        if op == "focus":
            match = str(args.get("match", ""))
            app = infer_app_kind(process=match, window_title=match)
            if app is not None:
                self._current_app = app
            if match:
                self._current_window = match
            self._session_events.append(
                SessionTraceEvent(
                    t_ms=t_ms,
                    kind=TraceEventKind.APP_SWITCH,
                    app=self._current_app,
                    window_title=self._current_window,
                )
            )
            return

        if op == "active_window":
            win = response.get("window")
            if isinstance(win, dict):
                proc = str(win.get("process", "") or "")
                title = str(win.get("title", "") or "")
                app = infer_app_kind(process=proc, window_title=title)
                changed = bool(title and title != self._current_window) or (
                    app is not None and app is not self._current_app
                )
                if app is not None:
                    self._current_app = app
                if title:
                    self._current_window = title
                if changed:
                    self._session_events.append(
                        SessionTraceEvent(
                            t_ms=t_ms,
                            kind=TraceEventKind.WINDOW_CHANGE,
                            app=self._current_app,
                            executable=proc or None,
                            window_title=self._current_window,
                        )
                    )
            return

        if op == "move":
            raw_x = args.get("x")
            raw_y = args.get("y")
            nx = max(0.0, min(1.0, float(raw_x))) if isinstance(raw_x, (int, float)) else None
            ny = max(0.0, min(1.0, float(raw_y))) if isinstance(raw_y, (int, float)) else None
            self._session_events.append(
                SessionTraceEvent(
                    t_ms=t_ms,
                    kind=TraceEventKind.MOUSE_MOVE,
                    app=self._current_app,
                    window_title=self._current_window,
                    x=nx,
                    y=ny,
                )
            )
            return

        if op == "button":
            btn = str(args.get("button", "left"))
            if btn not in ("left", "right", "middle"):
                btn = "left"
            raw_x = args.get("x")
            raw_y = args.get("y")
            nx = max(0.0, min(1.0, float(raw_x))) if isinstance(raw_x, (int, float)) else None
            ny = max(0.0, min(1.0, float(raw_y))) if isinstance(raw_y, (int, float)) else None
            if bool(args.get("down", False)):
                self._mouse_down_at[btn] = (t_ms, nx, ny)
            else:
                down_t, down_x, down_y = self._mouse_down_at.pop(btn, (t_ms, nx, ny))
                self._session_events.append(
                    SessionTraceEvent(
                        t_ms=down_t,
                        duration_ms=max(0.0, t_ms - down_t),
                        kind=TraceEventKind.CLICK,
                        app=self._current_app,
                        window_title=self._current_window,
                        x=nx if nx is not None else down_x,
                        y=ny if ny is not None else down_y,
                        button=btn,  # type: ignore[arg-type]
                    )
                )
            return

        if op == "wheel":
            delta = int(args.get("delta", 0))
            self._session_events.append(
                SessionTraceEvent(
                    t_ms=t_ms,
                    kind=TraceEventKind.SCROLL,
                    app=self._current_app,
                    window_title=self._current_window,
                    wheel_delta=delta,
                )
            )
            return

        if op == "key":
            self._capture_key_event(args, t_ms)
            return

        if op == "text":
            value = str(args.get("text", ""))
            if value:
                self._session_events.append(
                    SessionTraceEvent(
                        t_ms=t_ms,
                        kind=TraceEventKind.TYPE_TEXT,
                        app=self._current_app,
                        window_title=self._current_window,
                        text=value,
                    )
                )
            return

        if op == "sleep":
            secs = float(args.get("seconds", 0.0) or 0.0)
            self._session_events.append(
                SessionTraceEvent(
                    t_ms=t_ms,
                    duration_ms=max(0.0, secs * 1000.0),
                    kind=TraceEventKind.WAIT,
                    app=self._current_app,
                    window_title=self._current_window,
                )
            )
            return

        if op == "ui_find":
            elements = response.get("elements")
            if isinstance(elements, list):
                for raw_elem in elements:
                    if not isinstance(raw_elem, dict):
                        continue
                    if not raw_elem.get("enabled", True) or raw_elem.get("offscreen", False):
                        continue
                    target = self._target_from_uia(raw_elem)
                    cx = target.bbox[0] if target.bbox is not None else None
                    cy = target.bbox[1] if target.bbox is not None else None
                    self._session_events.append(
                        SessionTraceEvent(
                            t_ms=t_ms,
                            kind=TraceEventKind.TARGET_OBSERVED,
                            app=self._current_app,
                            window_title=self._current_window,
                            x=cx,
                            y=cy,
                            target=target,
                        )
                    )
                    break
            return

        if op == "ui_invoke":
            target = TargetIdentity(
                source="uia",
                name=str(args["name"]) if args.get("name") else None,
                automation_id=str(args["automation_id"]) if args.get("automation_id") else None,
                control_type=str(args["control_type"]) if args.get("control_type") else None,
            )
            self._session_events.append(
                SessionTraceEvent(
                    t_ms=t_ms,
                    kind=TraceEventKind.CLICK,
                    app=self._current_app,
                    window_title=self._current_window,
                    button="left",
                    target=target,
                )
            )
            return

        if op == "ui_set_text":
            target = TargetIdentity(
                source="uia",
                name=str(args["name"]) if args.get("name") else None,
                automation_id=str(args["automation_id"]) if args.get("automation_id") else None,
                control_type=str(args["control_type"]) if args.get("control_type") else None,
            )
            self._session_events.append(
                SessionTraceEvent(
                    t_ms=t_ms,
                    kind=TraceEventKind.TARGET_OBSERVED,
                    app=self._current_app,
                    window_title=self._current_window,
                    target=target,
                )
            )
            value = str(args.get("text", ""))
            if value:
                self._session_events.append(
                    SessionTraceEvent(
                        t_ms=t_ms,
                        kind=TraceEventKind.TYPE_TEXT,
                        app=self._current_app,
                        window_title=self._current_window,
                        text=value,
                        target=target,
                    )
                )

    def _target_from_uia(self, elem: dict[str, Any]) -> Any:
        from mimichost.mining.trace import TargetIdentity

        dw, dh = max(1.0, float(self._desktop[0])), max(1.0, float(self._desktop[1]))
        bbox: tuple[float, float, float, float] | None = None
        if "width" in elem and "height" in elem:
            left = float(elem.get("left", 0.0))
            top = float(elem.get("top", 0.0))
            width = max(1.0, float(elem.get("width", 24.0)))
            height = max(1.0, float(elem.get("height", 24.0)))
            cx = max(0.0, min(1.0, (left + width / 2.0) / dw))
            cy = max(0.0, min(1.0, (top + height / 2.0) / dh))
            wn = max(0.002, min(1.0, width / dw))
            hn = max(0.002, min(1.0, height / dh))
            bbox = (cx, cy, wn, hn)
        name = elem.get("name")
        auto_id = elem.get("automationId") or elem.get("automation_id")
        ctype = elem.get("controlType") or elem.get("control_type")
        return TargetIdentity(
            source="uia",
            name=str(name) if name is not None else None,
            automation_id=str(auto_id) if auto_id else None,
            control_type=str(ctype) if ctype else None,
            label=str(name) if name else None,
            bbox=bbox,
            confidence=1.0,
            matched_text=str(name) if name else "",
        )

    def close(self) -> None:
        if self._record_session:
            self._flush_pending_keys(self._trace_ms())
        if self.session_trace_path is not None:
            from mimichost.mining.trace import save_session_trace

            save_session_trace(self.build_session_trace(), self.session_trace_path)
        self._fh.close()
        self.inner.close()


# --------------------------------------------------------------------------- #
# Windows agent client
# --------------------------------------------------------------------------- #


class AgentBackend(ActuationBackend):
    """Talk to ``MimicHost.Agent`` over loopback TCP."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8787,
        *,
        token: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        super().__init__()
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        # Interactive input is latency-sensitive; disable Nagle so small
        # JSON-lines commands are not coalesced on loopback.
        with contextlib.suppress(OSError):
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._fh = self._sock.makefile("rwb")
        self._next_id = 1
        self._token = token
        info = self.call("hello", version=PROTOCOL_VERSION, token=token)
        self.info = info
        self._capabilities = set(info.get("capabilities", []))

    # -- transport ---------------------------------------------------------
    def call(self, op: str, **args: Any) -> dict[str, Any]:
        req = Request(self._next_id, op, args)
        self._next_id += 1
        self._fh.write(req.encode())
        self._fh.flush()
        line = self._fh.readline()
        if not line:
            raise AgentError("agent closed the connection")
        reply = Reply.decode(line)
        if reply.id != req.id:
            raise AgentError(f"reply id mismatch: expected {req.id}, got {reply.id}")
        try:
            return reply.raise_for_status()
        except AgentError as exc:
            self.stats.errors.append(str(exc))
            raise

    def execute(self, op: str, **args: Any) -> dict[str, Any]:
        self.stats.commands += 1
        return self.call(op, **args)

    def close(self) -> None:
        try:
            self._fh.close()
        finally:
            self._sock.close()


# --------------------------------------------------------------------------- #
# Replay
# --------------------------------------------------------------------------- #

#: The typing model emits control characters directly; the agent speaks
#: logical key names.  Normalise at the protocol boundary so the kinematics
#: layer stays independent of any particular platform.
_KEY_ALIASES: dict[str, str] = {
    " ": "space",
    "\n": "enter",
    "\r": "enter",
    "\t": "tab",
    "\b": "backspace",
}


_MAX_SLEEP_CHUNK_S = 0.5


def _normalise_key(name: str) -> str:
    return _KEY_ALIASES.get(name, name)


def _pop_last(stack: list[str], item: str) -> None:
    for idx in range(len(stack) - 1, -1, -1):
        if stack[idx] == item:
            stack.pop(idx)
            return


def _release_held(
    backend: ActuationBackend,
    *,
    held_keys: list[str],
    held_buttons: list[str],
) -> None:
    for btn in reversed(held_buttons):
        try:
            backend.button(btn, False)
        except Exception as exc:
            backend.stats.errors.append(
                f"cleanup failed to release button {btn!r}: {type(exc).__name__}: {exc}"
            )
    for key in reversed(held_keys):
        try:
            backend.key(key, False)
        except Exception as exc:
            backend.stats.errors.append(
                f"cleanup failed to release key {key!r}: {type(exc).__name__}: {exc}"
            )
    held_buttons.clear()
    held_keys.clear()


def replay_plan(
    plan: RunPlan,
    backend: ActuationBackend,
    *,
    persona: Persona | None = None,
    speed: float = 1.0,
    policy: SafetyPolicy | None = None,
    verify_windows: bool = False,
    state_verifier: ScreenStateVerifierLike | None = None,
    verify_screen_transitions: bool = False,
    abort_on_state_error: bool = True,
    before_event: Callable[[InputEvent, int], None] | None = None,
    on_event: Callable[[InputEvent, int], None] | None = None,
) -> BackendStats:
    """Replay a plan through ``backend`` at ``speed`` x real time.

    ``speed <= 0`` replays as fast as possible (useful with the dry-run
    backend).  When ``verify_windows`` is true, ``APP_LAUNCH`` and
    ``APP_SWITCH`` events verify that the target window appeared or gained
    focus before continuing.  When ``verify_screen_transitions`` is true and
    ``state_verifier`` is provided, screen state transitions (unexpected
    dialogs, error banners, loading spinners) are checked at workflow step
    boundaries (``APP_LAUNCH``, ``APP_SWITCH``, ``MARK``) before continuing.
    Failures are recorded in ``backend.stats.errors`` and, with the default
    ``abort_on_state_error=True``, raise :class:`ScreenStateTransitionError`
    so the next workflow step is never dispatched.  ``before_event`` runs just
    before each event is dispatched (useful for pinning
    :meth:`RecordingBackend.set_trace_time` and recording replay target
    metadata), while ``on_event`` runs after dispatch.  Returns the backend's
    counters.
    """
    if policy is not None:
        policy.validate_plan(plan)
    if speed < 0:
        raise ValueError("speed must be >= 0")

    started = time.monotonic()
    app_execs = _app_executables(persona)
    held_keys: list[str] = []
    held_buttons: list[str] = []
    completed = False

    try:
        for index, ev in enumerate(plan.inputs):
            if policy is not None:
                policy.check_aborted()
            if speed > 0:
                target = started + (ev.t_ms / 1000.0) / speed
                remaining = target - time.monotonic()
                while remaining > 0:
                    if policy is not None and policy.kill_switch is not None:
                        time.sleep(min(remaining, _MAX_SLEEP_CHUNK_S))
                        policy.check_aborted()
                    else:
                        time.sleep(remaining)
                    remaining = target - time.monotonic()
            if before_event is not None:
                before_event(ev, index)
            try:
                _dispatch(
                    backend,
                    ev,
                    app_execs,
                    policy,
                    verify_windows=verify_windows,
                    state_verifier=state_verifier if verify_screen_transitions else None,
                    abort_on_state_error=abort_on_state_error,
                    held_keys=held_keys,
                    held_buttons=held_buttons,
                )
            except PermissionError as exc:
                backend.stats.errors.append(str(exc))
            finally:
                if on_event is not None:
                    on_event(ev, index)
        completed = True
    finally:
        if not completed:
            _release_held(backend, held_keys=held_keys, held_buttons=held_buttons)

    backend.stats.wall_seconds = time.monotonic() - started
    return backend.stats


def _app_executables(persona: Persona | None) -> dict[str, str]:
    if persona is None:
        return {}
    return {
        app.kind.value: app.executable
        for app in persona.apps
    }


def _safe_capture_frame(
    backend: ActuationBackend,
    state_verifier: ScreenStateVerifierLike,
) -> Any:
    try:
        return state_verifier.capture_frame(backend)
    except Exception as exc:
        backend.stats.errors.append(
            f"pre-action screenshot failed: {type(exc).__name__}: {exc}"
        )
        return None


def _check_transition(
    backend: ActuationBackend,
    ev: InputEvent,
    state_verifier: ScreenStateVerifierLike,
    before_frame: Any,
    *,
    abort_on_state_error: bool,
) -> None:
    try:
        result = state_verifier.verify_transition(backend, before_frame=before_frame)
    except Exception as exc:
        ok = False
        status = "perception_error"
        message = f"{type(exc).__name__}: {exc}"
    else:
        ok = bool(getattr(result, "ok", False))
        status = getattr(result, "status", "unknown")
        message = getattr(result, "message", "")
    if ok:
        return
    error = (
        f"screen state verification failed after {ev.kind.value}: {status}"
        + (f" ({message})" if message else "")
    )
    backend.stats.errors.append(error)
    if abort_on_state_error:
        raise ScreenStateTransitionError(error)


def _dispatch(
    backend: ActuationBackend,
    ev: InputEvent,
    app_execs: dict[str, str],
    policy: SafetyPolicy | None,
    *,
    verify_windows: bool = False,
    state_verifier: ScreenStateVerifierLike | None = None,
    abort_on_state_error: bool = True,
    held_keys: list[str] | None = None,
    held_buttons: list[str] | None = None,
) -> None:
    if ev.kind is InputKind.MOUSE_MOVE:
        if ev.x is not None and ev.y is not None:
            backend.move(ev.x, ev.y)
    elif ev.kind in (InputKind.MOUSE_DOWN, InputKind.MOUSE_UP):
        btn = ev.button or "left"
        is_down = ev.kind is InputKind.MOUSE_DOWN
        backend.button(btn, is_down, ev.x, ev.y)
        if held_buttons is not None:
            if is_down:
                held_buttons.append(btn)
            else:
                _pop_last(held_buttons, btn)
    elif ev.kind is InputKind.WHEEL:
        backend.wheel(ev.wheel_delta or 0)
    elif ev.kind in (InputKind.KEY_DOWN, InputKind.KEY_UP):
        key = _normalise_key(ev.key or "")
        is_down = ev.kind is InputKind.KEY_DOWN
        backend.key(key, is_down)
        if held_keys is not None:
            if is_down:
                held_keys.append(key)
            else:
                _pop_last(held_keys, key)
    elif ev.kind is InputKind.APP_LAUNCH:
        app_name = ev.app or ""
        exe = app_execs.get(app_name)
        if not exe:
            backend.stats.errors.append(
                f"app_launch skipped: no executable mapped for app {app_name!r}"
            )
            return
        if policy is not None:
            policy.check_launch(exe)
        before_frame = (
            _safe_capture_frame(backend, state_verifier)
            if state_verifier is not None
            else None
        )
        backend.launch(exe)
        if verify_windows:
            match = exe.replace("/", "\\").rsplit("\\", 1)[-1]
            if backend.wait_for_window(match, timeout_s=5.0) is None:
                backend.stats.errors.append(
                    f"app_launch verification failed: window for {match!r} did not appear"
                )
        if state_verifier is not None:
            _check_transition(
                backend,
                ev,
                state_verifier,
                before_frame,
                abort_on_state_error=abort_on_state_error,
            )
    elif ev.kind is InputKind.APP_SWITCH:
        app_name = ev.app or ""
        exe = app_execs.get(app_name)
        if not exe:
            backend.stats.errors.append(
                f"app_switch skipped: no executable mapped for app {app_name!r}"
            )
            return
        match = exe.replace("/", "\\").rsplit("\\", 1)[-1]
        before_frame = (
            _safe_capture_frame(backend, state_verifier)
            if state_verifier is not None
            else None
        )
        backend.focus(match)
        if verify_windows and not backend.verify_focus(match, retries=2):
            backend.stats.errors.append(
                f"app_switch verification failed: {match!r} did not gain focus"
            )
        if state_verifier is not None:
            _check_transition(
                backend,
                ev,
                state_verifier,
                before_frame,
                abort_on_state_error=abort_on_state_error,
            )
    elif ev.kind is InputKind.MARK and state_verifier is not None:
        # MARK has no action of its own; capture a fresh pre-check frame so
        # TransitionExpectation(require_change=True) cannot silently pass.
        before_frame = _safe_capture_frame(backend, state_verifier)
        _check_transition(
            backend,
            ev,
            state_verifier,
            before_frame,
            abort_on_state_error=abort_on_state_error,
        )
