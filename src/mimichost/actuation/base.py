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
import socket
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from mimichost.actuation.protocol import PROTOCOL_VERSION, AgentError, Reply, Request
from mimichost.models import InputEvent, InputKind, Persona, RunPlan

__all__ = [
    "ActuationBackend",
    "AgentBackend",
    "BackendStats",
    "DryRunBackend",
    "RecordingBackend",
    "SafetyPolicy",
    "ScreenStateTransitionError",
    "replay_plan",
]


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
        name = executable.replace("/", "\\").rsplit("\\", 1)[-1].lower()
        allowed = {
            entry.replace("/", "\\").rsplit("\\", 1)[-1].lower()
            for entry in self.allowed_executables
        }
        if name not in allowed:
            raise PermissionError(f"{name!r} is not in the allow-list: {sorted(self.allowed_executables)}")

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

    def move(self, x: float, y: float) -> dict[str, Any]:
        self.stats.moves += 1
        return self.execute("move", x=x, y=y)

    def button(self, button: str, down: bool, x: float | None = None, y: float | None = None) -> dict[str, Any]:
        self.stats.clicks += 1
        args: dict[str, Any] = {"button": button, "down": down}
        if x is not None and y is not None:
            args["x"] = x
            args["y"] = y
        return self.execute("button", **args)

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
        return self.execute("ui_find", **args)

    def ui_invoke(
        self,
        *,
        name: str | None = None,
        automation_id: str | None = None,
        control_type: str | None = None,
        hwnd: int | None = None,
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
        return self.execute("ui_invoke", **args)

    def ui_set_text(
        self,
        text: str,
        *,
        name: str | None = None,
        automation_id: str | None = None,
        control_type: str | None = None,
        hwnd: int | None = None,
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


class RecordingBackend(ActuationBackend):
    """Transparent wrapper that appends every command to a JSONL file."""

    def __init__(self, inner: ActuationBackend, path: str | Path) -> None:
        super().__init__()
        self.inner = inner
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def execute(self, op: str, **args: Any) -> dict[str, Any]:
        self._fh.write(json.dumps({"op": op, **args}, default=str) + "\n")
        self._fh.flush()
        self.stats.commands += 1
        before_errors = len(self.inner.stats.errors)
        try:
            return self.inner.execute(op, **args)
        finally:
            if len(self.inner.stats.errors) > before_errors:
                self.stats.errors.extend(self.inner.stats.errors[before_errors:])

    @property
    def info(self) -> dict[str, Any] | None:
        inner_info = getattr(self.inner, "info", None)
        return inner_info if isinstance(inner_info, dict) else None

    def close(self) -> None:
        try:
            self._fh.close()
        finally:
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
        try:
            info = self.call("hello", version=PROTOCOL_VERSION, token=token)
        except Exception:
            self.close()
            raise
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
    so the next workflow step is never dispatched.  Returns the backend's
    counters.
    """
    if policy is not None:
        policy.validate_plan(plan)
    if speed < 0:
        raise ValueError("speed must be >= 0")

    started = time.monotonic()
    app_execs = _app_executables(persona)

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
        try:
            _dispatch(
                backend,
                ev,
                app_execs,
                policy,
                verify_windows=verify_windows,
                state_verifier=state_verifier if verify_screen_transitions else None,
                abort_on_state_error=abort_on_state_error,
            )
        except PermissionError as exc:
            backend.stats.errors.append(str(exc))
        finally:
            if on_event is not None:
                on_event(ev, index)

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
) -> None:
    if ev.kind is InputKind.MOUSE_MOVE:
        if ev.x is not None and ev.y is not None:
            backend.move(ev.x, ev.y)
    elif ev.kind in (InputKind.MOUSE_DOWN, InputKind.MOUSE_UP):
        backend.button(
            ev.button or "left",
            ev.kind is InputKind.MOUSE_DOWN,
            ev.x,
            ev.y,
        )
    elif ev.kind is InputKind.WHEEL:
        backend.wheel(ev.wheel_delta or 0)
    elif ev.kind in (InputKind.KEY_DOWN, InputKind.KEY_UP):
        backend.key(_normalise_key(ev.key or ""), ev.kind is InputKind.KEY_DOWN)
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
