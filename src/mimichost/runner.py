"""Single-pass simulation: persona -> policy -> DAG -> kinematics -> timeline.

The runner is the only place where the subsystems meet.  It walks the day in
real time, so the duration of an activity is whatever the motor models
actually produce — there is no separate "estimated duration" to drift out of
sync.  Fatigue is re-read from the circadian engine at every decision point
and fed into the kinematics layer, which is what couples cognition to
keystrokes.

Time model
----------
There is exactly one clock: ``_elapsed_ms``, milliseconds since the session
started.  Wall-clock time is derived from ``_origin + elapsed``, so the two
can never disagree.  Every motor model emits absolute run-relative
timestamps, which are folded in with ``max()``.
"""

from __future__ import annotations

import random
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

from mimichost.kinematics import KeyboardModel, MouseEvent, PointerModel
from mimichost.kinematics.pointer import Desktop
from mimichost.models import (
    ActionKind,
    ActionSpec,
    AppKind,
    InputEvent,
    InputKind,
    Persona,
    RunPlan,
    Seeded,
    TimelineEvent,
    WorkflowTemplate,
)
from mimichost.persona.circadian import CircadianEngine, DayWindow
from mimichost.persona.profile import PersonaProfile, load_profile
from mimichost.planner.catalog import UI_MAP, Region
from mimichost.planner.content import ContentProvider
from mimichost.planner.dag import DagWalker
from mimichost.planner.mdp import PolicyState, SessionScheduler

__all__ = ["SimulationConfig", "SimulationRunner"]


@dataclass
class SimulationConfig:
    desktop: tuple[int, int] = (1920, 1080)
    #: Hard stops so a misconfigured run cannot produce an endless timeline.
    max_workflows: int = 400
    max_events: int = 400_000
    max_session_seconds: float = 10 * 3600.0
    include_distractions: bool = True
    min_reading_seconds: float = 2.0


@dataclass
class _Cursor:
    x: float = 960.0
    y: float = 540.0


class SimulationRunner:
    """Produce a :class:`RunPlan` for one persona and one session."""

    def __init__(
        self,
        persona: Persona | PersonaProfile | str | Path,
        *,
        seed: int | None = None,
        config: SimulationConfig | None = None,
        templates: Sequence[WorkflowTemplate] | None = None,
        ui_map: Mapping[AppKind, Mapping[str, Region]] | None = None,
    ) -> None:
        self.profile: PersonaProfile | None = None
        if isinstance(persona, PersonaProfile):
            self.profile = persona
            resolved_persona = persona.to_persona()
        elif isinstance(persona, (str, Path)):
            loaded = load_profile(persona)
            self.profile = loaded
            resolved_persona = loaded.to_persona()
        else:
            resolved_persona = persona
        self.persona = resolved_persona
        self.seed = seed if seed is not None else self.persona.seed
        self.config = config or SimulationConfig()
        self.seeded = Seeded(self.seed)
        self.circadian = CircadianEngine(self.persona)
        self._ui_map: Mapping[AppKind, Mapping[str, Region]] = ui_map if ui_map is not None else UI_MAP
        self.scheduler = SessionScheduler(
            self.persona,
            self.seeded.stream("policy"),
            self.circadian,
            templates=templates,
        )
        self.keyboard = KeyboardModel(self.persona, self.seeded.stream("typing"))
        self.pointer = PointerModel(
            self.persona,
            self.seeded.stream("pointer"),
            desktop=Desktop(*self.config.desktop),
        )
        self._content_rng = self.seeded.stream("content")
        self.content = ContentProvider(self.persona, random.Random(self._content_rng.random()))

        self._elapsed_ms = 0.0
        self._origin = datetime.combine(date.today(), time(9, 0))
        self._cursor = _Cursor(self.config.desktop[0] * 0.5, self.config.desktop[1] * 0.55)
        self._current_app: AppKind | None = None
        self._open_apps: set[AppKind] = set()
        self._inputs: list[InputEvent] = []
        self._events: list[TimelineEvent] = []
        self._workflows_done: list[str] = []
        self._state = PolicyState(now=self._origin)
        self._next_distraction: datetime | None = None
        self._deadline: datetime | None = None

    @classmethod
    def from_profile(
        cls,
        profile: PersonaProfile | str | Path,
        *,
        seed: int | None = None,
        config: SimulationConfig | None = None,
    ) -> SimulationRunner:
        """Construct a runner directly from a calibrated :class:`PersonaProfile` or path."""
        return cls(profile, seed=seed, config=config)

    # ------------------------------------------------------------------ #
    # clock
    # ------------------------------------------------------------------ #
    @property
    def now(self) -> datetime:
        return self._origin + timedelta(milliseconds=self._elapsed_ms)

    @property
    def t_ms(self) -> float:
        return self._elapsed_ms

    # ------------------------------------------------------------------ #
    # public entry points
    # ------------------------------------------------------------------ #
    def run(
        self,
        *,
        day: date | None = None,
        start: datetime | None = None,
        duration_s: float | None = None,
    ) -> RunPlan:
        """Simulate until the working day ends, the deadline passes or caps hit."""
        tz = start.tzinfo if start is not None else None
        start_naive = start.replace(tzinfo=None) if start is not None and tz is not None else start
        day = day or (start_naive.date() if start_naive is not None else date.today())
        window = self.scheduler.window_for(day)
        if window is None:
            return self._empty_plan(day, start)

        self._elapsed_ms = 0.0
        self._cursor = _Cursor(self.config.desktop[0] * 0.5, self.config.desktop[1] * 0.55)
        self._current_app = None
        self._open_apps.clear()
        self._inputs.clear()
        self._events.clear()
        self._workflows_done.clear()
        self._next_distraction = None
        self._origin = max(start_naive or window.start, window.start)
        end_limit = min(window.end, self._origin + timedelta(seconds=self.config.max_session_seconds))
        if duration_s is not None:
            end_limit = min(end_limit, self._origin + timedelta(seconds=duration_s))
        self._deadline = end_limit
        self._state = PolicyState(now=self.now)
        self._note("session_start", f"Session begins for {self.persona.display_name}",
                   role=self.persona.role.value)

        guard = 0
        while self.now < end_limit and guard < self.config.max_workflows:
            guard += 1
            if len(self._inputs) >= self.config.max_events:
                self._note("fatigue_note", "event cap reached")
                break
            if window.in_lunch(self.now):
                self._take_lunch(window)
                continue
            if self._distraction_due():
                self._run_distraction(end_limit)
                continue
            self._run_workflow(end_limit)
            if self.now < end_limit:
                self._idle()

        self._note("session_end", "Session ends", workflows=len(self._workflows_done))
        started_at = self._origin.replace(tzinfo=tz) if tz is not None else self._origin
        finished_at = self.now.replace(tzinfo=tz) if tz is not None else self.now
        return RunPlan(
            run_id=f"run-{uuid.uuid4().hex[:12]}",
            persona_id=self.persona.persona_id,
            started_at=started_at,
            finished_at=finished_at,
            inputs=tuple(self._inputs),
            events=tuple(self._events),
            workflow_ids=tuple(self._workflows_done),
            seed=self.seed,
        )

    def run_hours(self, hours: float, *, start: datetime | None = None) -> RunPlan:
        return self.run(start=start, duration_s=hours * 3600.0)

    # ------------------------------------------------------------------ #
    # session phases
    # ------------------------------------------------------------------ #
    def _run_workflow(self, end_limit: datetime) -> None:
        template = self.scheduler.pick_workflow(self._state)
        self._workflows_done.append(template.template_id)
        self._state.workflow_counts[template.template_id] = (
            self._state.workflow_counts.get(template.template_id, 0) + 1
        )
        self._note("task_start", template.name, template=template.template_id)

        walker = DagWalker(template, self.seeded.stream(f"dag:{template.template_id}"))
        for node in walker:
            if self.now >= end_limit:
                break
            if node.app is not None and node.app is not self._current_app:
                self._focus_or_launch(node.app)
            for action in node.actions:
                if self.now >= end_limit or len(self._inputs) >= self.config.max_events:
                    break
                self._execute(action)
            if self._distraction_due():
                self._run_distraction(end_limit)
        self._note("task_end", template.name, template=template.template_id,
                   expected_s=round(walker.stats.expected_seconds, 1))

    def _run_distraction(self, end_limit: datetime | None = None) -> None:
        limit = end_limit if end_limit is not None else self._deadline
        template = self.scheduler.distraction_template()
        self._note("distraction", template.name, template=template.template_id)
        for node in DagWalker(template, self.seeded.stream("distraction")):
            if (limit is not None and self.now >= limit) or len(self._inputs) >= self.config.max_events:
                break
            if node.app is not None and node.app is not self._current_app:
                self._focus_or_launch(node.app)
            for action in node.actions:
                if (limit is not None and self.now >= limit) or len(self._inputs) >= self.config.max_events:
                    break
                self._execute(action)
        self._next_distraction = None

    def _take_lunch(self, window: DayWindow) -> None:
        self._note("lunch", "Lunch break")
        if window.lunch_end > self.now:
            self._advance((window.lunch_end - self.now).total_seconds())
        self._current_app = None

    def _idle(self) -> None:
        gap = self.scheduler.idle_gap_seconds(self.now)
        if self._deadline is not None:
            remaining = (self._deadline - self.now).total_seconds()
            gap = min(gap, max(0.0, remaining))
        if gap <= 0:
            return
        self._note("idle_break", f"Idle {gap:.0f}s", seconds=round(gap, 1))
        self._advance(gap)

    # ------------------------------------------------------------------ #
    # attention
    # ------------------------------------------------------------------ #
    def _distraction_due(self) -> bool:
        if not self.config.include_distractions:
            return False
        if self._deadline is None:
            return False
        if self._next_distraction is None:
            self._next_distraction = self.scheduler.next_distraction_at(self.now, self._fatigue())
            return False
        if self.now < self._next_distraction:
            return False
        if self.now >= self._deadline:
            return False
        if self.scheduler.distraction_fires(self.now, self._deadline):
            return True
        self._next_distraction = self.scheduler.next_distraction_at(self.now, self._fatigue())
        return False

    # ------------------------------------------------------------------ #
    # action execution
    # ------------------------------------------------------------------ #
    def _execute(self, action: ActionSpec) -> None:
        kind = action.kind
        if kind is ActionKind.LAUNCH_APP:
            self._launch(self._app_from(action))
        elif kind is ActionKind.FOCUS_WINDOW:
            self._focus(self._app_from(action))
        elif kind is ActionKind.MOVE_POINTER:
            self._move(action)
        elif kind in (ActionKind.CLICK, ActionKind.DOUBLE_CLICK):
            self._click(action, double=kind is ActionKind.DOUBLE_CLICK)
        elif kind is ActionKind.TYPE_TEXT:
            self._type(str(action.params.get("text", "")))
        elif kind is ActionKind.PRESS_KEY:
            self._press(str(action.params.get("key", "enter")))
        elif kind is ActionKind.HOTKEY:
            self._hotkey([str(k) for k in action.params.get("keys", [])])
        elif kind is ActionKind.SCROLL:
            self._scroll(int(action.params.get("notches", -3)))
        elif kind is ActionKind.READ:
            self._read(action)
        elif kind is ActionKind.WAIT:
            self._advance(float(action.params.get("seconds", 1.0)))

    def _app_from(self, action: ActionSpec) -> AppKind:
        try:
            return AppKind(str(action.params.get("app", "browser")))
        except ValueError:
            return AppKind.BROWSER

    def _region(self, name: str | None, app: AppKind | None) -> Region:
        app = app or self._current_app or AppKind.BROWSER
        mapping = self._ui_map.get(app) or UI_MAP.get(app) or UI_MAP[AppKind.BROWSER]
        if name and name in mapping:
            return mapping[name]
        return mapping.get("page_body") or next(iter(mapping.values()))

    def _launch(self, app: AppKind) -> None:
        # Applications stay open.  Re-opening an already-running app is a
        # window switch, not a new process — which is exactly what keeps the
        # Sysmon EventID 1 count at human levels.
        if app in self._open_apps:
            self._focus(app)
            return
        profile = self.persona.app_for(app)
        self._note("app_launch", f"launch {app.value}", app=app.value)
        self._emit_input(InputKind.APP_LAUNCH, app=app.value)
        latency = 1.8
        if profile is not None:
            latency = self._content_rng.uniform(*profile.launch_latency)
        self._current_app = app
        self._open_apps.add(app)
        self._advance(latency)

    def _focus(self, app: AppKind) -> None:
        if app is self._current_app:
            return
        self._note("app_focus", f"switch to {app.value}", app=app.value)
        self._emit_input(InputKind.APP_SWITCH, app=app.value)
        self._current_app = app
        self._advance(self._content_rng.uniform(0.28, 1.15))

    def _focus_or_launch(self, app: AppKind) -> None:
        if app is self._current_app:
            return
        # Reuse an already-open window instead of relaunching.
        if app in self._open_apps:
            self._focus(app)
        else:
            self._launch(app)

    def _target_label(self, action: ActionSpec) -> str | None:
        """Human-readable target label carried on pointer events for trace capture."""
        explicit = action.params.get("target_label")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        name = action.params.get("region")
        region = self._region(str(name) if name else None, self._current_app)
        if region.label:
            return region.label
        return str(name) if name else None

    def _move(self, action: ActionSpec) -> MouseEvent:
        name = action.params.get("region")
        region = self._region(str(name) if name else None, self._current_app)
        target = region.point(self._content_rng, self.config.desktop)
        result = self.pointer.move_to(
            (self._cursor.x, self._cursor.y),
            target,
            start_ms=self._elapsed_ms,
            target_width_px=region.width_px(self.config.desktop),
            fatigue=self._fatigue(),
        )
        self._add_mouse(result.events, label=self._target_label(action))
        self._cursor.x, self._cursor.y = result.events[-1].x, result.events[-1].y
        self._elapsed_ms = max(self._elapsed_ms, result.events[-1].t_ms)
        return result.events[-1]

    def _click(self, action: ActionSpec, *, double: bool = False) -> None:
        last = self._move(action)
        clicks = self.pointer.click(
            (last.x, last.y), t_ms=self._elapsed_ms + self._content_rng.uniform(90, 210), double=double
        )
        self._add_mouse(clicks, label=self._target_label(action))
        self._elapsed_ms = max(self._elapsed_ms, clicks[-1].t_ms)
        self._sync_state()

    def _type(self, template: str) -> None:
        text = self.content.render(template)
        if not text:
            return
        result = self.keyboard.type_text(text, start_ms=self._elapsed_ms)
        for ev in result.events:
            kind = InputKind.KEY_DOWN if ev.is_down else InputKind.KEY_UP
            self._emit_input(kind, t_ms=ev.t_ms, key=ev.key)
        if result.events:
            self._elapsed_ms = max(self._elapsed_ms, result.events[-1].t_ms + 20.0)
        for typo in result.typos:
            self._note("typo", f"{typo.intended!r} -> {typo.actual!r}",
                       detected=typo.detected, corrected=typo.corrected)
        if result.n_corrections:
            self._note("correction", f"{result.n_corrections} correction(s)")
        self._sync_state()

    def _press(self, key: str) -> None:
        hold = self._content_rng.uniform(62.0, 104.0)
        self._emit_input(InputKind.KEY_DOWN, key=key)
        self._emit_input(InputKind.KEY_UP, t_ms=self._elapsed_ms + hold, key=key)
        self._elapsed_ms += hold + self._content_rng.uniform(40.0, 110.0)
        self._sync_state()

    def _hotkey(self, keys: list[str]) -> None:
        if not keys:
            return
        events = self.keyboard.press_hotkey(keys, self._elapsed_ms)
        for ev in events:
            kind = InputKind.KEY_DOWN if ev.is_down else InputKind.KEY_UP
            self._emit_input(kind, t_ms=ev.t_ms, key=ev.key)
        self._elapsed_ms = max(self._elapsed_ms, events[-1].t_ms + 60.0)
        self._sync_state()

    def _scroll(self, notches: int) -> None:
        events = self.pointer.scroll(
            (self._cursor.x, self._cursor.y),
            t_ms=self._elapsed_ms + self._content_rng.uniform(120, 380),
            notches=notches,
        )
        self._add_mouse(events)
        if events:
            self._elapsed_ms = max(self._elapsed_ms, events[-1].t_ms + 80.0)
        self._sync_state()

    def _read(self, action: ActionSpec) -> None:
        tokens = float(action.params.get("tokens", 200))
        profile = self.persona.app_for(self._current_app or AppKind.BROWSER)
        wpm = profile.reading_wpm if profile else 230.0
        wpm *= 1.0 - 0.30 * self._fatigue()
        seconds = max(self.config.min_reading_seconds, tokens / wpm * 60.0)
        seconds *= self._content_rng.uniform(0.78, 1.34)
        self._note("reading", f"read ~{int(tokens)} tokens", seconds=round(seconds, 1),
                   fatigue=round(self._fatigue(), 2))
        self._advance(seconds)

    # ------------------------------------------------------------------ #
    # plumbing
    # ------------------------------------------------------------------ #
    def _emit_input(
        self,
        kind: InputKind,
        *,
        t_ms: float | None = None,
        x: float | None = None,
        y: float | None = None,
        key: str | None = None,
        text: str | None = None,
        button: str | None = None,
        wheel: int | None = None,
        app: str | None = None,
        label: str | None = None,
    ) -> None:
        w, h = self.config.desktop
        self._inputs.append(
            InputEvent(
                t_ms=max(0.0, self._elapsed_ms if t_ms is None else t_ms),
                kind=kind,
                x=None if x is None else x / w,
                y=None if y is None else y / h,
                key=key,
                text=text,
                button=button,  # type: ignore[arg-type]
                wheel_delta=wheel,
                app=app,
                label=label,
            )
        )

    def _add_mouse(self, events: list[MouseEvent], *, label: str | None = None) -> None:
        for e in events:
            if e.kind == "move":
                kind = InputKind.MOUSE_MOVE
            elif e.kind == "wheel":
                kind = InputKind.WHEEL
            elif e.kind == "down":
                kind = InputKind.MOUSE_DOWN
            else:
                kind = InputKind.MOUSE_UP
            self._emit_input(kind, t_ms=e.t_ms, x=e.x, y=e.y, button=e.button,
                             wheel=e.wheel if e.wheel else None, label=label)

    def _note(self, kind: str, detail: str = "", **payload: object) -> None:
        self._events.append(
            TimelineEvent(t_ms=self._elapsed_ms, kind=kind, detail=detail, payload=dict(payload))  # type: ignore[arg-type]
        )

    def _advance(self, seconds: float) -> None:
        self._elapsed_ms += max(0.0, seconds) * 1000.0
        self._sync_state()

    def _sync_state(self) -> None:
        self._state.now = self.now
        self._state.fatigue = self._fatigue()
        self._state.last_app = self._current_app.value if self._current_app else None

    def _fatigue(self) -> float:
        return self.circadian.fatigue_at(self.now)

    def _empty_plan(self, day: date, start: datetime | None) -> RunPlan:
        at = start or datetime.combine(day, time(9, 0))
        return RunPlan(
            run_id=f"run-{uuid.uuid4().hex[:12]}",
            persona_id=self.persona.persona_id,
            started_at=at,
            finished_at=at,
            inputs=(),
            events=(),
            workflow_ids=(),
            seed=self.seed,
        )
