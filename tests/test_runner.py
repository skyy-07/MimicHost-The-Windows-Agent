"""End-to-end simulation: determinism, clock sanity and plan invariants."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from mimichost.models import InputKind
from mimichost.persona.generator import PersonaFactory
from mimichost.runner import SimulationConfig, SimulationRunner

WEDNESDAY = date(2026, 3, 4)


@pytest.fixture(scope="module")
def persona():
    return PersonaFactory(seed=33).create(persona_id="P-RUN", display_name="Run Test")


@pytest.fixture(scope="module")
def plan(persona):
    return SimulationRunner(persona, seed=4242).run(day=WEDNESDAY, duration_s=3600)


class TestInvariants:
    def test_plan_has_events(self, plan) -> None:
        assert len(plan.inputs) > 100
        assert len(plan.events) > 5

    def test_timestamps_are_monotonic(self, plan) -> None:
        times = [e.t_ms for e in plan.inputs]
        assert times == sorted(times)

    def test_timestamps_are_non_negative(self, plan) -> None:
        assert plan.inputs[0].t_ms >= 0
        assert all(e.t_ms >= 0 for e in plan.events)

    def test_coordinates_are_normalised(self, plan) -> None:
        for ev in plan.inputs:
            if ev.x is not None:
                assert 0.0 <= ev.x <= 1.0
            if ev.y is not None:
                assert 0.0 <= ev.y <= 1.0

    def test_duration_matches_request(self, plan) -> None:
        assert plan.duration_s == pytest.approx(3600, abs=240)

    def test_clock_is_consistent(self, plan) -> None:
        span = (plan.finished_at - plan.started_at).total_seconds()
        assert span == pytest.approx(plan.duration_s, abs=1e-6)
        assert plan.finished_at > plan.started_at

    def test_key_events_are_paired(self, plan) -> None:
        downs = sum(1 for e in plan.inputs if e.kind is InputKind.KEY_DOWN)
        ups = sum(1 for e in plan.inputs if e.kind is InputKind.KEY_UP)
        assert downs == ups

    def test_mouse_buttons_are_paired(self, plan) -> None:
        downs = sum(1 for e in plan.inputs if e.kind is InputKind.MOUSE_DOWN)
        ups = sum(1 for e in plan.inputs if e.kind is InputKind.MOUSE_UP)
        assert downs == ups

    def test_session_markers_present(self, plan) -> None:
        kinds = {e.kind for e in plan.events}
        assert "session_start" in kinds
        assert "session_end" in kinds

    def test_workflows_recorded(self, plan) -> None:
        assert plan.workflow_ids
        assert len(plan.workflow_ids) == sum(
            1 for e in plan.events if e.kind == "task_start"
        )


class TestDeterminism:
    def test_same_seed_same_timeline(self, persona) -> None:
        a = SimulationRunner(persona, seed=99).run(day=WEDNESDAY, duration_s=1800)
        b = SimulationRunner(persona, seed=99).run(day=WEDNESDAY, duration_s=1800)
        assert [e.model_dump() for e in a.inputs[:300]] == [e.model_dump() for e in b.inputs[:300]]

    def test_different_seed_differs(self, persona) -> None:
        a = SimulationRunner(persona, seed=1).run(day=WEDNESDAY, duration_s=1800)
        b = SimulationRunner(persona, seed=2).run(day=WEDNESDAY, duration_s=1800)
        assert [e.t_ms for e in a.inputs[:50]] != [e.t_ms for e in b.inputs[:50]]


class TestConfiguration:
    def test_no_distractions(self, persona) -> None:
        cfg = SimulationConfig(include_distractions=False)
        plan = SimulationRunner(persona, seed=5, config=cfg).run(day=WEDNESDAY, duration_s=3600)
        assert not any(e.kind == "distraction" for e in plan.events)

    def test_event_cap_is_respected(self, persona) -> None:
        cfg = SimulationConfig(max_events=500)
        plan = SimulationRunner(persona, seed=5, config=cfg).run(day=WEDNESDAY, duration_s=7200)
        assert len(plan.inputs) <= 3000

    def test_weekend_produces_empty_plan(self, persona) -> None:
        plan = SimulationRunner(persona, seed=5).run(day=date(2026, 3, 7))
        assert len(plan.inputs) == 0

    def test_start_offset_is_respected(self, persona) -> None:
        start = datetime(2026, 3, 4, 14, 0)
        plan = SimulationRunner(persona, seed=5).run(day=WEDNESDAY, start=start, duration_s=600)
        assert plan.started_at >= start

    def test_distraction_respects_limits_and_switches_app(self, persona) -> None:
        from datetime import timedelta

        from mimichost.models import ActionKind, ActionSpec, AppKind, TaskNode, WorkflowTemplate

        template = WorkflowTemplate(
            template_id="test_distraction",
            name="Test distraction",
            entry_nodes=("n1",),
            nodes=(
                TaskNode(
                    node_id="n1",
                    label="Wait step",
                    actions=(
                        ActionSpec(kind=ActionKind.WAIT, label="wait", params={"seconds": 5.0}),
                        ActionSpec(kind=ActionKind.WAIT, label="wait2", params={"seconds": 5.0}),
                    ),
                    expected_seconds=10.0,
                    app=AppKind.CHAT,
                ),
            ),
        )

        # App switching occurs when node.app differs from _current_app.
        runner = SimulationRunner(persona, seed=7)
        runner._current_app = AppKind.BROWSER
        runner.scheduler.distraction_template = lambda: template  # type: ignore[method-assign]
        runner._run_distraction(runner.now + timedelta(seconds=100))
        assert runner._current_app is AppKind.CHAT
        assert any(e.kind in ("app_launch", "app_focus") for e in runner._events)

        # Session deadline stops remaining distraction actions.
        runner2 = SimulationRunner(persona, seed=7)
        runner2.scheduler.distraction_template = lambda: template  # type: ignore[method-assign]
        limit = runner2.now + timedelta(seconds=4)
        runner2._run_distraction(limit)
        assert runner2.now <= limit + timedelta(seconds=2)

        # Event cap stops distraction execution immediately.
        cfg = SimulationConfig(max_events=0)
        runner3 = SimulationRunner(persona, seed=7, config=cfg)
        runner3.scheduler.distraction_template = lambda: template  # type: ignore[method-assign]
        before_ms = runner3.t_ms
        runner3._run_distraction(runner3.now + timedelta(seconds=100))
        assert runner3.t_ms == before_ms
