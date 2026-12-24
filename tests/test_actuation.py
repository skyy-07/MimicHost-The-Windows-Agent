"""Actuation protocol, replay and safety interlock."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mimichost.actuation import (
    AgentError,
    DryRunBackend,
    RecordingBackend,
    Reply,
    Request,
    SafetyPolicy,
    replay_plan,
)
from mimichost.models import InputEvent, InputKind, Persona, RunPlan
from mimichost.persona.generator import PersonaFactory


@pytest.fixture(scope="module")
def persona() -> Persona:
    return PersonaFactory(seed=8).create(persona_id="P-ACT", display_name="Act Test")


def _plan(events: list[InputEvent], persona: Persona) -> RunPlan:
    now = datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc)
    return RunPlan(
        run_id="run-test",
        persona_id=persona.persona_id,
        started_at=now,
        finished_at=now,
        inputs=tuple(events),
        events=(),
        seed=1,
    )


class TestProtocol:
    def test_request_roundtrip(self) -> None:
        req = Request(7, "move", {"x": 0.5, "y": 0.25})
        decoded = Request.decode(req.encode())
        assert decoded == req

    def test_reply_success(self) -> None:
        reply = Reply.decode(json.dumps({"id": 3, "ok": True, "data": {"a": 1}}))
        assert reply.ok
        assert reply.raise_for_status()["a"] == 1

    def test_reply_failure_raises(self) -> None:
        reply = Reply.decode(json.dumps({"id": 3, "ok": False, "error": "nope"}))
        with pytest.raises(Exception, match="nope"):
            reply.raise_for_status()

    def test_malformed_request(self) -> None:
        with pytest.raises(AgentError):
            Request.decode("[]")


class TestSafetyPolicy:
    def test_launch_denied_by_default(self) -> None:
        policy = SafetyPolicy()
        with pytest.raises(PermissionError):
            policy.check_launch("chrome.exe")

    def test_allow_list_enforced(self) -> None:
        policy = SafetyPolicy(allowed_executables=frozenset({"chrome.exe"}), allow_launch=True)
        policy.check_launch(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        with pytest.raises(PermissionError):
            policy.check_launch(r"C:\Windows\System32\cmd.exe")

    def test_kill_switch(self, tmp_path: Path) -> None:
        flag = tmp_path / "STOP"
        flag.write_text("stop")
        policy = SafetyPolicy(kill_switch=flag)
        with pytest.raises(KeyboardInterrupt):
            policy.check_aborted()

    def test_duration_limit(self, persona: Persona) -> None:
        policy = SafetyPolicy(max_duration_s=1)
        plan = _plan([InputEvent(t_ms=0, kind=InputKind.MOUSE_MOVE, x=0.1, y=0.1)], persona)
        plan = plan.model_copy(
            update={"finished_at": plan.started_at.replace(hour=18)}
        )
        with pytest.raises(ValueError):
            policy.validate_plan(plan)


class TestReplay:
    def test_dry_run_records_everything(self, persona: Persona) -> None:
        plan = _plan(
            [
                InputEvent(t_ms=0, kind=InputKind.MOUSE_MOVE, x=0.2, y=0.3),
                InputEvent(t_ms=10, kind=InputKind.MOUSE_DOWN, x=0.2, y=0.3, button="left"),
                InputEvent(t_ms=80, kind=InputKind.MOUSE_UP, x=0.2, y=0.3, button="left"),
                InputEvent(t_ms=100, kind=InputKind.KEY_DOWN, key="a"),
                InputEvent(t_ms=160, kind=InputKind.KEY_UP, key="a"),
            ],
            persona,
        )
        backend = DryRunBackend()
        stats = replay_plan(plan, backend, persona=persona, speed=0)
        assert stats.moves == 1
        assert stats.clicks == 2  # down + up
        assert stats.keys == 2
        assert len(backend.log) == 5

    def test_app_launch_requires_policy(self, persona: Persona) -> None:
        plan = _plan([InputEvent(t_ms=0, kind=InputKind.APP_LAUNCH, app="browser")], persona)
        backend = DryRunBackend()
        policy = SafetyPolicy(allow_launch=False)
        stats = replay_plan(plan, backend, persona=persona, speed=0, policy=policy)
        assert stats.launches == 0
        assert stats.errors

    def test_app_launch_allowed(self, persona: Persona) -> None:
        plan = _plan([InputEvent(t_ms=0, kind=InputKind.APP_LAUNCH, app="browser")], persona)
        backend = DryRunBackend()
        policy = SafetyPolicy(
            allowed_executables=frozenset({"chrome.exe"}), allow_launch=True
        )
        stats = replay_plan(plan, backend, persona=persona, speed=0, policy=policy)
        assert stats.launches == 1

    def test_recording_backend_writes_trace(self, persona: Persona, tmp_path: Path) -> None:
        plan = _plan([InputEvent(t_ms=0, kind=InputKind.KEY_DOWN, key="x")], persona)
        trace = tmp_path / "trace.jsonl"
        with RecordingBackend(DryRunBackend(), trace) as recording:
            replay_plan(plan, recording, persona=persona, speed=0)
        lines = trace.read_text().strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["op"] == "key"

    def test_control_characters_become_logical_keys(self, persona: Persona) -> None:
        plan = _plan(
            [
                InputEvent(t_ms=0, kind=InputKind.KEY_DOWN, key=" "),
                InputEvent(t_ms=10, kind=InputKind.KEY_DOWN, key="\n"),
                InputEvent(t_ms=20, kind=InputKind.KEY_DOWN, key="\t"),
                InputEvent(t_ms=30, kind=InputKind.KEY_DOWN, key="\b"),
            ],
            persona,
        )
        backend = DryRunBackend()
        replay_plan(plan, backend, persona=persona, speed=0)
        assert [entry["key"] for entry in backend.log] == ["space", "enter", "tab", "backspace"]

    def test_speed_cannot_be_negative(self, persona: Persona) -> None:
        plan = _plan([], persona)
        with pytest.raises(ValueError):
            replay_plan(plan, DryRunBackend(), speed=-1)

    def test_recording_backend_tracks_commands_and_errors(
        self, persona: Persona, tmp_path: Path
    ) -> None:
        class FailingBackend(DryRunBackend):
            def execute(self, op: str, **args: object) -> dict[str, object]:
                self.stats.errors.append(f"boom on {op}")
                raise AgentError(f"boom on {op}")

        plan = _plan(
            [
                InputEvent(t_ms=0, kind=InputKind.MOUSE_MOVE, x=0.1, y=0.2),
                InputEvent(t_ms=10, kind=InputKind.KEY_DOWN, key="a"),
            ],
            persona,
        )
        trace = tmp_path / "stats.jsonl"
        with RecordingBackend(DryRunBackend(), trace) as recording:
            stats = replay_plan(plan, recording, persona=persona, speed=0)
        assert stats.commands == 2
        assert stats.moves == 1
        assert stats.keys == 1

        fail_trace = tmp_path / "fail.jsonl"
        with RecordingBackend(FailingBackend(), fail_trace) as recording_fail:
            with pytest.raises(AgentError, match="boom on key"):
                recording_fail.key("a", True)
            assert recording_fail.stats.commands == 1
            assert recording_fail.stats.errors == ["boom on key"]

    def test_missing_app_mapping_records_error(self, persona: Persona) -> None:
        plan = _plan(
            [
                InputEvent(t_ms=0, kind=InputKind.APP_LAUNCH, app="nonexistent"),
                InputEvent(t_ms=10, kind=InputKind.APP_SWITCH, app="nonexistent"),
            ],
            persona,
        )
        backend = DryRunBackend()
        stats = replay_plan(plan, backend, persona=persona, speed=0)
        assert stats.launches == 0
        assert len(stats.errors) == 2

    def test_kill_switch_interrupts_long_sleep(
        self, persona: Persona, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mimichost.actuation.base as act_base

        flag = tmp_path / "STOP"
        policy = SafetyPolicy(kill_switch=flag)
        plan = _plan(
            [InputEvent(t_ms=60_000, kind=InputKind.MOUSE_MOVE, x=0.1, y=0.1)],
            persona,
        )
        sleeps: list[float] = []

        def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            flag.write_text("stop")

        monkeypatch.setattr(act_base.time, "sleep", fake_sleep)
        with pytest.raises(KeyboardInterrupt):
            replay_plan(plan, DryRunBackend(), persona=persona, speed=1.0, policy=policy)
        assert sleeps
        assert sleeps[0] <= 0.5
