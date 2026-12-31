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
        chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        policy = SafetyPolicy(allowed_executables=frozenset({chrome}), allow_launch=True)
        policy.check_launch(chrome)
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
            allowed_executables=frozenset({r"C:\Program Files\Google\Chrome\Application\chrome.exe"}),
            allow_launch=True,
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

    def test_perception_and_window_verification(self, persona: Persona) -> None:
        class MockPerceptionBackend(DryRunBackend):
            def __init__(self) -> None:
                super().__init__()
                self.focused = False

            def execute(self, op: str, **args: object) -> dict[str, object]:
                if op == "focus":
                    self.focused = True
                if op == "windows":
                    return {
                        "windows": [
                            {"process": "chrome.exe", "title": "Inbox", "focused": self.focused}
                        ]
                    }
                if op == "active_window":
                    if self.focused:
                        return {"window": {"process": "chrome.exe", "title": "Inbox", "focused": True}}
                    return {"window": None}
                return super().execute(op, **args)

        backend = MockPerceptionBackend()
        shot = backend.screenshot(x=10, y=20, width=100, height=50)
        assert shot["width"] == 100
        assert shot["height"] == 50

        win = backend.wait_for_window("chrome.exe", timeout_s=0.1)
        assert win is not None
        assert win["process"] == "chrome.exe"
        assert backend.verify_focus("chrome.exe", retries=1, delay_s=0.01) is True

        app = persona.apps[0]
        plan = _plan(
            [
                InputEvent(t_ms=0, kind=InputKind.APP_LAUNCH, app=app.kind.value),
                InputEvent(t_ms=10, kind=InputKind.APP_SWITCH, app=app.kind.value),
            ],
            persona,
        )
        # DryRunBackend returns empty windows/none active_window, so verify_windows records errors.
        dry = DryRunBackend()
        stats = replay_plan(plan, dry, persona=persona, speed=0, verify_windows=True)
        assert len(stats.errors) == 2

    def test_uia_methods_and_element_center_normalisation(self) -> None:
        class MockUiaBackend(DryRunBackend):
            def execute(self, op: str, **args: object) -> dict[str, object]:
                if op == "ui_find":
                    return {
                        "elements": [
                            {
                                "name": "Send",
                                "automationId": "btnSend",
                                "controlType": "Button",
                                "centerX": 960,
                                "centerY": 540,
                                "enabled": True,
                            }
                        ]
                    }
                return super().execute(op, **args)

        backend = MockUiaBackend()
        assert backend.ui_tree(max_depth=3)["elements"] == []
        assert backend.ui_invoke(name="Send", control_type="Button")["invoked"] is True
        assert backend.ui_set_text("hello@example.com", automation_id="toField")["set"] is True

        elem = backend.wait_for_element(name="Send", control_type="Button", timeout_s=0.1)
        assert elem is not None
        nx, ny = backend.normalised_element_center(
            elem,
            {"left": 0, "top": 0, "width": 1921, "height": 1081},
        )
        assert nx == pytest.approx(0.5)
        assert ny == pytest.approx(0.5)

        dry = DryRunBackend()
        assert dry.wait_for_element(name="Missing", timeout_s=0.01, poll_s=0.01) is None


class TestRecordingBackendTraceCapture:
    def test_captures_mouse_move_target_boundary_and_key_timing(self, tmp_path: Path) -> None:
        from mimichost.mining import TraceEventKind, load_session_trace, mine_session

        jsonl = tmp_path / "cmd.trace.jsonl"
        session_path = tmp_path / "session.json"
        with RecordingBackend(
            DryRunBackend(),
            jsonl,
            session_trace=session_path,
            authorised=True,
            session_id="rec-1",
            persona_id="P-01",
        ) as rec:
            rec.set_trace_time(0.0)
            rec.record_task_boundary(label="job-1")
            rec.launch(r"C:\Windows\notepad.exe")

            rec.set_trace_time(100.0)
            rec.move(0.25, 0.50)
            rec.set_trace_time(180.0)
            rec.record_target_observation(label="editor", x=0.25, y=0.50, source="heuristic")
            rec.button("left", True, 0.25, 0.50)
            rec.set_trace_time(240.0)
            rec.button("left", False, 0.25, 0.50)

            # Shifted letter + space + lowercase + punctuation -> "H i"
            rec.set_trace_time(400.0)
            rec.key("shift", True)
            rec.set_trace_time(420.0)
            rec.key("h", True)
            rec.set_trace_time(490.0)
            rec.key("h", False)
            rec.set_trace_time(510.0)
            rec.key("shift", False)

            rec.set_trace_time(600.0)
            rec.key("space", True)
            rec.set_trace_time(660.0)
            rec.key("space", False)

            rec.set_trace_time(740.0)
            rec.key("i", True)
            rec.set_trace_time(810.0)
            rec.key("i", False)

            # Ctrl+S chord -> HOTKEY
            rec.set_trace_time(1000.0)
            rec.key("ctrl", True)
            rec.set_trace_time(1030.0)
            rec.key("s", True)
            rec.set_trace_time(1110.0)
            rec.key("s", False)
            rec.set_trace_time(1150.0)
            rec.key("ctrl", False)

            # Unreleased key should be flushed on close()
            rec.set_trace_time(1300.0)
            rec.key("a", True)
            rec.set_trace_time(1350.0)

        trace = load_session_trace(session_path)
        assert trace.authorised is True
        assert trace.session_id == "rec-1"
        assert trace.persona_id == "P-01"
        assert [ev.t_ms for ev in trace.events] == sorted(ev.t_ms for ev in trace.events)

        kinds = [ev.kind for ev in trace.events]
        assert TraceEventKind.TASK_BOUNDARY in kinds
        assert TraceEventKind.MOUSE_MOVE in kinds
        assert TraceEventKind.TARGET_OBSERVED in kinds
        assert TraceEventKind.HOTKEY in kinds

        moves = [ev for ev in trace.events if ev.kind is TraceEventKind.MOUSE_MOVE]
        assert len(moves) == 1
        assert moves[0].x == pytest.approx(0.25)
        assert moves[0].y == pytest.approx(0.50)

        targets = [ev for ev in trace.events if ev.kind is TraceEventKind.TARGET_OBSERVED]
        assert len(targets) == 1
        assert targets[0].target is not None
        assert targets[0].target.label == "editor"
        assert targets[0].target.source == "heuristic"

        hotkeys = [ev for ev in trace.events if ev.kind is TraceEventKind.HOTKEY]
        assert len(hotkeys) == 1
        assert hotkeys[0].keys == ("ctrl", "s")
        assert hotkeys[0].duration_ms == pytest.approx(110.0)

        presses = [ev for ev in trace.events if ev.kind is TraceEventKind.PRESS_KEY]
        by_key = {ev.key: ev for ev in presses}
        assert by_key["h"].metadata.get("modifiers") == ["shift"]
        assert by_key["h"].duration_ms == pytest.approx(70.0)
        assert by_key["space"].duration_ms == pytest.approx(60.0)
        assert by_key["a"].duration_ms == pytest.approx(50.0)

        # Ensure mining coalesces shifted chars + "space" cleanly.
        from mimichost.mining import MiningConfig
        from mimichost.mining.miner import _normalise_events

        cfg = MiningConfig(
            min_region_support=1,
            min_node_support=1,
            min_edge_support=1,
            min_workflow_support=1,
            redact_text=False,
        )
        bundle = mine_session(trace, config=cfg)
        assert bundle.ui_map.apps
        normalised = _normalise_events(trace, cfg)
        typed_texts = [ev.text for ev in normalised if ev.kind is TraceEventKind.TYPE_TEXT]
        assert "H i" in typed_texts

    def test_replay_plan_before_event_hook(self, persona: Persona, tmp_path: Path) -> None:
        plan = _plan(
            [
                InputEvent(t_ms=0.0, kind=InputKind.MOUSE_MOVE, x=0.1, y=0.2, label="search_box"),
                InputEvent(
                    t_ms=50.0,
                    kind=InputKind.MOUSE_DOWN,
                    x=0.1,
                    y=0.2,
                    button="left",
                    label="search_box",
                ),
                InputEvent(t_ms=110.0, kind=InputKind.MOUSE_UP, x=0.1, y=0.2, button="left"),
            ],
            persona,
        )
        seen: list[tuple[int, InputKind]] = []
        session_path = tmp_path / "hook.session.json"
        with RecordingBackend(
            DryRunBackend(),
            tmp_path / "hook.trace.jsonl",
            session_trace=session_path,
            authorised=True,
        ) as rec:

            def _before(ev: InputEvent, idx: int) -> None:
                rec.set_trace_time(ev.t_ms)
                seen.append((idx, ev.kind))
                if ev.kind is InputKind.MOUSE_DOWN and ev.label:
                    rec.record_target_observation(label=ev.label, x=ev.x, y=ev.y)

            replay_plan(plan, rec, persona=persona, speed=0.0, before_event=_before)

        assert seen == [
            (0, InputKind.MOUSE_MOVE),
            (1, InputKind.MOUSE_DOWN),
            (2, InputKind.MOUSE_UP),
        ]
        trace = rec.build_session_trace()
        assert any(ev.t_ms == pytest.approx(50.0) and ev.target is not None for ev in trace.events)
        assert any(ev.t_ms == pytest.approx(0.0) and ev.kind.value == "mouse_move" for ev in trace.events)


class TestSafetyPolicyCanonicalPaths:
    def test_requires_canonical_full_path_and_rejects_unc_and_spoofing(self) -> None:
        system_notepad = r"C:\Windows\System32\notepad.exe"
        policy = SafetyPolicy(
            allowed_executables=frozenset({system_notepad}),
            allow_launch=True,
        )
        policy.check_launch(system_notepad)
        policy.check_launch("C:/Windows/System32/NOTEPAD.EXE")
        policy.check_launch(r"C:\Windows\SysWOW64\..\System32\notepad.exe")

        with pytest.raises(PermissionError, match="not in the allow-list"):
            policy.check_launch(r"C:\Temp\notepad.exe")
        with pytest.raises(PermissionError, match="not in the allow-list"):
            policy.check_launch(r"C:\Windows\System32\..\..\Temp\notepad.exe")
        with pytest.raises(PermissionError, match="not in the allow-list"):
            policy.check_launch("notepad.exe")
        with pytest.raises(PermissionError, match="UNC or device path"):
            policy.check_launch(r"\\evil\share\notepad.exe")
        with pytest.raises(PermissionError, match="UNC or device path"):
            policy.check_launch(r"\\?\C:\Windows\System32\notepad.exe")

    def test_bare_allow_list_entry_does_not_allow_arbitrary_directory(self) -> None:
        policy = SafetyPolicy(
            allowed_executables=frozenset({"notepad.exe"}),
            allow_launch=True,
        )
        policy.check_launch("notepad.exe")
        with pytest.raises(PermissionError, match="not in the allow-list"):
            policy.check_launch(r"C:\Temp\notepad.exe")


class TestAbortCleanupAndExactUiFlag:
    def test_replay_plan_releases_held_keys_and_buttons_on_kill_switch(
        self, persona: Persona, tmp_path: Path
    ) -> None:
        flag = tmp_path / "STOP"
        policy = SafetyPolicy(kill_switch=flag)
        plan = _plan(
            [
                InputEvent(t_ms=0, kind=InputKind.KEY_DOWN, key="ctrl"),
                InputEvent(t_ms=10, kind=InputKind.KEY_DOWN, key="shift"),
                InputEvent(t_ms=20, kind=InputKind.MOUSE_DOWN, button="left", x=0.2, y=0.3),
                InputEvent(t_ms=30, kind=InputKind.KEY_DOWN, key="a"),
            ],
            persona,
        )
        backend = DryRunBackend()

        def _trigger_after_mouse(_ev: InputEvent, idx: int) -> None:
            if idx == 2:
                flag.write_text("stop")

        with pytest.raises(KeyboardInterrupt):
            replay_plan(
                plan,
                backend,
                persona=persona,
                speed=0,
                policy=policy,
                on_event=_trigger_after_mouse,
            )

        releases = backend.log[3:]
        assert [(e["op"], e.get("button") or e.get("key"), e["down"]) for e in releases] == [
            ("button", "left", False),
            ("key", "shift", False),
            ("key", "ctrl", False),
        ]

    def test_replay_plan_releases_held_keys_on_state_error_and_backend_error(
        self, persona: Persona
    ) -> None:
        from mimichost.actuation import ScreenStateTransitionError

        class FailingStateVerifier:
            def capture_frame(self, backend: object) -> None:
                return None

            def verify_transition(self, backend: object, *, before_frame: object = None) -> object:
                return type("Res", (), {"ok": False, "status": "unexpected_dialog", "message": "boom"})()

        plan = _plan(
            [
                InputEvent(t_ms=0, kind=InputKind.KEY_DOWN, key="ctrl"),
                InputEvent(t_ms=10, kind=InputKind.MARK, label="check"),
                InputEvent(t_ms=20, kind=InputKind.KEY_UP, key="ctrl"),
            ],
            persona,
        )
        backend = DryRunBackend()
        with pytest.raises(ScreenStateTransitionError):
            replay_plan(
                plan,
                backend,
                persona=persona,
                speed=0,
                state_verifier=FailingStateVerifier(),
                verify_screen_transitions=True,
            )
        assert backend.log[-1]["op"] == "key"
        assert backend.log[-1]["key"] == "ctrl"
        assert backend.log[-1]["down"] is False

        class MidChordFailBackend(DryRunBackend):
            def execute(self, op: str, **args: object) -> dict[str, object]:
                if op == "key" and args.get("key") == "s" and args.get("down") is True:
                    raise AgentError("injected failure")
                return super().execute(op, **args)

        chord_plan = _plan(
            [
                InputEvent(t_ms=0, kind=InputKind.KEY_DOWN, key="ctrl"),
                InputEvent(t_ms=10, kind=InputKind.KEY_DOWN, key="s"),
            ],
            persona,
        )
        fail_backend = MidChordFailBackend()
        with pytest.raises(AgentError, match="injected failure"):
            replay_plan(chord_plan, fail_backend, persona=persona, speed=0)
        assert fail_backend.log[-1] == {**fail_backend.log[-1], "op": "key", "key": "ctrl", "down": False}

    def test_ui_helpers_send_exact_name_only_when_enabled(self) -> None:
        backend = DryRunBackend()
        backend.ui_find(name="OK")
        backend.ui_find(name="OK", exact_name=True)
        backend.ui_invoke(name="OK", hwnd=42, exact_name=True)
        backend.ui_set_text("v", name="Field", exact_name=True)

        assert "exact_name" not in backend.log[0]
        assert backend.log[1]["exact_name"] is True
        assert backend.log[2]["hwnd"] == 42
        assert backend.log[2]["exact_name"] is True
        assert backend.log[3]["exact_name"] is True
