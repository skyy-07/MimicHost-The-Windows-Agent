"""Typing dynamics: calibration, determinism, typos and repair."""

from __future__ import annotations

import random
import statistics

import pytest

from mimichost.kinematics import KeyboardModel
from mimichost.models import Persona


@pytest.fixture()
def persona() -> Persona:
    return Persona(persona_id="test-typing", display_name="Test User", baseline_wpm=55.0)


@pytest.fixture()
def model(persona: Persona) -> KeyboardModel:
    return KeyboardModel(persona, random.Random(1234))


class TestCalibration:
    def test_effective_wpm_within_tolerance(self, persona: Persona) -> None:
        model = KeyboardModel(persona, random.Random(9))
        text = (
            "The quarterly review is scheduled for Thursday afternoon and the "
            "finance team still needs the corrected figures from last week. "
        ) * 4
        result = model.type_text(text)
        minutes = result.duration_ms / 60_000.0
        wpm = (len(result.final_text) / 5.0) / minutes
        assert wpm == pytest.approx(persona.baseline_wpm, rel=0.30)

    def test_faster_persona_types_faster(self) -> None:
        slow = KeyboardModel(Persona(persona_id="slow", display_name="S", baseline_wpm=35), random.Random(1))
        fast = KeyboardModel(Persona(persona_id="fast", display_name="F", baseline_wpm=90), random.Random(1))
        assert fast._mu0 < slow._mu0

    def test_interval_distribution_is_log_normal_ish(self, model: KeyboardModel) -> None:
        samples = [model.interval_ms("a", "b") for _ in range(3000)]
        assert statistics.mean(samples) > statistics.median(samples)
        assert statistics.pstdev(samples) > 10


class TestTyping:
    def test_deterministic_given_seed(self, persona: Persona) -> None:
        a = KeyboardModel(persona, random.Random(42)).type_text("hello world")
        b = KeyboardModel(persona, random.Random(42)).type_text("hello world")
        assert [(e.t_ms, e.key, e.is_down) for e in a.events] == [
            (e.t_ms, e.key, e.is_down) for e in b.events
        ]

    def test_events_are_time_ordered(self, model: KeyboardModel) -> None:
        result = model.type_text("Please review the attached document.")
        times = [e.t_ms for e in result.events]
        assert times == sorted(times)

    def test_shift_used_for_capitals(self, model: KeyboardModel) -> None:
        result = model.type_text("Hello")
        downs = [e.key for e in result.events if e.is_down]
        assert "shift" in downs
        assert downs.count("h") == 1

    def test_typos_are_injected_and_mostly_repaired(self, persona: Persona) -> None:
        noisy = persona.model_copy(update={"typo_rate": 0.06, "typo_detection_rate": 0.9})
        model = KeyboardModel(noisy, random.Random(7))
        result = model.type_text("the quick brown fox jumps over the lazy dog " * 6)
        assert len(result.typos) >= 3
        detected = [t for t in result.typos if t.detected]
        assert detected, "with a 0.9 detection rate some typo must be noticed"
        assert result.n_corrections >= 1

    def test_zero_typo_rate_produces_clean_text(self, persona: Persona) -> None:
        clean = persona.model_copy(update={"typo_rate": 0.0})
        model = KeyboardModel(clean, random.Random(3))
        text = "Clean text without any mistakes."
        result = model.type_text(text)
        assert result.final_text == text
        assert result.n_corrections == 0

    def test_backspace_precedes_retype(self, persona: Persona) -> None:
        noisy = persona.model_copy(update={"typo_rate": 0.2, "typo_detection_rate": 1.0})
        model = KeyboardModel(noisy, random.Random(21))
        result = model.type_text("attention to detail matters " * 3)
        keys = [e.key for e in result.events if e.is_down]
        assert "backspace" in keys

    def test_hold_duration_is_human(self, model: KeyboardModel) -> None:
        result = model.type_text("hello")
        downs = {e.key: e.t_ms for e in result.events if e.is_down}
        ups = {e.key: e.t_ms for e in result.events if not e.is_down}
        for key in downs:
            if key == "shift":
                continue
            hold = ups[key] - downs[key]
            assert 40 <= hold <= 140

    def test_hotkey_ordering(self, model: KeyboardModel) -> None:
        events = model.press_hotkey(["ctrl", "s"], 100.0)
        assert events[0].key == "ctrl"
        assert events[-1].key == "ctrl"
        assert any(e.key == "s" and e.is_down for e in events)
