"""Circadian model: rate shape, sampling, fatigue and work windows."""

from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta

import pytest

from mimichost.models import Chronotype, Persona
from mimichost.persona.circadian import CircadianEngine
from mimichost.persona.generator import PersonaFactory


@pytest.fixture()
def persona() -> Persona:
    return PersonaFactory(seed=11).create(role=None, persona_id="P-CIRCA", display_name="Circa Test")


@pytest.fixture()
def engine(persona: Persona) -> CircadianEngine:
    return CircadianEngine(persona)


class TestIntensity:
    def test_has_morning_and_afternoon_peaks(self, engine: CircadianEngine) -> None:
        day = date(2026, 3, 4)  # Wednesday
        curve = {t.hour + t.minute / 60: v for t, v in engine.activity_curve(day, 10)}
        morning = max(v for h, v in curve.items() if 9.0 <= h <= 11.5)
        mid_afternoon = max(v for h, v in curve.items() if 14.5 <= h <= 16.5)
        assert morning > 0.15
        assert mid_afternoon > 0.12

    def test_lunch_dip_is_lowest_working_hour(self, engine: CircadianEngine) -> None:
        day = date(2026, 3, 4)
        at_lunch = engine.intensity(datetime.combine(day, time(12, 55)))
        at_morning = engine.intensity(datetime.combine(day, time(10, 15)))
        assert at_lunch < at_morning * 0.6

    def test_outside_work_hours_is_near_zero(self, engine: CircadianEngine) -> None:
        day = date(2026, 3, 4)
        assert engine.intensity(datetime.combine(day, time(3, 0))) < 0.01
        assert engine.intensity(datetime.combine(day, time(23, 0))) < 0.01

    def test_owl_shifts_peak_later(self) -> None:
        base = PersonaFactory(seed=5).create(persona_id="X1", display_name="X")
        lark = base.model_copy(update={"chronotype": Chronotype.LARK})
        owl = base.model_copy(update={"chronotype": Chronotype.OWL})
        day = date(2026, 3, 4)
        lark_curve = CircadianEngine(lark).activity_curve(day)
        owl_curve = CircadianEngine(owl).activity_curve(day)
        lark_peak = max(lark_curve, key=lambda p: p[1])[0]
        owl_peak = max(owl_curve, key=lambda p: p[1])[0]
        assert owl_peak > lark_peak


class TestSampling:
    def test_event_count_matches_rate(self, engine: CircadianEngine, persona: Persona) -> None:
        day = date(2026, 3, 4)
        window = engine.window_for(day)
        assert window is not None
        rng = random.Random(3)
        events = engine.sample_event_times(window.start, window.end, rng)
        hours = (window.end - window.start).total_seconds() / 3600
        assert 0.5 * hours < len(events) < 12 * hours

    def test_events_are_sorted_and_inside_window(self, engine: CircadianEngine) -> None:
        day = date(2026, 3, 4)
        window = engine.window_for(day)
        assert window is not None
        events = engine.sample_event_times(window.start, window.end, random.Random(4))
        assert events == sorted(events)
        assert all(window.start <= e < window.end for e in events)

    def test_gap_is_bounded(self, engine: CircadianEngine) -> None:
        when = datetime(2026, 3, 4, 10, 30)
        gaps = [engine.sample_gap_seconds(when, random.Random(i)) for i in range(200)]
        assert all(12.0 <= g <= 900.0 for g in gaps)


class TestFatigue:
    def test_grows_during_the_day(self, engine: CircadianEngine) -> None:
        day = date(2026, 3, 4)
        f9 = engine.fatigue_at(datetime.combine(day, time(9, 0)))
        f12 = engine.fatigue_at(datetime.combine(day, time(12, 0)))
        f17 = engine.fatigue_at(datetime.combine(day, time(17, 0)))
        assert 0.0 <= f9 < f12 < f17 <= 0.95

    def test_lunch_restores_some_capacity(self, engine: CircadianEngine) -> None:
        day = date(2026, 3, 4)
        before = engine.fatigue_at(datetime.combine(day, time(12, 20)))
        after = engine.fatigue_at(datetime.combine(day, time(13, 45)))
        assert after < before

    def test_distraction_probability_rises_with_fatigue(self, engine: CircadianEngine) -> None:
        day = date(2026, 3, 4)
        early = engine.distraction_probability(datetime.combine(day, time(9, 30)))
        late = engine.distraction_probability(datetime.combine(day, time(16, 45)))
        assert late > early


class TestWindow:
    def test_weekend_has_no_window(self, engine: CircadianEngine) -> None:
        assert engine.window_for(date(2026, 3, 7)) is None  # Saturday

    def test_workday_window_is_ordered(self, engine: CircadianEngine) -> None:
        window = engine.window_for(date(2026, 3, 4))
        assert window is not None
        assert window.start < window.lunch_start < window.lunch_end < window.end

    def test_jitter_is_stochastic_but_bounded(self, engine: CircadianEngine) -> None:
        starts = [
            engine.window_for(date(2026, 3, 4), random.Random(i)).start
            for i in range(20)
            if engine.window_for(date(2026, 3, 4), random.Random(i)) is not None
        ]
        assert len({s for s in starts}) > 1
        assert max(starts) - min(starts) < timedelta(hours=2)
