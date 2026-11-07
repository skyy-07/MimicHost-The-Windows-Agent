"""Circadian activity intensity and fatigue.

The engine treats the working day as an *inhomogeneous Poisson process*: the
rate at which a person starts a new cognitive task, ``lambda(t)``, varies over
the day with two Gaussian peaks and a post-lunch dip.  Event times are drawn
by thinning, which is exact for any bounded rate function.

Fatigue is modelled as a saturating exponential over *active* hours, partially
reset by lunch.  It feeds back into three places:

* the task-initiation rate (``lambda`` is scaled down),
* typing and pointing speed (through the kinematics layer),
* the probability of self-interruption.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from mimichost.models import Chronotype, Persona, clamp

__all__ = ["CircadianEngine", "DayWindow"]

_CHRONOTYPE_SHIFT: dict[Chronotype, float] = {
    Chronotype.LARK: -1.15,
    Chronotype.INTERMEDIATE: 0.0,
    Chronotype.OWL: 1.35,
}


@dataclass(frozen=True, slots=True)
class DayWindow:
    """Resolved working window for one calendar day."""

    day: date
    start: datetime
    end: datetime
    lunch_start: datetime
    lunch_end: datetime

    def active_seconds(self) -> float:
        return max(0.0, (self.end - self.start).total_seconds()
                   - (self.lunch_end - self.lunch_start).total_seconds())

    def contains(self, when: datetime) -> bool:
        return self.start <= when < self.end

    def in_lunch(self, when: datetime) -> bool:
        return self.lunch_start <= when < self.lunch_end


class CircadianEngine:
    """Deterministic, persona-conditioned activity generator."""

    #: Tasks per minute at the peak of a good day.
    PEAK_TASK_RATE = 0.34
    #: Floor so that quiet afternoons still produce occasional activity.
    FLOOR_TASK_RATE = 0.045
    #: Time constant of fatigue accumulation, in active hours.
    FATIGUE_TAU_HOURS = 3.9

    def __init__(self, persona: Persona) -> None:
        self.persona = persona
        self.shift_hours = _CHRONOTYPE_SHIFT[persona.chronotype]

    # -- day shape ---------------------------------------------------------
    def window_for(self, day: date, rng: object | None = None) -> DayWindow | None:
        """Resolve start/end times with human jitter, or ``None`` if absent.

        Passing ``rng`` makes the jitter stochastic; without it the nominal
        schedule is returned, which is what the UI uses for previews.
        """
        if not self.persona.is_workday(day):
            return None
        absent = rng is not None and rng.random() < self.persona.absence_probability  # type: ignore[attr-defined]
        if absent:
            return None

        def jitter(seconds: float) -> float:
            return 0.0 if rng is None else rng.gauss(0.0, seconds)  # type: ignore[attr-defined]

        start = datetime.combine(day, self.persona.work_start) + timedelta(seconds=jitter(700))
        end = datetime.combine(day, self.persona.work_end) + timedelta(seconds=jitter(900))
        lunch_start = datetime.combine(day, self.persona.lunch_start) + timedelta(seconds=jitter(600))
        lunch_minutes = self.persona.lunch_minutes
        if rng is not None:
            lunch_minutes = max(15, int(lunch_minutes + rng.gauss(0, 7)))  # type: ignore[attr-defined]
        lunch_end = lunch_start + timedelta(minutes=lunch_minutes)
        if end <= start:
            end = start + timedelta(hours=8)
        return DayWindow(day, start, end, lunch_start, lunch_end)

    # -- rate function -----------------------------------------------------
    def intensity(self, when: datetime) -> float:
        """Expected task initiations per minute at ``when`` (0 before/after work)."""
        hour = when.hour + when.minute / 60.0 + when.second / 3600.0
        h = hour + self.shift_hours
        morning = 0.90 * math.exp(-0.5 * ((h - 10.15) / 1.45) ** 2)
        afternoon = 0.74 * math.exp(-0.5 * ((h - 15.20) / 1.70) ** 2)
        dip = 0.30 * math.exp(-0.5 * ((h - 13.75) / 0.72) ** 2)
        lam = self.FLOOR_TASK_RATE + self.PEAK_TASK_RATE * (morning + afternoon - dip)
        lam = clamp(lam, 0.012, self.PEAK_TASK_RATE * 1.35)

        # Work-window mask with 18-minute soft edges.
        start_h = self.persona.work_start.hour + self.persona.work_start.minute / 60.0
        end_h = self.persona.work_end.hour + self.persona.work_end.minute / 60.0
        lam *= _logistic((hour - start_h) / 0.30) * _logistic((end_h - hour) / 0.30)

        # Lunch is dead time.
        lh = self.persona.lunch_start.hour + self.persona.lunch_start.minute / 60.0
        lunch_len = self.persona.lunch_minutes / 60.0
        lam *= 1.0 - 0.92 * math.exp(-0.5 * ((hour - (lh + lunch_len / 2)) / (lunch_len / 2 + 0.12)) ** 2)

        f = self.fatigue_at(when)
        lam *= 1.0 - 0.45 * f
        return max(0.004, lam)

    def max_intensity(self) -> float:
        return self.PEAK_TASK_RATE * 1.35

    def activity_curve(self, day: date, step_minutes: int = 10) -> list[tuple[datetime, float]]:
        """Sampled ``(time, intensity)`` for plotting."""
        base = datetime.combine(day, time(6, 0))
        out = []
        for i in range(int(18 * 60 / step_minutes)):
            t = base + timedelta(minutes=i * step_minutes)
            out.append((t, self.intensity(t)))
        return out

    # -- sampling ----------------------------------------------------------
    def sample_event_times(self, start: datetime, end: datetime, rng: object) -> list[datetime]:
        """Exact thinning sampler for the inhomogeneous Poisson process."""
        out: list[datetime] = []
        t = start
        lam_max_per_s = self.max_intensity() / 60.0
        guard = 0
        while t < end and guard < 200_000:
            guard += 1
            t += timedelta(seconds=rng.expovariate(lam_max_per_s))  # type: ignore[attr-defined]
            if t >= end:
                break
            lam = self.intensity(t) / 60.0
            if rng.random() < lam / lam_max_per_s:  # type: ignore[attr-defined]
                out.append(t)
        return out

    def sample_gap_seconds(self, when: datetime, rng: object, maximum: float = 900.0) -> float:
        """Idle gap before the next task, in seconds."""
        rate_per_s = max(1e-6, self.intensity(when) / 60.0)
        gap = rng.expovariate(rate_per_s)  # type: ignore[attr-defined]
        return clamp(gap, 12.0, maximum)

    # -- fatigue -----------------------------------------------------------
    def fatigue_at(self, when: datetime, breaks_seconds: float = 0.0) -> float:
        """Cumulative fatigue in ``[0, 0.95]`` at ``when``."""
        window = self.window_for(when.date())
        if window is None:
            return 0.0
        active = (when - window.start).total_seconds() - breaks_seconds
        # Lunch restores roughly 45 % of accumulated fatigue.
        if when >= window.lunch_end:
            pre = (window.lunch_start - window.start).total_seconds() - breaks_seconds
            post = max(0.0, (when - window.lunch_end).total_seconds())
            f_pre = 1.0 - math.exp(-max(0.0, pre) / (self.FATIGUE_TAU_HOURS * 3600))
            f_post = 1.0 - math.exp(-post / (self.FATIGUE_TAU_HOURS * 3600))
            return clamp(0.55 * f_pre + f_post * (1.0 - 0.55 * f_pre), 0.0, 0.95)
        f = 1.0 - math.exp(-max(0.0, active) / (self.FATIGUE_TAU_HOURS * 3600))
        return clamp(f, 0.0, 0.95)

    #: Length of the window over which ``distraction_probability`` is defined.
    DISTRACTION_HORIZON_MINUTES = 10.0

    def distraction_hazard(self, when: datetime) -> float:
        """Self-interruption rate per minute, rising with fatigue."""
        base = self.persona.distraction_rate_per_hour / 60.0
        f = self.fatigue_at(when)
        return base * (1.0 + 1.1 * f)

    def distraction_probability(self, when: datetime) -> float:
        """Probability of a self-interruption inside one 10-minute hazard window.

        Expressed as ``1 - exp(-rate * horizon)`` so that it is a proper
        survival probability: monotone in fatigue, never artificially pinned
        at a ceiling for plausible personas.
        """
        expected = self.distraction_hazard(when) * self.DISTRACTION_HORIZON_MINUTES
        return clamp(1.0 - math.exp(-expected), 0.0, 0.95)


def _logistic(x: float) -> float:
    if x > 40:
        return 1.0
    if x < -40:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))
