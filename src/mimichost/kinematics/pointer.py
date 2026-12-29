"""Cursor dynamics: Fitts' law timing, ballistic + corrective submovements.

Composition of a single pointer movement
----------------------------------------
1. **Reaction** — visuomotor latency before the hand starts moving
   (log-normal, ~180-280 ms median).
2. **Ballistic phase** — Flash & Hogan minimum-jerk trajectory whose duration
   comes from Fitts' law.  Fitts' law sets *how long*, minimum-jerk sets
   *what shape*.  A wind-derived lateral perturbation (pinned at both ends)
   removes the tell-tale perfect straight line.
3. **Optional overshoot + correction** — a fraction of movements overrun the
   target and are closed with a short WindMouse correction submovement,
   which is where human cursor paths actually curve.
4. **Tremor** — 8-12 Hz physiological oscillation plus 1/f drift, scaled by
   cumulative fatigue.

The result is a dense sample stream suitable for replay through a raw input
driver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from mimichost.kinematics.minjerk import plan_trajectory
from mimichost.kinematics.tremor import PinkNoise, TremorModel
from mimichost.kinematics.windmouse import windmouse_params_for_distance, windmouse_path
from mimichost.models import Persona, clamp

__all__ = ["Desktop", "MouseEvent", "PointerModel", "PointingResult"]


@dataclass(frozen=True, slots=True)
class MouseEvent:
    t_ms: float
    x: float
    y: float
    kind: Literal["move", "down", "up", "wheel"] = "move"
    button: Literal["left", "right", "middle"] | None = None
    wheel: int = 0


@dataclass
class PointingResult:
    events: list[MouseEvent] = field(default_factory=list)
    reaction_ms: float = 0.0
    ballistic_ms: float = 0.0
    correction_ms: float = 0.0
    overshoot_px: float = 0.0

    @property
    def duration_ms(self) -> float:
        return self.reaction_ms + self.ballistic_ms + self.correction_ms

    @property
    def path_length(self) -> float:
        return sum(
            math.dist((self.events[i].x, self.events[i].y),
                      (self.events[i - 1].x, self.events[i - 1].y))
            for i in range(1, len(self.events))
        )


@dataclass
class _Desktop:
    width: int = 1920
    height: int = 1080

    def clamp_point(self, p: tuple[float, float]) -> tuple[float, float]:
        return (clamp(p[0], 0.0, self.width - 1.0), clamp(p[1], 0.0, self.height - 1.0))


Desktop = _Desktop


class PointerModel:
    """Persona-conditioned pointer simulator."""

    def __init__(
        self,
        persona: Persona,
        rng: object,
        desktop: _Desktop | None = None,
    ) -> None:
        self.persona = persona
        self.rng = rng
        self.desktop = desktop or _Desktop()
        self.tremor = TremorModel(
            amplitude_px=persona.tremor_amplitude,
            frequency_hz=persona.tremor_frequency_hz,
            rng=rng,
        )
        self._drift = PinkNoise(rng, octaves=4)

    # -- timing ------------------------------------------------------------
    def fitts_duration_ms(self, distance_px: float, target_width_px: float) -> float:
        """Shannon formulation of Fitts' law, in milliseconds."""
        w = max(4.0, target_width_px)
        index = math.log2(2.0 * max(1.0, distance_px) / w + 1.0)
        t = self.persona.fitts_a_ms + self.persona.fitts_b_ms * index
        return clamp(t, 150.0, 1600.0)

    def reaction_ms(self) -> float:
        # Simple visual reaction time is log-normal around 210 ms.
        return clamp(self.rng.lognormvariate(math.log(205.0), 0.22), 110.0, 520.0)  # type: ignore[attr-defined]

    # -- path helpers ------------------------------------------------------
    def _lateral_offsets(self, n: int, distance: float) -> list[float]:
        """Smooth, endpoint-pinned lateral deviation in pixels."""
        if n < 3:
            return [0.0] * n
        scale = min(3.2, 0.014 * distance + 0.35)
        raw = [self._drift.next() for _ in range(n)]
        # Centre the noise, then window with sin(pi*tau) so endpoints are exact.
        mean = sum(raw) / n
        out = []
        for i, v in enumerate(raw):
            tau = i / (n - 1)
            out.append((v - mean) * scale * math.sin(math.pi * tau))
        return out

    def _sample_times(self, duration_ms: float, hz: float) -> list[float]:
        """Sample timestamps with jitter and occasional missed polls."""
        period = 1000.0 / hz
        n = max(2, round(duration_ms / period) + 1)
        ts = [0.0]
        t = 0.0
        for _ in range(1, n):
            step = period * self.rng.uniform(0.72, 1.32)  # type: ignore[attr-defined]
            if self.rng.random() < 0.015:  # type: ignore[attr-defined]
                step += period  # USB poll coalesced / frame dropped
            t += step
            ts.append(t)
        scale = duration_ms / ts[-1]
        return [x * scale for x in ts]

    def _with_tremor(
        self,
        events: list[MouseEvent],
        fatigue: float,
        t0: float,
    ) -> list[MouseEvent]:
        out: list[MouseEvent] = []
        for e in events:
            dx, dy = self.tremor.offset(e.t_ms - t0, fatigue)
            x, y = self.desktop.clamp_point((e.x + dx, e.y + dy))
            out.append(MouseEvent(e.t_ms, x, y, e.kind, e.button, e.wheel))
        return out

    # -- public API --------------------------------------------------------
    def move_to(
        self,
        start: tuple[float, float],
        target: tuple[float, float],
        *,
        start_ms: float,
        target_width_px: float = 24.0,
        fatigue: float = 0.0,
    ) -> PointingResult:
        rng = self.rng
        start = self.desktop.clamp_point(start)
        target = self.desktop.clamp_point(target)
        dx, dy = target[0] - start[0], target[1] - start[1]
        distance = math.hypot(dx, dy)
        result = PointingResult()

        if distance < 1.0:
            result.events = [MouseEvent(start_ms, target[0], target[1])]
            return result

        result.reaction_ms = self.reaction_ms()
        total = self.fitts_duration_ms(distance, target_width_px)
        # Fatigue slows the ballistic phase and lengthens the correction.
        total *= 1.0 + 0.35 * clamp(fatigue, 0.0, 1.0)
        result.ballistic_ms = total * rng.uniform(0.72, 0.88)  # type: ignore[attr-defined]
        result.correction_ms = total - result.ballistic_ms

        # ---- ballistic submovement ---------------------------------------
        overshoots = distance > 60 and rng.random() < self.persona.overshoot_rate  # type: ignore[attr-defined]
        primary_end = target
        if overshoots:
            over = distance * rng.uniform(0.012, 0.055) + rng.uniform(1.0, 3.0)  # type: ignore[attr-defined]
            ux, uy = dx / distance, dy / distance
            # Slight lateral component: overshoots are rarely dead ahead.
            ang = math.atan2(uy, ux) + rng.gauss(0.0, 0.16)  # type: ignore[attr-defined]
            primary_end = (target[0] + math.cos(ang) * over, target[1] + math.sin(ang) * over)
            result.overshoot_px = over

        hz = 90.0 * (1.0 - 0.25 * clamp(fatigue, 0.0, 1.0))
        profile = plan_trajectory(
            start, primary_end, result.ballistic_ms, sample_hz=hz,
            skew=clamp(rng.gauss(0.8, 0.06), 0.62, 0.95),  # type: ignore[attr-defined]
            rng=rng,
        )
        n = len(profile.xs)
        lateral = self._lateral_offsets(n, distance)
        ux, uy = dx / distance, dy / distance
        # Perpendicular unit vector.
        px, py = -uy, ux
        t0 = start_ms + result.reaction_ms
        for i in range(n):
            jitter = lateral[i]
            x = profile.xs[i] + px * jitter
            y = profile.ys[i] + py * jitter
            result.events.append(MouseEvent(t0 + profile.ts_ms[i], x, y))
        result.events = self._with_tremor(result.events, fatigue, t0)

        # ---- corrective submovement --------------------------------------
        last_t = result.events[-1].t_ms
        if result.overshoot_px > 0.5:
            corr_start = (result.events[-1].x, result.events[-1].y)
            params = windmouse_params_for_distance(result.overshoot_px)
            path = list(windmouse_path(corr_start, target, params, rng))
            corr_duration = clamp(result.correction_ms, 70.0, 320.0)
            step = corr_duration / max(1, len(path))
            t = last_t
            for (x, y) in path:
                t += step * rng.uniform(0.7, 1.3)  # type: ignore[attr-defined]
                x, y = self.desktop.clamp_point((x, y))
                result.events.append(MouseEvent(t, x, y))
        else:
            # Land exactly on target: tiny subconscious settle.
            x, y = self.desktop.clamp_point(target)
            result.events.append(MouseEvent(last_t + result.correction_ms * 0.4, x, y))

        # Guarantee the final sample is exactly on target.
        result.events[-1] = MouseEvent(result.events[-1].t_ms, *target)
        self.tremor.advance(result.duration_ms)
        return result

    def click(
        self,
        position: tuple[float, float],
        *,
        t_ms: float,
        double: bool = False,
        button: Literal["left", "right", "middle"] = "left",
    ) -> list[MouseEvent]:
        rng = self.rng
        x, y = self.desktop.clamp_point(position)
        # Mice translate a few pixels under the finger during a press.
        jx, jy = rng.gauss(0.0, 0.7), rng.gauss(0.0, 0.7)  # type: ignore[attr-defined]
        out: list[MouseEvent] = []
        dwell_lo, dwell_hi = self.persona.click_dwell_ms or (64.0, 132.0)
        dwell = rng.uniform(dwell_lo, dwell_hi)  # type: ignore[attr-defined]
        presses = 2 if double else 1
        t = t_ms
        down_x, down_y = self.desktop.clamp_point((x + jx, y + jy))
        up_x, up_y = self.desktop.clamp_point((x + jx * 0.6, y + jy * 0.6))
        for i in range(presses):
            out.append(MouseEvent(t, down_x, down_y, "down", button))
            out.append(MouseEvent(t + dwell, up_x, up_y, "up", button))
            if i + 1 < presses:
                t += dwell + rng.uniform(72.0, 118.0)  # type: ignore[attr-defined]
        return out

    def drag(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        *,
        t_ms: float,
        button: Literal["left", "right", "middle"] = "left",
    ) -> PointingResult:
        result = self.move_to(start, end, start_ms=t_ms, target_width_px=8.0)
        x0, y0 = self.desktop.clamp_point(start)
        down = MouseEvent(t_ms, x0, y0, "down", button)
        up = MouseEvent(result.events[-1].t_ms + self.rng.uniform(70.0, 140.0),  # type: ignore[attr-defined]
                        result.events[-1].x, result.events[-1].y, "up", button)
        result.events = [down, *result.events, up]
        return result

    def scroll(
        self,
        position: tuple[float, float],
        *,
        t_ms: float,
        notches: int = -4,
    ) -> list[MouseEvent]:
        """Wheel scrolling is bursty: humans send 1-3 notches per gesture."""
        rng = self.rng
        x, y = self.desktop.clamp_point(position)
        out: list[MouseEvent] = []
        t = t_ms
        remaining = abs(notches)
        sign = -1 if notches < 0 else 1
        while remaining > 0:
            burst = min(remaining, rng.choice((1, 1, 2, 3)))  # type: ignore[attr-defined]
            for _ in range(burst):
                out.append(MouseEvent(t, x, y, "wheel", None, sign * 120))
                t += rng.uniform(26.0, 58.0)  # type: ignore[attr-defined]
            remaining -= burst
            t += rng.uniform(90.0, 260.0)  # type: ignore[attr-defined]
        return out
