"""Flash & Hogan (1985) minimum-jerk trajectory generation.

The model minimises the integral of squared jerk over the movement, which
yields the classic quintic position profile

.. math::

    x(\\tau) = D (10\\tau^3 - 15\\tau^4 + 6\\tau^5), \\quad \\tau = t/T

Peak velocity occurs at ``tau = 0.5`` and equals ``1.875 D / T``.  Real human
pointing is slightly asymmetric (peak velocity arrives a little early), so
:func:`plan_trajectory` supports a *skew* exponent that warps the time axis
without breaking the start/end constraints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "PositionProfile",
    "asymmetric_warp",
    "minimum_jerk_position",
    "minimum_jerk_velocity",
    "plan_trajectory",
    "solve_duration_for_peak_velocity",
]


def minimum_jerk_position(tau: float) -> float:
    """Normalised displacement in ``[0, 1]`` for normalised time ``tau``."""
    t = min(1.0, max(0.0, tau))
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)


def minimum_jerk_velocity(tau: float) -> float:
    """Derivative of :func:`minimum_jerk_position` (units of ``1/tau``)."""
    t = min(1.0, max(0.0, tau))
    return 30.0 * t * t * (1.0 - 2.0 * t + t * t)  # 30 t^2 (1-t)^2


@dataclass(frozen=True, slots=True)
class PositionProfile:
    """A sampled 2-D trajectory plus its timing metadata."""

    ts_ms: tuple[float, ...]
    xs: tuple[float, ...]
    ys: tuple[float, ...]
    duration_ms: float
    distance: float

    @property
    def peak_speed(self) -> float:
        if self.duration_ms <= 0 or len(self.xs) < 2:
            return 0.0
        speeds = [
            math.dist((self.xs[i], self.ys[i]), (self.xs[i - 1], self.ys[i - 1]))
            / max(1e-6, (self.ts_ms[i] - self.ts_ms[i - 1]) / 1000.0)
            for i in range(1, len(self.xs))
        ]
        return max(speeds, default=0.0)

    def path_length(self) -> float:
        return sum(
            math.dist((self.xs[i], self.ys[i]), (self.xs[i - 1], self.ys[i - 1]))
            for i in range(1, len(self.xs))
        )


def asymmetric_warp(tau: float, skew: float) -> float:
    """Warp normalised time so peak velocity is reached before ``tau = 0.5``.

    ``skew < 1`` moves the velocity peak earlier (typical human behaviour,
    ~40 % of the movement) while preserving the ``0 -> 0`` and ``1 -> 1``
    mapping, so endpoint accuracy is untouched.
    """
    if skew <= 0:
        raise ValueError("skew must be positive")
    return float(tau**skew)


def solve_duration_for_peak_velocity(distance: float, peak_velocity: float) -> float:
    """Invert the minimum-jerk velocity law ``v_peak = 1.875 D / T``."""
    if peak_velocity <= 0:
        raise ValueError("peak_velocity must be positive")
    return 1000.0 * 1.875 * distance / peak_velocity


def plan_trajectory(
    start: tuple[float, float],
    end: tuple[float, float],
    duration_ms: float,
    *,
    sample_hz: float = 90.0,
    skew: float = 0.8,
    time_jitter_ms: float = 0.9,
    rng: object | None = None,
) -> PositionProfile:
    """Sample a minimum-jerk straight-line trajectory.

    Parameters
    ----------
    start, end:
        Coordinates in pixels (or any consistent unit).
    duration_ms:
        Movement time.  Very small values are floored at one sample interval.
    sample_hz:
        Nominal event rate.  Cheap mice report at 125 Hz, modern ones at
        1000 Hz; the OS coalesces to whatever the app polls, and human
        movement is well sampled at 60-125 Hz.
    skew:
        Time-warp exponent, see :func:`asymmetric_warp`.
    time_jitter_ms:
        Standard deviation of per-sample timestamp noise.  Perfectly regular
        sampling is itself a synthetic tell.
    rng:
        A ``random.Random``-compatible object; when omitted the jitter is
        disabled and sampling is exact.
    """
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    distance = math.hypot(dx, dy)
    period = 1000.0 / max(1.0, sample_hz)
    duration_ms = max(duration_ms, period)

    n = max(2, round(duration_ms / period) + 1)
    ts: list[float] = []
    xs: list[float] = []
    ys: list[float] = []
    for i in range(n):
        tau = i / (n - 1)
        warped = asymmetric_warp(tau, skew)
        frac = minimum_jerk_position(warped)
        t = tau * duration_ms
        if rng is not None and 0 < i < n - 1:
            t = max(ts[-1], min(duration_ms, t + rng.gauss(0.0, time_jitter_ms)))  # type: ignore[attr-defined]
        ts.append(t)
        xs.append(start[0] + dx * frac)
        ys.append(start[1] + dy * frac)

    ts[-1] = duration_ms  # never drift off the endpoint
    xs[-1], ys[-1] = end
    return PositionProfile(tuple(ts), tuple(xs), tuple(ys), duration_ms, distance)
