"""WindMouse: gravity/wind cursor kinematics with distance-scaled correction.

Adapted from the widely published *WindMouse* algorithm (BenLand100), which
models the hand as a point mass pulled by a spring toward the target
("gravity") while buffeted by a decaying random force field ("wind").  Close
to the target the wind term is damped so the final approach converges.

This module is pure and deterministic given an RNG, which makes it suitable
for regression tests and for headless replay.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

__all__ = ["WindMouseParams", "windmouse_path"]

_SQRT3 = math.sqrt(3.0)
_SQRT5 = math.sqrt(5.0)


@dataclass(frozen=True, slots=True)
class WindMouseParams:
    """Tuning knobs.  Defaults are the canonical human-ish values."""

    gravity: float = 9.0
    wind: float = 3.0
    max_step: float = 15.0
    #: Distance below which wind is damped and the step size shrinks.
    target_area: float = 12.0
    #: Hard stop radius; below this the loop terminates.
    stop_radius: float = 1.0
    max_iterations: int = 2000


def windmouse_path(
    start: tuple[float, float],
    end: tuple[float, float],
    params: WindMouseParams,
    rng: object,
) -> Iterator[tuple[float, float]]:
    """Yield intermediate positions from ``start`` toward ``end``.

    The generator never yields the start point; the final point is the target.
    """
    p = params
    cur_x, cur_y = start
    vel_x = vel_y = 0.0
    wind_x = wind_y = 0.0
    max_step = p.max_step

    for _ in range(p.max_iterations):
        dist = math.hypot(end[0] - cur_x, end[1] - cur_y)
        if dist <= p.stop_radius:
            break

        wind_mag = min(p.wind, dist)

        if dist >= p.target_area:
            wind_x = wind_x / _SQRT3 + (2.0 * rng.random() - 1.0) * wind_mag / _SQRT5  # type: ignore[attr-defined]
            wind_y = wind_y / _SQRT3 + (2.0 * rng.random() - 1.0) * wind_mag / _SQRT5  # type: ignore[attr-defined]
        else:
            wind_x /= _SQRT3
            wind_y /= _SQRT3
            if max_step < 3.0:
                max_step = rng.random() * 3.0 + 3.0  # type: ignore[attr-defined]
            else:
                max_step /= _SQRT5

        vel_x += wind_x + p.gravity * (end[0] - cur_x) / dist
        vel_y += wind_y + p.gravity * (end[1] - cur_y) / dist

        speed = math.hypot(vel_x, vel_y)
        if speed > max_step:
            vel_x = (vel_x / speed) * max_step
            vel_y = (vel_y / speed) * max_step

        cur_x += vel_x
        cur_y += vel_y
        yield (cur_x, cur_y)

    yield end


def windmouse_params_for_distance(distance: float) -> WindMouseParams:
    """Scale the physics so short hops do not wander and long sweeps do.

    Long movements get higher gravity (faster commitment) and a larger target
    area; short ones get damped wind so the cursor does not oscillate.
    """
    if distance < 40:
        return WindMouseParams(gravity=6.0, wind=1.2, max_step=6.0, target_area=6.0)
    if distance < 250:
        return WindMouseParams()
    if distance < 900:
        return WindMouseParams(gravity=11.0, wind=3.6, max_step=18.0, target_area=16.0)
    return WindMouseParams(gravity=14.0, wind=4.2, max_step=22.0, target_area=22.0)
