"""Neuromotor kinematics: trajectory shape, timing and convergence."""

from __future__ import annotations

import itertools
import math
import random

import pytest

from mimichost.kinematics.minjerk import (
    minimum_jerk_position,
    minimum_jerk_velocity,
    plan_trajectory,
    solve_duration_for_peak_velocity,
)
from mimichost.kinematics.tremor import PinkNoise, TremorModel
from mimichost.kinematics.windmouse import windmouse_path


class TestMinimumJerk:
    def test_endpoints_are_exact(self) -> None:
        assert minimum_jerk_position(0.0) == pytest.approx(0.0)
        assert minimum_jerk_position(1.0) == pytest.approx(1.0)

    def test_position_is_monotonic(self) -> None:
        samples = [minimum_jerk_position(i / 200) for i in range(201)]
        assert all(b >= a for a, b in itertools.pairwise(samples))

    def test_velocity_peaks_at_half_time(self) -> None:
        peak = max(
            ((minimum_jerk_velocity(i / 1000), i / 1000) for i in range(1001)),
        )
        assert peak[1] == pytest.approx(0.5, abs=0.01)
        assert peak[0] == pytest.approx(1.875, abs=0.01)

    def test_symmetric_velocity_profile(self) -> None:
        for tau in (0.1, 0.2, 0.3, 0.4):
            assert minimum_jerk_velocity(tau) == pytest.approx(minimum_jerk_velocity(1 - tau), abs=1e-9)

    def test_peak_velocity_inverse(self) -> None:
        duration = solve_duration_for_peak_velocity(400.0, 1000.0)
        assert duration == pytest.approx(750.0)

    def test_trajectory_lands_on_target(self) -> None:
        profile = plan_trajectory((10, 20), (410, 620), 500.0, rng=random.Random(1))
        assert (profile.xs[-1], profile.ys[-1]) == pytest.approx((410.0, 620.0))
        assert profile.ts_ms[-1] == pytest.approx(500.0)
        assert profile.duration_ms == 500.0

    def test_sample_rate(self) -> None:
        profile = plan_trajectory((0, 0), (100, 0), 400.0, sample_hz=100.0)
        assert 35 <= len(profile.xs) <= 45

    def test_asymmetry_moves_peak_earlier(self) -> None:
        profile = plan_trajectory((0, 0), (1000, 0), 600.0, skew=0.7, sample_hz=240.0)
        speeds = [
            (profile.xs[i] - profile.xs[i - 1]) / (profile.ts_ms[i] - profile.ts_ms[i - 1])
            for i in range(1, len(profile.xs))
        ]
        peak_index = speeds.index(max(speeds))
        assert peak_index / len(speeds) < 0.5

    def test_path_is_nearly_straight(self) -> None:
        profile = plan_trajectory((0, 0), (300, 400), 500.0)
        assert profile.path_length() == pytest.approx(500.0, rel=1e-6)


class TestWindMouse:
    def test_converges_to_target(self) -> None:
        path = list(windmouse_path((0, 0), (200, 120), _params(), random.Random(3)))
        assert path[-1] == (200, 120)
        assert math.dist(path[-1], (200, 120)) == 0.0

    def test_does_not_stall(self) -> None:
        path = list(windmouse_path((0, 0), (5, 0), _params(), random.Random(3)))
        assert len(path) < 2000

    def test_path_is_curved_but_bounded(self) -> None:
        path = list(windmouse_path((0, 0), (600, 0), _params(), random.Random(11)))
        max_deviation = max(abs(y) for _, y in path)
        assert 0 < max_deviation < 80

    def test_deterministic(self) -> None:
        a = list(windmouse_path((0, 0), (100, 100), _params(), random.Random(5)))
        b = list(windmouse_path((0, 0), (100, 100), _params(), random.Random(5)))
        assert a == b


class TestTremor:
    def test_amplitude_is_bounded(self) -> None:
        model = TremorModel(0.6, 9.5, random.Random(2))
        offsets = [model.offset(t) for t in range(0, 1000, 8)]
        assert max(abs(dy) for _, dy in offsets) < 3.0

    def test_fatigue_increases_amplitude(self) -> None:
        rested = TremorModel(0.6, 9.5, random.Random(4))
        tired = TremorModel(0.6, 9.5, random.Random(4))
        a = sum(abs(rested.offset(t, 0.0)[1]) for t in range(0, 2000, 4))
        b = sum(abs(tired.offset(t, 1.0)[1]) for t in range(0, 2000, 4))
        assert b > a

    def test_pink_noise_mean_near_zero(self) -> None:
        noise = PinkNoise(random.Random(7))
        samples = [noise.next() for _ in range(20_000)]
        assert abs(sum(samples) / len(samples)) < 0.15


def _params():
    from mimichost.kinematics.windmouse import WindMouseParams

    return WindMouseParams()
