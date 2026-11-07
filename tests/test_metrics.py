"""Kolmogorov-Smirnov and Wasserstein primitives."""

from __future__ import annotations

import math
import random

import pytest

from mimichost.telemetry.metrics import (
    compare,
    kolmogorov_sf,
    ks_2samp,
    pooled_iqr,
    turing_score,
    wasserstein_1,
)


class TestKolmogorov:
    def test_identical_samples_have_zero_statistic(self) -> None:
        xs = [random.Random(1).gauss(0, 1) for _ in range(200)]
        d, p = ks_2samp(xs, xs)
        assert d == pytest.approx(0.0)
        assert p == pytest.approx(1.0, abs=1e-6)

    def test_disjoint_samples_have_max_statistic(self) -> None:
        d, p = ks_2samp([0.0] * 50, [10.0] * 50)
        assert d == pytest.approx(1.0)
        assert p < 1e-9

    def test_statistic_is_symmetric(self) -> None:
        a = list(range(100))
        b = [x + 2 for x in range(100)]
        assert ks_2samp(a, b)[0] == pytest.approx(ks_2samp(b, a)[0])

    def test_same_distribution_is_not_rejected(self) -> None:
        rng = random.Random(4)
        a = [rng.gauss(0, 1) for _ in range(500)]
        b = [rng.gauss(0, 1) for _ in range(500)]
        _, p = ks_2samp(a, b)
        assert p > 0.01

    def test_survival_function_bounds(self) -> None:
        assert kolmogorov_sf(0.0) == 1.0
        assert 0.0 <= kolmogorov_sf(1.0) <= 1.0
        assert kolmogorov_sf(10.0) < 1e-10

    def test_empty_returns_degenerate(self) -> None:
        assert ks_2samp([], [1, 2, 3]) == (1.0, 0.0)


class TestWasserstein:
    def test_known_shift(self) -> None:
        assert wasserstein_1([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]) == pytest.approx(1.0)

    def test_zero_for_identical(self) -> None:
        xs = [1.0, 2.0, 3.0, 4.0]
        assert wasserstein_1(xs, xs) == pytest.approx(0.0)

    def test_unequal_sample_sizes(self) -> None:
        a = [0.0] * 10
        b = [2.0] * 1000
        assert wasserstein_1(a, b) == pytest.approx(2.0, abs=1e-9)

    def test_scaling_behaviour(self) -> None:
        base = polyline(0.0, 1.0)
        shifted = [x + 3.0 for x in base]
        assert wasserstein_1(base, shifted) == pytest.approx(3.0, rel=1e-6)

    def test_pooled_iqr_positive(self) -> None:
        assert pooled_iqr(
            __import__("numpy").array([1.0, 2.0, 3.0]), __import__("numpy").array([1.0, 2.0, 3.0])
        ) > 0


class TestComparison:
    def test_comparison_fields(self) -> None:
        rng = random.Random(9)
        ref = [rng.expovariate(1 / 200.0) for _ in range(1000)]
        cand = [rng.expovariate(1 / 210.0) for _ in range(1000)]
        result = compare("key_interval_ms", ref, cand)
        assert 0 <= result.ks_statistic <= 1
        assert 0 <= result.ks_pvalue <= 1
        assert result.wasserstein > 0
        assert result.n_reference == 1000
        assert result.indistinguishable in (True, False)

    def test_identical_distributions_score_high(self) -> None:
        rng = random.Random(10)
        xs = [rng.gauss(200, 40) for _ in range(2000)]
        report = compare("x", xs, xs)
        assert turing_score([report]) > 95

    def test_shifted_distributions_score_low(self) -> None:
        rng = random.Random(10)
        a = [rng.gauss(200, 40) for _ in range(2000)]
        b = [rng.gauss(600, 40) for _ in range(2000)]
        assert turing_score([compare("x", a, b)]) < 5

    def test_reliability_weighting(self) -> None:
        rng = random.Random(2)
        big_identical = compare("big", [rng.gauss(0, 1) for _ in range(5000)],
                                [rng.gauss(0, 1) for _ in range(5000)])
        tiny_shifted = compare("tiny", [0.0, 1.0, 2.0], [100.0, 101.0, 102.0])
        combined = turing_score([big_identical, tiny_shifted])
        assert combined > 50, "a 3-sample feature must not dominate the score"


class TestEdgeCases:
    def test_single_sample_comparison(self) -> None:
        result = compare("x", [1.0], [2.0])
        assert result.ks_pvalue == 0.0
        assert math.isinf(result.wasserstein)

    def test_nan_values_are_dropped(self) -> None:
        d, _ = ks_2samp([1.0, float("nan"), 3.0], [1.0, 3.0])
        assert d == pytest.approx(0.0)


def polyline(lo: float, hi: float, n: int = 100) -> list[float]:
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)]
