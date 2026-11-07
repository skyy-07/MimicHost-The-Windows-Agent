"""Distribution comparison primitives (no SciPy dependency).

Two-sample Kolmogorov-Smirnov
-----------------------------
The statistic is the supremum distance between empirical CDFs.  The p-value
uses the asymptotic Kolmogorov distribution with the Stephens small-sample
correction, which matches SciPy to within ~1e-3 for the sample sizes this
project deals with (hundreds to tens of thousands).

Wasserstein-1
-------------
For one-dimensional empirical distributions the exact distance is the area
between the two ECDFs, which is what :func:`wasserstein_1` integrates.  It is
reported both raw and scaled by the pooled inter-quartile range so features
with different units are comparable.

Why both
--------
KS is sensitive to *shape* anywhere in the distribution but ignores magnitude;
Wasserstein is sensitive to magnitude but forgiving of tiny local wiggles.
A synthetic trace that passes both is genuinely hard to separate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mimichost.models import Comparison

__all__ = [
    "Comparison",
    "compare",
    "kolmogorov_sf",
    "ks_2samp",
    "pooled_iqr",
    "scale_estimate",
    "turing_score",
    "wasserstein_1",
]


_FloatArray = NDArray[np.float64]


def _as_array(xs: list[float] | _FloatArray) -> _FloatArray:
    arr = np.asarray(xs, dtype=float)
    arr = arr[np.isfinite(arr)]
    return np.sort(arr)


def kolmogorov_sf(lam: float) -> float:
    """Survival function of the Kolmogorov distribution ``P(K > lam)``."""
    if lam <= 0:
        return 1.0
    if lam < 0.2:
        return 1.0
    total = 0.0
    for k in range(1, 201):
        term = 2.0 * (-1.0) ** (k - 1) * math.exp(-2.0 * k * k * lam * lam)
        total += term
        if abs(term) < 1e-13:
            break
    return min(1.0, max(0.0, total))


def ks_2samp(a: list[float] | _FloatArray, b: list[float] | _FloatArray) -> tuple[float, float]:
    """Return ``(statistic, p_value)`` for the two-sample KS test."""
    x = _as_array(a)
    y = _as_array(b)
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return 1.0, 0.0
    grid = np.concatenate([x, y])
    cdf_x = np.searchsorted(x, grid, side="right") / n
    cdf_y = np.searchsorted(y, grid, side="right") / m
    d = float(np.max(np.abs(cdf_x - cdf_y)))
    en = math.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d
    return d, kolmogorov_sf(lam)


def wasserstein_1(a: list[float] | _FloatArray, b: list[float] | _FloatArray) -> float:
    """Exact 1-D Wasserstein-1 distance between empirical distributions.

    The ECDF is a step function, so the integral of ``|F_a - F_b|`` is a sum
    of rectangles: evaluate both ECDFs at the *left* edge of every interval
    between consecutive observations and multiply by the interval width.
    Integrating with the trapezoid rule instead halves every jump and is the
    classic way to get this metric wrong.
    """
    x = _as_array(a)
    y = _as_array(b)
    if len(x) == 0 or len(y) == 0:
        return float("inf")
    grid = np.unique(np.concatenate([x, y]))
    if grid.size < 2:
        return 0.0
    left_edges = grid[:-1]
    widths = np.diff(grid)
    cdf_x = np.searchsorted(x, left_edges, side="right") / len(x)
    cdf_y = np.searchsorted(y, left_edges, side="right") / len(y)
    return float(np.sum(np.abs(cdf_x - cdf_y) * widths))


def pooled_iqr(a: _FloatArray, b: _FloatArray) -> float:
    """Inter-quartile range of the pooled sample, floored to avoid /0."""
    pooled = np.concatenate([a, b])
    if pooled.size < 4:
        return max(1e-9, float(np.ptp(pooled)))
    q1, q3 = np.percentile(pooled, [25, 75])
    iqr = float(q3 - q1)
    if iqr <= 1e-9:
        iqr = float(np.std(pooled)) or 1e-9
    return max(iqr, 1e-9)


def scale_estimate(a: _FloatArray, b: _FloatArray) -> float:
    """Within-group spread used to standardise the distance.

    Pooling two separated samples inflates the IQR and makes a large shift
    look small.  Averaging the two groups' own IQRs keeps the scale stable
    whether the distributions overlap or not.
    """
    def _iqr(xs: _FloatArray) -> float:
        if xs.size < 4:
            return float(np.ptp(xs)) if xs.size else 0.0
        q1, q3 = np.percentile(xs, [25, 75])
        return float(q3 - q1)

    scale = 0.5 * (_iqr(a) + _iqr(b))
    if scale <= 1e-9:
        scale = float(np.std(np.concatenate([a, b])))
    return max(scale, 1e-9)


@dataclass(frozen=True, slots=True)
class _Stats:
    n: int
    median: float


def _stats(x: _FloatArray) -> _Stats:
    return _Stats(len(x), float(np.median(x)) if len(x) else float("nan"))


def compare(
    feature: str,
    reference: list[float] | _FloatArray,
    candidate: list[float] | _FloatArray,
) -> Comparison:
    """Compare a candidate distribution against a reference (human) one."""
    ref = _as_array(reference)
    cand = _as_array(candidate)
    if len(ref) < 2 or len(cand) < 2:
        return Comparison(
            feature=feature,
            n_reference=len(ref),
            n_candidate=len(cand),
            ks_statistic=1.0,
            ks_pvalue=0.0,
            wasserstein=float("inf"),
            median_reference=_stats(ref).median,
            median_candidate=_stats(cand).median,
            wasserstein_scaled=float("inf"),
        )
    d, p = ks_2samp(ref, cand)
    w = wasserstein_1(ref, cand)
    scale = scale_estimate(ref, cand)
    return Comparison(
        feature=feature,
        n_reference=len(ref),
        n_candidate=len(cand),
        ks_statistic=round(d, 6),
        ks_pvalue=round(p, 6),
        wasserstein=round(w, 6),
        median_reference=round(_stats(ref).median, 6),
        median_candidate=round(_stats(cand).median, 6),
        wasserstein_scaled=round(w / scale, 6),
    )


def _feature_score(c: Comparison) -> float:
    """Map a comparison onto 0-100, higher = more human-like.

    Shape and magnitude both matter: a distribution can have the right median
    and the wrong tail, which is the failure mode that actually gets caught.
    """
    if not math.isfinite(c.wasserstein_scaled):
        return 0.0
    # Magnitude decays exponentially with the standardised distance; a
    # statistically significant KS result additionally halves the score.
    # Both are needed: a distribution can be shifted (large W) yet still pass
    # KS on small samples, or pass W yet fail KS on shape alone.
    magnitude = math.exp(-1.0 * min(6.0, c.wasserstein_scaled))
    significance = 0.5 + 0.5 * min(1.0, c.ks_pvalue / 0.05)
    return 100.0 * magnitude * significance


def turing_score(
    comparisons: list[Comparison],
    *,
    weights: dict[str, float] | None = None,
    reliability_floor: int = 30,
) -> float:
    """Weighted mean of per-feature scores.

    Samples are weighted by ``sqrt(min(n_ref, n_cand) / floor)`` so a feature
    measured on ten observations cannot dominate one measured on ten
    thousand.  Ignoring this is how divergence reports end up swinging ten
    points between identical runs.
    """
    if not comparisons:
        return 0.0
    weights = weights or {}
    num = 0.0
    den = 0.0
    for c in comparisons:
        n = min(c.n_reference, c.n_candidate)
        reliability = min(1.0, math.sqrt(max(1, n) / reliability_floor))
        w = weights.get(c.feature, 1.0) * reliability
        num += w * _feature_score(c)
        den += w
    return round(num / den, 2) if den else 0.0
