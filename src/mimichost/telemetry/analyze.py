"""Closed-loop scoring orchestration.

Takes a candidate run and a reference distribution and produces a
:class:`ScoreReport`.  The report is deliberately blunt: it names the worst
features, because a simulation that scores 92 overall but has a 40 on click
dwell is still trivially separable by a detector that looks at click dwell.

Weights reflect how much evidence each feature actually carries for a
detector.  Keystroke intervals and process inter-arrival are weighted highest
because they are the cheapest to extract from logs and the hardest to fake.
"""

from __future__ import annotations

from datetime import datetime, timezone

from mimichost.models import Comparison, RunPlan, ScoreReport, TelemetryEvent
from mimichost.telemetry.baseline import extract_run_features, extract_telemetry_features
from mimichost.telemetry.metrics import compare, turing_score

__all__ = ["FEATURE_WEIGHTS", "score_plans", "score_telemetry", "verdict"]

FEATURE_WEIGHTS: dict[str, float] = {
    "key_interval_ms": 2.2,
    "pointer_speed_px_s": 1.3,
    "click_dwell_ms": 1.1,
    "task_duration_s": 1.6,
    "app_dwell_s": 1.0,
    "process_interval_s": 1.8,
    "network_interval_s": 0.8,
    "processes_per_hour": 1.0,
    "distinct_processes": 0.6,
}

#: Minimum samples per feature before a comparison is considered meaningful.
MIN_SAMPLES = 8

#: Features that only exist in a telemetry-level comparison.
_TELEMETRY_ONLY = {"process_interval_s", "network_interval_s", "processes_per_hour",
                   "distinct_processes"}


def _common_features(
    reference: dict[str, list[float]],
    candidate: dict[str, list[float]],
) -> list[Comparison]:
    out: list[Comparison] = []
    for name in reference:
        ref = reference[name]
        cand = candidate.get(name, [])
        if len(ref) < MIN_SAMPLES or len(cand) < MIN_SAMPLES:
            continue
        out.append(compare(name, ref, cand))
    return out


def score_plans(
    candidate: RunPlan,
    reference: RunPlan,
    *,
    baseline_source: str = "reference-persona",
    desktop: tuple[int, int] = (1920, 1080),
) -> ScoreReport:
    """Compare two input timelines feature by feature."""
    ref_feats = extract_run_features(reference, desktop)
    cand_feats = extract_run_features(candidate, desktop)
    comparisons = _common_features(ref_feats, cand_feats)
    score = turing_score(comparisons, weights=FEATURE_WEIGHTS)
    notes = _notes(comparisons, ref_feats, cand_feats)
    return ScoreReport(
        run_id=candidate.run_id,
        generated_at=datetime.now(timezone.utc),
        baseline_source=baseline_source,
        comparisons=tuple(comparisons),
        turing_score=score,
        notes=tuple(notes),
    )


def score_telemetry(
    candidate: list[TelemetryEvent],
    reference: list[TelemetryEvent],
    *,
    run_id: str,
    baseline_source: str = "reference-corpus",
) -> ScoreReport:
    """Compare two event-log corpora on process/network timing features."""
    ref_feats = extract_telemetry_features(reference)
    cand_feats = extract_telemetry_features(candidate)
    comparisons = _common_features(ref_feats, cand_feats)
    weights = {k: v for k, v in FEATURE_WEIGHTS.items()}
    score = turing_score(comparisons, weights=weights)
    notes = _notes(comparisons, ref_feats, cand_feats)
    return ScoreReport(
        run_id=run_id,
        generated_at=datetime.now(timezone.utc),
        baseline_source=baseline_source,
        comparisons=tuple(comparisons),
        turing_score=score,
        notes=tuple(notes),
    )


def verdict(score: float) -> str:
    if score >= 85:
        return "indistinguishable at this feature set"
    if score >= 70:
        return "plausible; individual features remain detectable"
    if score >= 55:
        return "suspicious; multiple distributions diverge"
    return "detectable; cadence does not resemble the reference"


def _notes(
    comparisons: list[Comparison],
    reference: dict[str, list[float]],
    candidate: dict[str, list[float]],
) -> list[str]:
    notes: list[str] = []
    if not comparisons:
        notes.append(f"no comparable features: need at least {MIN_SAMPLES} samples per feature")
        return notes
    for name, xs in candidate.items():
        if name in reference and len(xs) < MIN_SAMPLES:
            notes.append(f"{name}: only {len(xs)} samples, excluded from the score")
    worst = sorted(comparisons, key=lambda c: c.ks_pvalue)[:3]
    for c in worst:
        direction = "slower" if c.median_candidate > c.median_reference else "faster"
        notes.append(
            f"{c.feature}: KS={c.ks_statistic:.3f} (p={c.ks_pvalue:.4f}), "
            f"candidate median {c.median_candidate:g} vs reference {c.median_reference:g} ({direction})"
        )
    missing = [k for k in reference if k not in candidate]
    if missing:
        notes.append(f"features missing from candidate: {', '.join(sorted(missing))}")
    return notes
