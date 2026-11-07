"""Telemetry ingestion, storage and statistical validation."""

from __future__ import annotations

from mimichost.telemetry.analyze import (
    FEATURE_WEIGHTS,
    score_plans,
    score_telemetry,
    verdict,
)
from mimichost.telemetry.baseline import (
    extract_run_features,
    extract_telemetry_features,
    load_plan,
    plan_to_telemetry,
    save_plan,
    synthetic_baseline_events,
)
from mimichost.telemetry.metrics import (
    Comparison,
    compare,
    ks_2samp,
    turing_score,
    wasserstein_1,
)
from mimichost.telemetry.normalize import normalise_record, parse_csv, parse_evtx, parse_jsonl
from mimichost.telemetry.store import TelemetryStore

__all__ = [
    "FEATURE_WEIGHTS",
    "Comparison",
    "TelemetryStore",
    "compare",
    "extract_run_features",
    "extract_telemetry_features",
    "ks_2samp",
    "load_plan",
    "normalise_record",
    "parse_csv",
    "parse_evtx",
    "parse_jsonl",
    "plan_to_telemetry",
    "save_plan",
    "score_plans",
    "score_telemetry",
    "synthetic_baseline_events",
    "turing_score",
    "verdict",
    "wasserstein_1",
]
