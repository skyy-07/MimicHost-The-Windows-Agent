"""Persona calibration: fit behavioural parameters from aggregate features.

Maps extracted numeric telemetry onto :class:`mimichost.persona.profile.PersonaProfile`,
which materialises directly into :class:`mimichost.models.Persona` and feeds
:class:`mimichost.kinematics.KeyboardModel` (intercept and sigma),
:class:`mimichost.kinematics.PointerModel` (Fitts coefficients, click dwell,
overshoot rate), and :class:`mimichost.kinematics.TremorModel` (amplitude and
frequency).

Every mapped parameter has explicit bounds, a minimum sample requirement, a
fallback default, confidence scoring, and structured fit diagnostics.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from mimichost.kinematics.keyboard import KeyboardModel
from mimichost.models import (
    DEFAULT_APP_BY_KIND,
    DEFAULT_APPS,
    AppKind,
    Chronotype,
    Persona,
    Role,
    RunPlan,
    Seniority,
    TelemetryEvent,
    clamp,
)
from mimichost.persona.extract import (
    DigraphSample,
    ExtractedFeatures,
    FittsPoint,
    extract_features,
    extract_plan_features,
    extract_telemetry_features_for_fit,
)
from mimichost.persona.profile import (
    CALIBRATION_BOUNDS,
    FALLBACK_DEFAULTS,
    POLICY_REFERENCE,
    SCHEMA_VERSION,
    AppUsageFit,
    ConsentRecord,
    ConsentRequiredError,
    FeatureSummary,
    FitDiagnostic,
    KinematicParameters,
    PersonaProfile,
    Provenance,
    TemporalSummary,
    TrafficSummary,
    anonymise_source_id,
)
from mimichost.telemetry.metrics import ks_2samp
from mimichost.telemetry.normalize import parse_csv, parse_evtx, parse_jsonl

__all__ = [
    "MIN_SAMPLES",
    "fit_persona",
    "fit_persona_from_features",
    "fit_persona_from_paths",
]

logger = logging.getLogger("mimichost.persona.calibrate")

#: Minimum sample count per fitted component before replacing fallback defaults.
MIN_SAMPLES: dict[str, float] = {
    "keyboard": 25,
    "typo": 40,
    "click_dwell": 8,
    "fitts": 10,
    "overshoot": 10,
    "tremor": 3,
    "app_dwell": 3,
    "distraction_hours": 0.5,  # hours
    "attention_span": 3,
    "active_hours_span": 4.0,  # hours
    "circadian_active_bins": 3,  # distinct non-empty hour bins
}

_FloatArray = NDArray[np.float64]


# --------------------------------------------------------------------------- #
# Consent & robust helpers
# --------------------------------------------------------------------------- #


def _validate_consent(
    consent_ref: str | None,
    acknowledge_consent: bool,
) -> ConsentRecord:
    if not consent_ref or not consent_ref.strip():
        raise ConsentRequiredError(
            "Persona calibration requires a non-empty consent_ref "
            f"(see {POLICY_REFERENCE})."
        )
    if not acknowledge_consent:
        raise ConsentRequiredError(
            "Persona calibration requires acknowledge_consent=True to confirm "
            f"authorised, consented telemetry (see {POLICY_REFERENCE})."
        )
    try:
        return ConsentRecord(
            consent_ref=consent_ref,
            acknowledged_responsible_use=acknowledge_consent,
            recorded_at=datetime.now(timezone.utc),
        )
    except ValueError as exc:
        raise ConsentRequiredError(str(exc)) from exc


def _finite_array(values: Sequence[float]) -> tuple[_FloatArray, int]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr, 0
    mask = np.isfinite(arr)
    dropped = int(arr.size - int(np.sum(mask)))
    return arr[mask], dropped


def _trim_mad(arr: _FloatArray, *, z: float = 3.5) -> tuple[_FloatArray, int]:
    """Robustly trim extreme outliers using median absolute deviation."""
    if arr.size < 8:
        return arr, 0
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad
    if scale <= 1e-9:
        return arr, 0
    mask = np.abs(arr - med) <= z * scale
    kept = arr[mask]
    if kept.size < max(4, arr.size // 2):
        # Never discard the majority of a legitimately skewed distribution.
        return arr, 0
    return kept, int(arr.size - kept.size)


def _sample_confidence(n: int, floor: float, gof: float = 1.0) -> float:
    if n <= 0:
        return 0.0
    size_term = min(1.0, math.sqrt(n / max(1.0, floor)))
    return round(clamp(size_term * clamp(gof, 0.25, 1.0), 0.0, 1.0), 3)


def _summarise_feature(
    name: str,
    values: Sequence[float],
    *,
    dropped: int = 0,
    source_kind: Literal["observed", "projected", "proxy", "unavailable"] = "observed",
) -> FeatureSummary:
    clean, non_finite = _finite_array(values)
    total_dropped = dropped + non_finite
    if clean.size == 0:
        return FeatureSummary(
            feature=name,
            n=0,
            dropped=total_dropped,
            source_kind="unavailable",
        )
    q05, q25, q50, q75, q95 = (float(x) for x in np.percentile(clean, [5, 25, 50, 75, 95]))
    return FeatureSummary(
        feature=name,
        n=int(clean.size),
        dropped=total_dropped,
        mean=round(float(np.mean(clean)), 4),
        median=round(q50, 4),
        std=round(float(np.std(clean)), 4),
        p05=round(q05, 4),
        p25=round(q25, 4),
        p75=round(q75, 4),
        p95=round(q95, 4),
        source_kind=source_kind,
    )


def _format_hhmm(minutes_from_midnight: float) -> str:
    total = round(clamp(minutes_from_midnight, 0.0, 23 * 60 + 59))
    return f"{total // 60:02d}:{total % 60:02d}"


def _golden_section_min(
    fn: Any,
    lo: float,
    hi: float,
    *,
    iters: int = 40,
) -> float:
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = float(fn(c))
    fd = float(fn(d))
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = float(fn(c))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = float(fn(d))
    return 0.5 * (a + b)


def _wpm_from_mu0_sigma(mu0: float, sigma: float) -> float:
    """Invert ``KeyboardModel._calibrate`` using the exact reference corpus."""
    dummy = Persona(
        persona_id="calib-ref",
        display_name="Ref",
        digraph_sigma=clamp(sigma, 0.06, 0.95),
    )
    kb = KeyboardModel(dummy, rng=object())
    mean_ms = kb._mean_interval(mu0)
    if mean_ms <= 0.0 or not math.isfinite(mean_ms):
        return float(FALLBACK_DEFAULTS["baseline_wpm"])
    return 60_000.0 / (mean_ms * 5.0)


def _mu0_from_wpm_sigma(wpm: float, sigma: float) -> float:
    target_ms = 60_000.0 / (clamp(wpm, 15.0, 170.0) * 5.0)
    dummy = Persona(
        persona_id="calib-ref",
        display_name="Ref",
        baseline_wpm=clamp(wpm, 15.0, 170.0),
        digraph_sigma=clamp(sigma, 0.06, 0.95),
    )
    kb = KeyboardModel(dummy, rng=object())
    return float(kb._calibrate(target_ms))


# --------------------------------------------------------------------------- #
# Component fitters
# --------------------------------------------------------------------------- #


def _fit_keyboard(
    digraphs: Sequence[DigraphSample],
    raw_intervals: Sequence[float],
    dropped_prior: int,
    warnings: list[str],
) -> tuple[float, float, float, dict[str, FitDiagnostic]]:
    """Fit ``(keyboard_intercept_ms, digraph_sigma, baseline_wpm)`` via profile MLE."""
    min_n = MIN_SAMPLES["keyboard"]
    mu0_bounds = CALIBRATION_BOUNDS["keyboard_intercept_ms"]
    sigma_bounds = CALIBRATION_BOUNDS["digraph_sigma"]
    wpm_bounds = CALIBRATION_BOUNDS["baseline_wpm"]

    mu0_fb = float(FALLBACK_DEFAULTS["keyboard_intercept_ms"])
    sigma_fb = float(FALLBACK_DEFAULTS["digraph_sigma"])
    wpm_fb = float(FALLBACK_DEFAULTS["baseline_wpm"])

    def fallback_diags(n: int, dropped: int, reason: str) -> tuple[float, float, float, dict[str, FitDiagnostic]]:
        msg = f"keyboard parameters fell back to defaults ({reason}; n={n})"
        logger.warning(msg)
        warnings.append(msg)
        return (
            mu0_fb,
            sigma_fb,
            wpm_fb,
            {
                "keyboard_intercept_ms": FitDiagnostic(
                    parameter="keyboard_intercept_ms",
                    value=mu0_fb,
                    method="fallback",
                    sample_count=n,
                    dropped_count=dropped,
                    used_fallback=True,
                    fallback_reason=reason,
                    bounds=(mu0_bounds.low, mu0_bounds.high),
                    confidence=0.0,
                ),
                "digraph_sigma": FitDiagnostic(
                    parameter="digraph_sigma",
                    value=sigma_fb,
                    method="fallback",
                    sample_count=n,
                    dropped_count=dropped,
                    used_fallback=True,
                    fallback_reason=reason,
                    bounds=(sigma_bounds.low, sigma_bounds.high),
                    confidence=0.0,
                ),
                "baseline_wpm": FitDiagnostic(
                    parameter="baseline_wpm",
                    value=wpm_fb,
                    method="fallback",
                    sample_count=n,
                    dropped_count=dropped,
                    used_fallback=True,
                    fallback_reason=reason,
                    bounds=(wpm_bounds.low, wpm_bounds.high),
                    confidence=0.0,
                ),
            },
        )

    # Prefer layout-adjusted digraph samples (allows exact MLE inversion of KeyboardModel).
    if digraphs:
        extras_list: list[float] = []
        ys_list: list[float] = []
        dropped = dropped_prior
        for s in digraphs:
            if not (math.isfinite(s.extra_ms) and math.isfinite(s.pause_ms) and math.isfinite(s.interval_ms)):
                dropped += 1
                continue
            y = s.interval_ms - s.pause_ms
            if y < 18.0 or y > 2400.0:
                dropped += 1
                continue
            extras_list.append(max(0.0, s.extra_ms))
            ys_list.append(y)

        if len(ys_list) < min_n:
            return fallback_diags(len(ys_list), dropped, "insufficient_samples")

        extras = np.asarray(extras_list, dtype=np.float64)
        ys = np.asarray(ys_list, dtype=np.float64)
        log_y = np.log(ys)

        # Robust initial trim in log space so the ~1.2% hesitation tail doesn't bias MLE.
        med_log = float(np.median(log_y))
        mad_log = 1.4826 * float(np.median(np.abs(log_y - med_log)))
        if mad_log > 1e-6:
            keep = (log_y >= med_log - 3.0 * mad_log) & (log_y <= med_log + 2.5 * mad_log)
            if int(np.sum(keep)) >= min_n:
                dropped += int(ys.size - int(np.sum(keep)))
                extras = extras[keep]
                ys = ys[keep]
                log_y = log_y[keep]

        def obj(mu0: float) -> float:
            pred = np.log(np.maximum(18.0, mu0 + extras))
            diff = log_y - pred
            return float(np.mean(diff * diff))

        raw_mu0 = _golden_section_min(obj, mu0_bounds.low, mu0_bounds.high)
        pred_log = np.log(np.maximum(18.0, raw_mu0 + extras))
        residuals = log_y - pred_log
        mse = float(np.mean(residuals * residuals))

        # Second-pass trim on model residuals to isolate core motor distribution.
        res_scale = 1.4826 * float(np.median(np.abs(residuals - np.median(residuals))))
        if res_scale > 1e-6:
            res_keep = np.abs(residuals) <= 2.6 * res_scale
            if int(np.sum(res_keep)) >= min_n and int(np.sum(res_keep)) < ys.size:
                dropped += int(ys.size - int(np.sum(res_keep)))
                extras = extras[res_keep]
                ys = ys[res_keep]
                log_y = log_y[res_keep]
                raw_mu0 = _golden_section_min(obj, mu0_bounds.low, mu0_bounds.high)
                pred_log = np.log(np.maximum(18.0, raw_mu0 + extras))
                residuals = log_y - pred_log
                mse = float(np.mean(residuals * residuals))

        n = int(ys.size)
        raw_sigma = math.sqrt(max(1e-8, mse * n / max(1, n - 1)))
        mu0, mu0_clamped = mu0_bounds.clamp(raw_mu0)
        sigma, sigma_clamped = sigma_bounds.clamp(raw_sigma)
        raw_wpm = _wpm_from_mu0_sigma(mu0, sigma)
        wpm, wpm_clamped = wpm_bounds.clamp(raw_wpm)

        # Standard error & 95% CI in log space (delta method for mu0).
        se_log_mu = raw_sigma / math.sqrt(max(1, n))
        mu0_ci = (
            round(mu0_bounds.clamp(mu0 * math.exp(-1.96 * se_log_mu))[0], 3),
            round(mu0_bounds.clamp(mu0 * math.exp(1.96 * se_log_mu))[0], 3),
        )
        se_sigma = raw_sigma / math.sqrt(max(1, 2 * (n - 1)))
        sigma_ci = (
            round(sigma_bounds.clamp(sigma - 1.96 * se_sigma)[0], 4),
            round(sigma_bounds.clamp(sigma + 1.96 * se_sigma)[0], 4),
        )
        wpm_lo = wpm_bounds.clamp(_wpm_from_mu0_sigma(mu0_ci[1], sigma))[0]
        wpm_hi = wpm_bounds.clamp(_wpm_from_mu0_sigma(mu0_ci[0], sigma))[0]
        wpm_ci = (round(min(wpm_lo, wpm_hi), 2), round(max(wpm_lo, wpm_hi), 2))

        # Check residual normality against N(0, sigma) via KS on standardised residuals.
        rng = np.random.default_rng(0)
        normal_ref = rng.normal(0.0, max(1e-6, raw_sigma), size=min(2000, max(200, n)))
        ks_d, ks_p = ks_2samp(residuals, normal_ref)
        gof = {"residual_ks": round(ks_d, 4), "residual_ks_pvalue": round(ks_p, 4), "residual_rmse": round(math.sqrt(mse), 4)}
        conf = _sample_confidence(n, 200, gof=0.5 + 0.5 * min(1.0, ks_p / 0.05))
        if mu0_clamped or sigma_clamped or wpm_clamped:
            warnings.append("keyboard parameter(s) clamped to calibration bounds")

        return (
            round(mu0, 3),
            round(sigma, 4),
            round(wpm, 2),
            {
                "keyboard_intercept_ms": FitDiagnostic(
                    parameter="keyboard_intercept_ms",
                    value=round(mu0, 3),
                    method="profile_mle",
                    sample_count=n,
                    dropped_count=dropped,
                    clamped=mu0_clamped,
                    bounds=(mu0_bounds.low, mu0_bounds.high),
                    confidence=conf,
                    ci_95=mu0_ci,
                    goodness_of_fit=gof,
                ),
                "digraph_sigma": FitDiagnostic(
                    parameter="digraph_sigma",
                    value=round(sigma, 4),
                    method="profile_mle",
                    sample_count=n,
                    dropped_count=dropped,
                    clamped=sigma_clamped,
                    bounds=(sigma_bounds.low, sigma_bounds.high),
                    confidence=conf,
                    ci_95=sigma_ci,
                    goodness_of_fit=gof,
                ),
                "baseline_wpm": FitDiagnostic(
                    parameter="baseline_wpm",
                    value=round(wpm, 2),
                    method="calibrated_from_intercept",
                    sample_count=n,
                    dropped_count=dropped,
                    clamped=wpm_clamped,
                    bounds=(wpm_bounds.low, wpm_bounds.high),
                    confidence=conf,
                    ci_95=wpm_ci,
                    goodness_of_fit=gof,
                ),
            },
        )

    # Fallback path: raw intervals without key geometry.
    clean, nf = _finite_array(raw_intervals)
    clean = clean[(clean >= 18.0) & (clean <= 2400.0)]
    dropped = dropped_prior + nf + (len(raw_intervals) - nf - int(clean.size))
    clean, trimmed = _trim_mad(clean)
    dropped += trimmed
    if clean.size < min_n:
        return fallback_diags(int(clean.size), dropped, "insufficient_samples")

    log_x = np.log(clean)
    n = int(clean.size)
    raw_sigma = float(np.std(log_x, ddof=1))
    sigma, sigma_clamped = sigma_bounds.clamp(raw_sigma)
    mean_ms = float(np.mean(clean))
    raw_wpm = 60_000.0 / (max(1.0, mean_ms) * 5.0)
    wpm, wpm_clamped = wpm_bounds.clamp(raw_wpm)
    raw_mu0 = _mu0_from_wpm_sigma(wpm, sigma)
    mu0, mu0_clamped = mu0_bounds.clamp(raw_mu0)
    conf = _sample_confidence(n, 200, gof=0.75)

    return (
        round(mu0, 3),
        round(sigma, 4),
        round(wpm, 2),
        {
            "keyboard_intercept_ms": FitDiagnostic(
                parameter="keyboard_intercept_ms",
                value=round(mu0, 3),
                method="marginal_lognormal",
                sample_count=n,
                dropped_count=dropped,
                clamped=mu0_clamped,
                bounds=(mu0_bounds.low, mu0_bounds.high),
                confidence=conf,
            ),
            "digraph_sigma": FitDiagnostic(
                parameter="digraph_sigma",
                value=round(sigma, 4),
                method="marginal_lognormal",
                sample_count=n,
                dropped_count=dropped,
                clamped=sigma_clamped,
                bounds=(sigma_bounds.low, sigma_bounds.high),
                confidence=conf,
            ),
            "baseline_wpm": FitDiagnostic(
                parameter="baseline_wpm",
                value=round(wpm, 2),
                method="marginal_mean",
                sample_count=n,
                dropped_count=dropped,
                clamped=wpm_clamped,
                bounds=(wpm_bounds.low, wpm_bounds.high),
                confidence=conf,
            ),
        },
    )


def _fit_typos(
    feats: ExtractedFeatures,
    warnings: list[str],
) -> tuple[float, float, float, dict[str, FitDiagnostic]]:
    min_chars = MIN_SAMPLES["typo"]
    tr_bounds = CALIBRATION_BOUNDS["typo_rate"]
    td_bounds = CALIBRATION_BOUNDS["typo_detection_rate"]
    tr_fb = float(FALLBACK_DEFAULTS["typo_rate"])
    td_fb = float(FALLBACK_DEFAULTS["typo_detection_rate"])

    n_chars = feats.typed_char_count
    if feats.typo_source == "unavailable" or n_chars < min_chars:
        msg = f"typo parameters fell back to defaults (insufficient_samples; n_chars={n_chars})"
        logger.warning(msg)
        warnings.append(msg)
        return (
            tr_fb,
            td_fb,
            td_fb,
            {
                "typo_rate": FitDiagnostic(
                    parameter="typo_rate",
                    value=tr_fb,
                    method="fallback",
                    sample_count=n_chars,
                    used_fallback=True,
                    fallback_reason="insufficient_samples",
                    bounds=(tr_bounds.low, tr_bounds.high),
                    confidence=0.0,
                ),
                "typo_detection_rate": FitDiagnostic(
                    parameter="typo_detection_rate",
                    value=td_fb,
                    method="fallback",
                    sample_count=feats.typo_count,
                    used_fallback=True,
                    fallback_reason="insufficient_samples",
                    bounds=(td_bounds.low, td_bounds.high),
                    confidence=0.0,
                ),
            },
        )

    raw_rate = feats.typo_count / max(1, n_chars)
    rate, rate_clamped = tr_bounds.clamp(raw_rate)
    se_rate = math.sqrt(max(0.0, rate * (1.0 - rate) / max(1, n_chars)))
    rate_ci = (
        round(tr_bounds.clamp(rate - 1.96 * se_rate)[0], 5),
        round(tr_bounds.clamp(rate + 1.96 * se_rate)[0], 5),
    )
    proxy_factor = 0.6 if feats.typo_source == "backspace_proxy" else 1.0
    rate_conf = _sample_confidence(n_chars, 500, gof=proxy_factor)

    if feats.typo_source == "timeline_events" and feats.typo_count >= 3:
        raw_det = feats.detected_typo_count / feats.typo_count
        raw_rep = feats.corrected_typo_count / feats.typo_count
        det, det_clamped = td_bounds.clamp(raw_det)
        rep, _ = td_bounds.clamp(raw_rep)
        se_det = math.sqrt(max(0.0, det * (1.0 - det) / max(1, feats.typo_count)))
        det_ci = (
            round(td_bounds.clamp(det - 1.96 * se_det)[0], 4),
            round(td_bounds.clamp(det + 1.96 * se_det)[0], 4),
        )
        det_diag = FitDiagnostic(
            parameter="typo_detection_rate",
            value=round(det, 4),
            method="empirical_rate",
            sample_count=feats.typo_count,
            clamped=det_clamped,
            bounds=(td_bounds.low, td_bounds.high),
            confidence=_sample_confidence(feats.typo_count, 25),
            ci_95=det_ci,
            goodness_of_fit={"repair_rate": round(rep, 4)},
        )
    else:
        det = td_fb
        rep = td_fb
        msg = (
            "typo detection/repair rate fell back to default "
            f"(insufficient_samples; typos={feats.typo_count}, source={feats.typo_source})"
        )
        logger.warning(msg)
        warnings.append(msg)
        det_diag = FitDiagnostic(
            parameter="typo_detection_rate",
            value=td_fb,
            method="fallback",
            sample_count=feats.typo_count,
            used_fallback=True,
            fallback_reason="insufficient_samples",
            bounds=(td_bounds.low, td_bounds.high),
            confidence=0.0,
        )

    return (
        round(rate, 5),
        round(det, 4),
        round(rep, 4),
        {
            "typo_rate": FitDiagnostic(
                parameter="typo_rate",
                value=round(rate, 5),
                method=feats.typo_source,
                sample_count=n_chars,
                clamped=rate_clamped,
                bounds=(tr_bounds.low, tr_bounds.high),
                confidence=rate_conf,
                ci_95=rate_ci,
            ),
            "typo_detection_rate": det_diag,
        },
    )


def _fit_click_dwell(
    values: Sequence[float],
    dropped_prior: int,
    warnings: list[str],
) -> tuple[tuple[float, float], FitDiagnostic]:
    min_n = MIN_SAMPLES["click_dwell"]
    lo_bounds = CALIBRATION_BOUNDS["click_dwell_min_ms"]
    hi_bounds = CALIBRATION_BOUNDS["click_dwell_max_ms"]
    fb: tuple[float, float] = FALLBACK_DEFAULTS["click_dwell_ms"]

    clean, nf = _finite_array(values)
    dropped = dropped_prior + nf
    clean, trimmed = _trim_mad(clean)
    dropped += trimmed
    if clean.size < min_n:
        msg = f"click_dwell_ms fell back to defaults (insufficient_samples; n={clean.size})"
        logger.warning(msg)
        warnings.append(msg)
        return fb, FitDiagnostic(
            parameter="click_dwell_ms",
            value=fb,
            method="fallback",
            sample_count=int(clean.size),
            dropped_count=dropped,
            used_fallback=True,
            fallback_reason="insufficient_samples",
            bounds=(lo_bounds.low, hi_bounds.high),
            confidence=0.0,
        )

    # For a uniform dwell distribution U(a, b), unbiased moment estimators from
    # sample min/max are sharper than p05/p95 for moderate n.
    n = int(clean.size)
    s_min = float(np.min(clean))
    s_max = float(np.max(clean))
    if n >= 12 and s_max > s_min:
        spread = (s_max - s_min) / max(1, n - 1)
        est_lo = s_min - spread
        est_hi = s_max + spread
    else:
        est_lo = float(np.percentile(clean, 5))
        est_hi = float(np.percentile(clean, 95))

    lo, lo_c = lo_bounds.clamp(est_lo)
    hi, hi_c = hi_bounds.clamp(est_hi)
    if hi <= lo:
        hi = min(hi_bounds.high, lo + 5.0)
    rng = np.random.default_rng(1)
    unif_ref = rng.uniform(lo, hi, size=min(1000, max(200, n)))
    ks_d, ks_p = ks_2samp(clean, unif_ref)
    conf = _sample_confidence(n, 40, gof=0.5 + 0.5 * min(1.0, ks_p / 0.05))
    return (
        (round(lo, 2), round(hi, 2)),
        FitDiagnostic(
            parameter="click_dwell_ms",
            value=(round(lo, 2), round(hi, 2)),
            method="uniform_mvou",
            sample_count=n,
            dropped_count=dropped,
            clamped=lo_c or hi_c,
            bounds=(lo_bounds.low, hi_bounds.high),
            confidence=conf,
            goodness_of_fit={"ks_stat": round(ks_d, 4), "ks_pvalue": round(ks_p, 4)},
        ),
    )


def _fit_fitts(
    points: Sequence[FittsPoint],
    warnings: list[str],
) -> tuple[float, float, dict[str, FitDiagnostic]]:
    """Ordinary least squares fit of ``T = a + b * log2(2D/W + 1)`` with robust trimming."""
    min_n = MIN_SAMPLES["fitts"]
    a_bounds = CALIBRATION_BOUNDS["fitts_a_ms"]
    b_bounds = CALIBRATION_BOUNDS["fitts_b_ms"]
    a_fb = float(FALLBACK_DEFAULTS["fitts_a_ms"])
    b_fb = float(FALLBACK_DEFAULTS["fitts_b_ms"])

    def fallback(n: int, dropped: int, reason: str) -> tuple[float, float, dict[str, FitDiagnostic]]:
        msg = f"Fitts coefficients fell back to defaults ({reason}; n={n})"
        logger.warning(msg)
        warnings.append(msg)
        return (
            a_fb,
            b_fb,
            {
                "fitts_a_ms": FitDiagnostic(
                    parameter="fitts_a_ms",
                    value=a_fb,
                    method="fallback",
                    sample_count=n,
                    dropped_count=dropped,
                    used_fallback=True,
                    fallback_reason=reason,
                    bounds=(a_bounds.low, a_bounds.high),
                    confidence=0.0,
                ),
                "fitts_b_ms": FitDiagnostic(
                    parameter="fitts_b_ms",
                    value=b_fb,
                    method="fallback",
                    sample_count=n,
                    dropped_count=dropped,
                    used_fallback=True,
                    fallback_reason=reason,
                    bounds=(b_bounds.low, b_bounds.high),
                    confidence=0.0,
                ),
            },
        )

    xs_list: list[float] = []
    ys_list: list[float] = []
    dropped = 0
    for pt in points:
        if not (
            math.isfinite(pt.distance_px)
            and math.isfinite(pt.target_width_px)
            and math.isfinite(pt.duration_ms)
        ):
            dropped += 1
            continue
        if pt.distance_px < 15.0 or pt.duration_ms < 40.0 or pt.duration_ms > 2500.0:
            dropped += 1
            continue
        w_eff = max(4.0, pt.target_width_px)
        xs_list.append(math.log2(2.0 * pt.distance_px / w_eff + 1.0))
        ys_list.append(pt.duration_ms)

    if len(xs_list) < min_n:
        return fallback(len(xs_list), dropped, "insufficient_samples")

    x = np.asarray(xs_list, dtype=np.float64)
    y = np.asarray(ys_list, dtype=np.float64)

    def ols(xv: _FloatArray, yv: _FloatArray) -> tuple[float, float, float] | None:
        xm = float(np.mean(xv))
        ym = float(np.mean(yv))
        sxx = float(np.sum((xv - xm) ** 2))
        if sxx <= 1e-6:
            return None
        b = float(np.sum((xv - xm) * (yv - ym)) / sxx)
        a = ym - b * xm
        return a, b, sxx

    fit1 = ols(x, y)
    if fit1 is None:
        return fallback(int(x.size), dropped, "degenerate_variance")
    a1, b1, _ = fit1
    res1 = y - (a1 + b1 * x)
    mad = 1.4826 * float(np.median(np.abs(res1 - np.median(res1))))
    if mad > 1e-6:
        keep = np.abs(res1 - np.median(res1)) <= 3.0 * mad
        if int(np.sum(keep)) >= min_n and int(np.sum(keep)) < x.size:
            dropped += int(x.size - int(np.sum(keep)))
            x = x[keep]
            y = y[keep]

    fit2 = ols(x, y)
    if fit2 is None:
        return fallback(int(x.size), dropped, "degenerate_variance")
    raw_a, raw_b, sxx = fit2
    n = int(x.size)
    if raw_b <= 0.0:
        return fallback(n, dropped, "non_positive_slope")

    preds = raw_a + raw_b * x
    res = y - preds
    ss_res = float(np.sum(res * res))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    rmse = math.sqrt(ss_res / max(1, n))
    s2 = ss_res / max(1, n - 2)
    xm = float(np.mean(x))
    se_b = math.sqrt(max(0.0, s2 / max(1e-9, sxx)))
    se_a = math.sqrt(max(0.0, s2 * (1.0 / max(1, n) + (xm * xm) / max(1e-9, sxx))))

    a, a_clamped = a_bounds.clamp(raw_a)
    b, b_clamped = b_bounds.clamp(raw_b)
    if a_clamped or b_clamped:
        warnings.append("Fitts coefficient(s) clamped to calibration bounds")
    a_ci = (
        round(a_bounds.clamp(a - 1.96 * se_a)[0], 2),
        round(a_bounds.clamp(a + 1.96 * se_a)[0], 2),
    )
    b_ci = (
        round(b_bounds.clamp(b - 1.96 * se_b)[0], 2),
        round(b_bounds.clamp(b + 1.96 * se_b)[0], 2),
    )
    gof = {"r_squared": round(max(-1.0, min(1.0, r2)), 4), "rmse_ms": round(rmse, 2)}
    conf = _sample_confidence(n, 60, gof=max(0.3, min(1.0, max(0.0, r2))))

    return (
        round(a, 2),
        round(b, 2),
        {
            "fitts_a_ms": FitDiagnostic(
                parameter="fitts_a_ms",
                value=round(a, 2),
                method="ols_robust",
                sample_count=n,
                dropped_count=dropped,
                clamped=a_clamped,
                bounds=(a_bounds.low, a_bounds.high),
                confidence=conf,
                ci_95=a_ci,
                goodness_of_fit=gof,
            ),
            "fitts_b_ms": FitDiagnostic(
                parameter="fitts_b_ms",
                value=round(b, 2),
                method="ols_robust",
                sample_count=n,
                dropped_count=dropped,
                clamped=b_clamped,
                bounds=(b_bounds.low, b_bounds.high),
                confidence=conf,
                ci_95=b_ci,
                goodness_of_fit=gof,
            ),
        },
    )


def _fit_tremor(
    feats: ExtractedFeatures,
    warnings: list[str],
) -> tuple[float, float, dict[str, FitDiagnostic]]:
    min_n = MIN_SAMPLES["tremor"]
    amp_bounds = CALIBRATION_BOUNDS["tremor_amplitude"]
    freq_bounds = CALIBRATION_BOUNDS["tremor_frequency_hz"]
    amp_fb = float(FALLBACK_DEFAULTS["tremor_amplitude"])
    freq_fb = float(FALLBACK_DEFAULTS["tremor_frequency_hz"])

    valid = [
        e
        for e in feats.tremor_estimates
        if math.isfinite(e.amplitude_px)
        and math.isfinite(e.frequency_hz)
        and math.isfinite(e.snr)
        and e.snr >= 1.5
    ]
    dropped = len(feats.tremor_estimates) - len(valid)
    if len(valid) < min_n:
        reason = "low_snr" if feats.tremor_estimates and not valid else "insufficient_samples"
        msg = f"tremor parameters fell back to defaults ({reason}; n={len(valid)})"
        logger.warning(msg)
        warnings.append(msg)
        return (
            amp_fb,
            freq_fb,
            {
                "tremor_amplitude": FitDiagnostic(
                    parameter="tremor_amplitude",
                    value=amp_fb,
                    method="fallback",
                    sample_count=len(valid),
                    dropped_count=dropped,
                    used_fallback=True,
                    fallback_reason=reason,
                    bounds=(amp_bounds.low, amp_bounds.high),
                    confidence=0.0,
                ),
                "tremor_frequency_hz": FitDiagnostic(
                    parameter="tremor_frequency_hz",
                    value=freq_fb,
                    method="fallback",
                    sample_count=len(valid),
                    dropped_count=dropped,
                    used_fallback=True,
                    fallback_reason=reason,
                    bounds=(freq_bounds.low, freq_bounds.high),
                    confidence=0.0,
                ),
            },
        )

    amps = np.asarray([e.amplitude_px for e in valid], dtype=np.float64)
    freqs = np.asarray([e.frequency_hz for e in valid], dtype=np.float64)
    snrs = np.asarray([e.snr for e in valid], dtype=np.float64)
    amps_t, amp_drop = _trim_mad(amps)
    freqs_t, freq_drop = _trim_mad(freqs)
    n = len(valid)

    # Median is robust across bursts; discount slightly for typical fatigue gain (~1.6x)
    # and pink-noise contribution inside the detrended residual.
    raw_amp = float(np.median(amps_t)) / 1.6
    raw_freq = float(np.median(freqs_t))
    amp, amp_clamped = amp_bounds.clamp(raw_amp)
    freq, freq_clamped = freq_bounds.clamp(raw_freq)

    se_amp = float(np.std(amps_t, ddof=1)) / math.sqrt(max(1, amps_t.size)) if amps_t.size > 1 else 0.0
    se_freq = float(np.std(freqs_t, ddof=1)) / math.sqrt(max(1, freqs_t.size)) if freqs_t.size > 1 else 0.0
    amp_ci = (
        round(amp_bounds.clamp(amp - 1.96 * se_amp)[0], 3),
        round(amp_bounds.clamp(amp + 1.96 * se_amp)[0], 3),
    )
    freq_ci = (
        round(freq_bounds.clamp(freq - 1.96 * se_freq)[0], 2),
        round(freq_bounds.clamp(freq + 1.96 * se_freq)[0], 2),
    )
    med_snr = float(np.median(snrs))
    gof = {"median_band_snr": round(med_snr, 3)}
    conf = _sample_confidence(n, 20, gof=min(1.0, med_snr / 6.0))
    return (
        round(amp, 3),
        round(freq, 2),
        {
            "tremor_amplitude": FitDiagnostic(
                parameter="tremor_amplitude",
                value=round(amp, 3),
                method="fft_peak",
                sample_count=n,
                dropped_count=dropped + amp_drop,
                clamped=amp_clamped,
                bounds=(amp_bounds.low, amp_bounds.high),
                confidence=conf,
                ci_95=amp_ci,
                goodness_of_fit=gof,
            ),
            "tremor_frequency_hz": FitDiagnostic(
                parameter="tremor_frequency_hz",
                value=round(freq, 2),
                method="fft_peak",
                sample_count=n,
                dropped_count=dropped + freq_drop,
                clamped=freq_clamped,
                bounds=(freq_bounds.low, freq_bounds.high),
                confidence=conf,
                ci_95=freq_ci,
                goodness_of_fit=gof,
            ),
        },
    )


def _fit_overshoot(
    flags: Sequence[int],
    warnings: list[str],
) -> tuple[float, FitDiagnostic]:
    bounds = CALIBRATION_BOUNDS["overshoot_rate"]
    fb = float(FALLBACK_DEFAULTS["overshoot_rate"])
    n = len(flags)
    if n < MIN_SAMPLES["overshoot"]:
        msg = f"overshoot_rate fell back to default (insufficient_samples; n={n})"
        logger.warning(msg)
        warnings.append(msg)
        return fb, FitDiagnostic(
            parameter="overshoot_rate",
            value=fb,
            method="fallback",
            sample_count=n,
            used_fallback=True,
            fallback_reason="insufficient_samples",
            bounds=(bounds.low, bounds.high),
            confidence=0.0,
        )
    raw = sum(1 for f in flags if f) / n
    val, clamped = bounds.clamp(raw)
    se = math.sqrt(max(0.0, val * (1.0 - val) / n))
    ci = (
        round(bounds.clamp(val - 1.96 * se)[0], 4),
        round(bounds.clamp(val + 1.96 * se)[0], 4),
    )
    return round(val, 4), FitDiagnostic(
        parameter="overshoot_rate",
        value=round(val, 4),
        method="empirical_rate",
        sample_count=n,
        clamped=clamped,
        bounds=(bounds.low, bounds.high),
        confidence=_sample_confidence(n, 50),
        ci_95=ci,
    )


def _fit_apps(
    feats: ExtractedFeatures,
    warnings: list[str],
) -> tuple[tuple[AppUsageFit, ...], float | None, FitDiagnostic]:
    min_dwell = MIN_SAMPLES["app_dwell"]
    w_bounds = CALIBRATION_BOUNDS["app_weight"]
    d_bounds = CALIBRATION_BOUNDS["app_dwell_s"]
    total_counts = sum(feats.app_counts_by_kind.values())

    app_fits: list[AppUsageFit] = []
    fitted_apps = 0
    for default_app in DEFAULT_APPS:
        kind: AppKind = default_app.kind
        count = feats.app_counts_by_kind.get(kind, 0)
        dwells_raw = feats.app_dwell_by_kind.get(kind, [])
        clean, _ = _finite_array(dwells_raw)
        clean, _ = _trim_mad(clean)

        if total_counts >= 5 and count > 0:
            raw_weight = (count / total_counts) * 10.0
            weight, _ = w_bounds.clamp(raw_weight)
            weight_fb = False
        else:
            weight = default_app.weight
            weight_fb = True

        if clean.size >= min_dwell:
            p10, p90 = (float(x) for x in np.percentile(clean, [10, 90]))
            lo, _ = d_bounds.clamp(p10)
            hi, _ = d_bounds.clamp(max(lo + 1.0, p90))
            dwell_pair = (round(lo, 2), round(hi, 2))
            dwell_fb = False
        else:
            dwell_pair = default_app.dwell_seconds
            dwell_fb = True

        used_fb = weight_fb and dwell_fb
        if not used_fb:
            fitted_apps += 1
        app_fits.append(
            AppUsageFit(
                kind=kind,
                weight=round(weight, 3),
                dwell_seconds=dwell_pair,
                sample_count=int(clean.size) if clean.size else count,
                used_fallback=used_fb,
            )
        )

    switches_per_hour: float | None = None
    if feats.total_active_hours > 0.0 and (feats.app_switch_count > 0 or total_counts > 0):
        switches_per_hour = round(feats.app_switch_count / feats.total_active_hours, 3)

    if fitted_apps == 0:
        msg = "app profiles fell back to defaults (insufficient_samples)"
        logger.warning(msg)
        warnings.append(msg)
    diag = FitDiagnostic(
        parameter="apps",
        value=f"{fitted_apps}/{len(DEFAULT_APPS)} fitted",
        method="empirical_share_and_quantiles" if fitted_apps else "fallback",
        sample_count=total_counts,
        used_fallback=fitted_apps == 0,
        fallback_reason="insufficient_samples" if fitted_apps == 0 else None,
        confidence=_sample_confidence(total_counts, 25) if fitted_apps else 0.0,
    )
    return tuple(app_fits), switches_per_hour, diag


def _fit_temporal(
    feats: ExtractedFeatures,
    switches_per_hour: float | None,
    warnings: list[str],
) -> tuple[TemporalSummary, dict[str, FitDiagnostic]]:
    diags: dict[str, FitDiagnostic] = {}

    # Normalised 24h circadian curve (rate per observed hour bin).
    rates = [
        feats.hourly_activity_counts[h] / max(1, feats.observed_hours_24h[h])
        if feats.observed_hours_24h[h] > 0
        else 0.0
        for h in range(24)
    ]
    total_rate = sum(rates)
    active_bins = sum(1 for r in rates if r > 0.0)
    if total_rate > 0.0:
        curve = tuple(round(r / total_rate, 5) for r in rates)
    else:
        curve = tuple(0.0 for _ in range(24))

    # Chronotype inferred from circular/activity center-of-mass across observed hours.
    chrono_fb: Chronotype = FALLBACK_DEFAULTS["chronotype"]
    if active_bins >= MIN_SAMPLES["circadian_active_bins"] and total_rate > 0.0:
        peak_hour = max(range(24), key=lambda h: rates[h])
        mean_hour = sum(h * rates[h] for h in range(24)) / total_rate
        score_hour = 0.5 * peak_hour + 0.5 * mean_hour
        if score_hour < 11.2:
            chrono = Chronotype.LARK
        elif score_hour > 14.5:
            chrono = Chronotype.OWL
        else:
            chrono = Chronotype.INTERMEDIATE
        diags["chronotype"] = FitDiagnostic(
            parameter="chronotype",
            value=chrono.value,
            method="circadian_peak_hour",
            sample_count=active_bins,
            confidence=_sample_confidence(active_bins, 8),
            goodness_of_fit={"peak_hour": float(peak_hour), "mean_hour": round(mean_hour, 2)},
        )
    else:
        chrono = chrono_fb
        msg = f"chronotype fell back to default (insufficient_samples; active_bins={active_bins})"
        logger.warning(msg)
        warnings.append(msg)
        diags["chronotype"] = FitDiagnostic(
            parameter="chronotype",
            value=chrono.value,
            method="fallback",
            sample_count=active_bins,
            used_fallback=True,
            fallback_reason="insufficient_samples",
            confidence=0.0,
        )

    # Active hours (require >= 4h observed span so short captures don't shrink the workday).
    work_start_str = FALLBACK_DEFAULTS["work_start"].strftime("%H:%M")
    work_end_str = FALLBACK_DEFAULTS["work_end"].strftime("%H:%M")
    # Only infer the weekday schedule when at least 5 calendar weekdays were observed;
    # a single-day capture must not restrict future simulations to that one weekday.
    work_days: tuple[int, ...] = (
        tuple(sorted(feats.work_days_observed))
        if len(feats.work_days_observed) >= 5
        else FALLBACK_DEFAULTS["work_days"]
    )
    if (
        feats.work_start_minutes
        and feats.work_end_minutes
        and feats.total_span_hours >= MIN_SAMPLES["active_hours_span"]
    ):
        starts, _ = _finite_array(feats.work_start_minutes)
        ends, _ = _finite_array(feats.work_end_minutes)
        if starts.size and ends.size:
            ws = float(np.median(starts))
            we = float(np.median(ends))
            if we - ws >= 240.0:
                work_start_str = _format_hhmm(ws)
                work_end_str = _format_hhmm(we)

    lunch_start_str = FALLBACK_DEFAULTS["lunch_start"].strftime("%H:%M")
    if feats.lunch_start_minutes:
        ls, _ = _finite_array(feats.lunch_start_minutes)
        if ls.size:
            lunch_start_str = _format_hhmm(float(np.median(ls)))

    lunch_bounds = CALIBRATION_BOUNDS["lunch_minutes"]
    lunch_min = int(FALLBACK_DEFAULTS["lunch_minutes"])
    if feats.lunch_durations_min:
        ld, _ = _finite_array(feats.lunch_durations_min)
        if ld.size:
            clamped_lm, _ = lunch_bounds.clamp(float(np.median(ld)))
            lunch_min = round(clamped_lm)

    # Distraction rate per active hour.
    dr_bounds = CALIBRATION_BOUNDS["distraction_rate_per_hour"]
    dr_fb = float(FALLBACK_DEFAULTS["distraction_rate_per_hour"])
    if feats.total_active_hours >= MIN_SAMPLES["distraction_hours"] and (
        feats.distraction_count > 0 or feats.source_formats == ["plan"] or "plan" in feats.source_formats
    ):
        raw_dr = feats.distraction_count / feats.total_active_hours
        dr, dr_clamped = dr_bounds.clamp(raw_dr)
        se_dr = math.sqrt(max(0.0, feats.distraction_count)) / feats.total_active_hours
        dr_ci = (
            round(dr_bounds.clamp(dr - 1.96 * se_dr)[0], 3),
            round(dr_bounds.clamp(dr + 1.96 * se_dr)[0], 3),
        )
        diags["distraction_rate_per_hour"] = FitDiagnostic(
            parameter="distraction_rate_per_hour",
            value=round(dr, 3),
            method="poisson_rate",
            sample_count=feats.distraction_count,
            clamped=dr_clamped,
            bounds=(dr_bounds.low, dr_bounds.high),
            confidence=_sample_confidence(round(feats.total_active_hours * 2), 8),
            ci_95=dr_ci,
        )
    else:
        dr = dr_fb
        msg = "distraction_rate_per_hour fell back to default (insufficient_samples)"
        logger.warning(msg)
        warnings.append(msg)
        diags["distraction_rate_per_hour"] = FitDiagnostic(
            parameter="distraction_rate_per_hour",
            value=dr_fb,
            method="fallback",
            sample_count=feats.distraction_count,
            used_fallback=True,
            fallback_reason="insufficient_samples",
            bounds=(dr_bounds.low, dr_bounds.high),
            confidence=0.0,
        )

    # Attention span (minutes).
    as_bounds = CALIBRATION_BOUNDS["attention_span_minutes"]
    as_fb = float(FALLBACK_DEFAULTS["attention_span_minutes"])
    att_clean, att_drop = _finite_array(feats.attention_span_minutes)
    att_clean, att_trim = _trim_mad(att_clean)
    if att_clean.size >= MIN_SAMPLES["attention_span"]:
        raw_as = float(np.median(att_clean))
        att, att_clamped = as_bounds.clamp(raw_as)
        se_as = float(np.std(att_clean, ddof=1)) / math.sqrt(max(1, att_clean.size)) if att_clean.size > 1 else 0.0
        att_ci = (
            round(as_bounds.clamp(att - 1.96 * se_as)[0], 2),
            round(as_bounds.clamp(att + 1.96 * se_as)[0], 2),
        )
        diags["attention_span_minutes"] = FitDiagnostic(
            parameter="attention_span_minutes",
            value=round(att, 2),
            method="median_interval",
            sample_count=int(att_clean.size),
            dropped_count=att_drop + att_trim,
            clamped=att_clamped,
            bounds=(as_bounds.low, as_bounds.high),
            confidence=_sample_confidence(int(att_clean.size), 15),
            ci_95=att_ci,
        )
    else:
        att = as_fb
        msg = f"attention_span_minutes fell back to default (insufficient_samples; n={att_clean.size})"
        logger.warning(msg)
        warnings.append(msg)
        diags["attention_span_minutes"] = FitDiagnostic(
            parameter="attention_span_minutes",
            value=as_fb,
            method="fallback",
            sample_count=int(att_clean.size),
            dropped_count=att_drop + att_trim,
            used_fallback=True,
            fallback_reason="insufficient_samples",
            bounds=(as_bounds.low, as_bounds.high),
            confidence=0.0,
        )

    temporal = TemporalSummary(
        chronotype=chrono,
        work_start=work_start_str,
        work_end=work_end_str,
        work_days=tuple(work_days),
        lunch_start=lunch_start_str,
        lunch_minutes=lunch_min,
        fatigue_per_hour=float(FALLBACK_DEFAULTS["fatigue_per_hour"]),
        distraction_rate_per_hour=round(dr, 3),
        attention_span_minutes=round(att, 2),
        app_switches_per_hour=switches_per_hour,
        circadian_curve_24h=curve,
        observed_hours_24h=tuple(feats.observed_hours_24h),
    )
    return temporal, diags


# --------------------------------------------------------------------------- #
# Public fitting entry points
# --------------------------------------------------------------------------- #


def fit_persona_from_features(
    features: ExtractedFeatures,
    *,
    consent_ref: str | None,
    acknowledge_consent: bool = False,
    source_id: str | None = None,
    persona_id: str | None = None,
    role: Role = Role.FINANCE,
    seniority: Seniority = Seniority.MID,
) -> PersonaProfile:
    """Fit a :class:`PersonaProfile` from already-extracted aggregate features."""
    consent = _validate_consent(consent_ref, acknowledge_consent)
    warnings: list[str] = []
    diagnostics: dict[str, FitDiagnostic] = {}

    if features.session_count == 0:
        msg = "empty telemetry stream supplied; all parameters use fallback defaults"
        logger.warning(msg)
        warnings.append(msg)

    mu0, sigma, wpm, kb_diags = _fit_keyboard(
        features.digraph_samples,
        features.key_interval_ms,
        features.dropped_counts.get("key_interval_ms", 0),
        warnings,
    )
    diagnostics.update(kb_diags)

    typo_rate, typo_det, repair_rate, typo_diags = _fit_typos(features, warnings)
    diagnostics.update(typo_diags)

    dwell_pair, dwell_diag = _fit_click_dwell(
        features.click_dwell_ms,
        features.dropped_counts.get("click_dwell_ms", 0),
        warnings,
    )
    diagnostics["click_dwell_ms"] = dwell_diag

    fitts_a, fitts_b, fitts_diags = _fit_fitts(features.fitts_points, warnings)
    diagnostics.update(fitts_diags)

    tremor_amp, tremor_freq, tremor_diags = _fit_tremor(features, warnings)
    diagnostics.update(tremor_diags)

    overshoot, over_diag = _fit_overshoot(features.overshoot_flags, warnings)
    diagnostics["overshoot_rate"] = over_diag

    apps, switches_per_hour, app_diag = _fit_apps(features, warnings)
    diagnostics["apps"] = app_diag

    temporal, temp_diags = _fit_temporal(features, switches_per_hour, warnings)
    diagnostics.update(temp_diags)

    traffic_src: Literal["observed", "projected", "unavailable"] = features.traffic_source_kind
    proc_summary = _summarise_feature(
        "process_interval_s",
        features.process_interval_s,
        dropped=features.dropped_counts.get("process_interval_s", 0),
        source_kind=traffic_src,
    )
    net_summary = _summarise_feature(
        "network_interval_s",
        features.network_interval_s,
        dropped=features.dropped_counts.get("network_interval_s", 0),
        source_kind=traffic_src,
    )
    pph = round(float(np.mean(features.processes_per_hour)), 3) if features.processes_per_hour else None
    traffic = TrafficSummary(
        process_interval_s=proc_summary if proc_summary.n > 0 else None,
        network_interval_s=net_summary if net_summary.n > 0 else None,
        processes_per_hour=pph,
        distinct_app_kinds=len(features.distinct_app_kinds),
    )

    feature_summaries: dict[str, FeatureSummary] = {
        "key_interval_ms": _summarise_feature(
            "key_interval_ms",
            features.key_interval_ms,
            dropped=features.dropped_counts.get("key_interval_ms", 0),
        ),
        "estimated_wpm": _summarise_feature("estimated_wpm", features.estimated_wpm_samples),
        "click_dwell_ms": _summarise_feature(
            "click_dwell_ms",
            features.click_dwell_ms,
            dropped=features.dropped_counts.get("click_dwell_ms", 0),
        ),
        "pointer_speed_px_s": _summarise_feature(
            "pointer_speed_px_s",
            features.pointer_speed_px_s,
            dropped=features.dropped_counts.get("pointer_speed_px_s", 0),
        ),
        "pointer_curvature_ratio": _summarise_feature("pointer_curvature_ratio", features.curvature_ratio),
        "pointer_max_lateral_norm": _summarise_feature("pointer_max_lateral_norm", features.max_lateral_norm),
        "pointer_curvature_rad_per_px": _summarise_feature(
            "pointer_curvature_rad_per_px", features.curvature_rad_per_px
        ),
        "app_dwell_s": _summarise_feature(
            "app_dwell_s",
            features.app_dwell_s,
            dropped=features.dropped_counts.get("app_dwell_s", 0),
        ),
        "task_duration_s": _summarise_feature(
            "task_duration_s",
            features.task_duration_s,
            dropped=features.dropped_counts.get("task_duration_s", 0),
        ),
        "attention_span_minutes": _summarise_feature(
            "attention_span_minutes", features.attention_span_minutes
        ),
        "process_interval_s": proc_summary,
        "network_interval_s": net_summary,
    }

    sample_counts: dict[str, int] = {name: s.n for name, s in feature_summaries.items()}
    sample_counts["typed_chars"] = features.typed_char_count
    sample_counts["fitts_points"] = len(features.fitts_points)
    sample_counts["tremor_bursts"] = len(features.tremor_estimates)
    sample_counts["overshoot_moves"] = len(features.overshoot_flags)
    sample_counts["distractions"] = features.distraction_count
    sample_counts["app_switches"] = features.app_switch_count

    safe_source_id = source_id.strip() if source_id and source_id.strip() else anonymise_source_id("in-memory-telemetry")
    if persona_id and persona_id.strip():
        pid = persona_id.strip()
    else:
        digest = hashlib.sha256(f"{safe_source_id}:{consent.consent_ref}".encode()).hexdigest()
        pid = f"CAL-{digest[:8].upper()}"

    provenance = Provenance(
        source_id=safe_source_id,
        source_formats=tuple(features.source_formats),
        session_count=features.session_count,
        consent=consent,
        sample_counts=sample_counts,
        dropped_counts=dict(features.dropped_counts),
        created_at=datetime.now(timezone.utc),
        calibrator_version=SCHEMA_VERSION,
    )

    kinematics = KinematicParameters(
        baseline_wpm=wpm,
        keyboard_intercept_ms=mu0,
        digraph_sigma=sigma,
        typo_rate=typo_rate,
        typo_detection_rate=typo_det,
        repair_rate=repair_rate,
        fitts_a_ms=fitts_a,
        fitts_b_ms=fitts_b,
        tremor_amplitude=tremor_amp,
        tremor_frequency_hz=tremor_freq,
        overshoot_rate=overshoot,
        click_dwell_ms=dwell_pair,
    )

    # Guard against any stale app kind key missing from DEFAULT_APP_BY_KIND.
    valid_apps = tuple(a for a in apps if a.kind in DEFAULT_APP_BY_KIND)

    return PersonaProfile(
        schema_version=SCHEMA_VERSION,
        persona_id=pid,
        role=role,
        seniority=seniority,
        kinematics=kinematics,
        temporal=temporal,
        apps=valid_apps,
        traffic=traffic,
        features=feature_summaries,
        diagnostics=diagnostics,
        warnings=tuple(warnings),
        provenance=provenance,
    )


def fit_persona(
    source: RunPlan | Sequence[RunPlan] | Sequence[TelemetryEvent],
    *,
    consent_ref: str | None,
    acknowledge_consent: bool = False,
    source_id: str | None = None,
    persona_id: str | None = None,
    role: Role = Role.FINANCE,
    seniority: Seniority = Seniority.MID,
    desktop: tuple[int, int] = (1920, 1080),
) -> PersonaProfile:
    """Fit a versioned :class:`PersonaProfile` from consented sessions or logs."""
    # Validate consent BEFORE inspecting any telemetry data.
    _validate_consent(consent_ref, acknowledge_consent)
    feats = extract_features(source, desktop=desktop)
    return fit_persona_from_features(
        feats,
        consent_ref=consent_ref,
        acknowledge_consent=acknowledge_consent,
        source_id=source_id,
        persona_id=persona_id,
        role=role,
        seniority=seniority,
    )


def _detect_format(path: Path, fmt: str) -> str:
    norm = fmt.strip().lower()
    if norm != "auto":
        return norm
    suffix = path.suffix.lower()
    if suffix == ".evtx":
        return "evtx"
    if suffix == ".csv":
        return "csv"
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".json":
        return "plan"
    return "jsonl"


def _load_one_path(path: Path, fmt: str, desktop: tuple[int, int]) -> ExtractedFeatures:
    kind = _detect_format(path, fmt)
    if kind == "plan":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            combined = ExtractedFeatures()
            for item in raw:
                combined.merge(extract_plan_features(RunPlan.model_validate(item), desktop=desktop))
            return combined
        return extract_plan_features(RunPlan.model_validate(raw), desktop=desktop)
    if kind == "evtx":
        return extract_telemetry_features_for_fit(parse_evtx(path), source_format="evtx")
    if kind == "csv":
        return extract_telemetry_features_for_fit(parse_csv(path), source_format="csv")
    if kind == "jsonl":
        return extract_telemetry_features_for_fit(parse_jsonl(path), source_format="jsonl")
    raise ValueError(f"unknown capture format {fmt!r} (expected auto, plan, evtx, csv, or jsonl)")


def fit_persona_from_paths(
    paths: str | Path | Sequence[str | Path],
    *,
    consent_ref: str | None,
    acknowledge_consent: bool = False,
    source_id: str | None = None,
    persona_id: str | None = None,
    fmt: str = "auto",
    role: Role = Role.FINANCE,
    seniority: Seniority = Seniority.MID,
    desktop: tuple[int, int] = (1920, 1080),
) -> PersonaProfile:
    """Load consented capture files, extract aggregate features, and fit a profile."""
    # Validate consent BEFORE opening any capture files.
    _validate_consent(consent_ref, acknowledge_consent)
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    if not path_list:
        raise ValueError("at least one input capture path is required")

    expanded: list[Path] = []
    for p in path_list:
        if p.is_dir():
            expanded.extend(
                sorted(
                    child
                    for child in p.iterdir()
                    if child.is_file() and child.suffix.lower() in {".json", ".jsonl", ".csv", ".evtx"}
                )
            )
        else:
            expanded.append(p)

    # Anonymise source fingerprint from filenames (never recording absolute user paths).
    fingerprint_input = "|".join(sorted(p.name for p in expanded))
    safe_source_id = (
        source_id.strip()
        if source_id and source_id.strip()
        else anonymise_source_id(fingerprint_input or "empty-capture")
    )

    combined = ExtractedFeatures()
    for path in expanded:
        combined.merge(_load_one_path(path, fmt, desktop))

    return fit_persona_from_features(
        combined,
        consent_ref=consent_ref,
        acknowledge_consent=acknowledge_consent,
        source_id=safe_source_id,
        persona_id=persona_id,
        role=role,
        seniority=seniority,
    )
