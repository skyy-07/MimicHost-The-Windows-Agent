"""Privacy-preserving aggregate feature extraction for persona calibration.

Only numeric timing, cadence, geometry, known ``AppKind`` usage, and temporal
histogram features leave this module.  Raw typed text, keystroke characters,
bigrams, window titles, URLs, command lines, usernames, hostnames, and file
paths are never retained.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from mimichost.kinematics.layout import QWERTY_LAYOUT, char_to_keys
from mimichost.models import (
    DEFAULT_APPS,
    AppKind,
    Channel,
    InputEvent,
    InputKind,
    RunPlan,
    TelemetryEvent,
)

__all__ = [
    "DigraphSample",
    "ExtractedFeatures",
    "FittsPoint",
    "TremorEstimate",
    "extract_features",
    "extract_plan_features",
    "extract_telemetry_features_for_fit",
]

_MODIFIERS = frozenset({"shift", "ctrl", "alt", "win", "meta", "capslock", "caps_lock"})
_DIST_COEFF_MS = 9.2
_SAME_FINGER_MS = 21.0
_SAME_HAND_MS = 5.0
_FAST_BIGRAMS: dict[str, float] = {
    "th": 11, "he": 10, "in": 9, "er": 8, "an": 8, "re": 8, "on": 7,
    "at": 7, "en": 7, "nd": 7, "ti": 6, "es": 6, "or": 6, "te": 6,
    "of": 5, "ed": 5, "is": 5, "it": 5, "al": 5, "ar": 5, "st": 5,
    "to": 5, "nt": 5, "ng": 5, "se": 5, "ha": 4, "as": 4, "ou": 4,
    "io": 4, "le": 4, "ve": 4, "co": 4, "me": 4, "de": 4, "hi": 4,
    "ri": 3, "ro": 3, "ic": 3, "ne": 3, "ea": 3, "ra": 3, "ce": 3,
}

#: Fixed allow-list mapping known executable basenames to canonical ``AppKind``.
#: Unknown process names are never persisted.
_KNOWN_PROCESS_TO_APP: dict[str, AppKind] = {
    app.process_name.lower(): app.kind for app in DEFAULT_APPS
}
_KNOWN_PROCESS_TO_APP.update(
    {
        "msedge.exe": AppKind.BROWSER,
        "firefox.exe": AppKind.BROWSER,
        "brave.exe": AppKind.BROWSER,
        "teams.exe": AppKind.CHAT,
        "slack.exe": AppKind.CHAT,
        "cmd.exe": AppKind.TERMINAL,
        "wt.exe": AppKind.TERMINAL,
        "pwsh.exe": AppKind.TERMINAL,
        "foxitpdfreader.exe": AppKind.PDF_READER,
        "sumatrapdf.exe": AppKind.PDF_READER,
        "thunderbird.exe": AppKind.EMAIL,
    }
)


@dataclass(frozen=True, slots=True)
class DigraphSample:
    """Layout-adjusted numeric sample; no key identity is retained."""

    extra_ms: float
    pause_ms: float
    interval_ms: float


@dataclass(frozen=True, slots=True)
class FittsPoint:
    """Single movement observation for Fitts' law regression."""

    distance_px: float
    target_width_px: float
    duration_ms: float


@dataclass(frozen=True, slots=True)
class TremorEstimate:
    """Per-burst physiological tremor estimate."""

    amplitude_px: float
    frequency_hz: float
    snr: float


@dataclass
class ExtractedFeatures:
    """Purely numeric, privacy-safe aggregate features ready for fitting."""

    session_count: int = 0
    source_formats: list[str] = field(default_factory=list)
    dropped_counts: dict[str, int] = field(default_factory=dict)

    # -- keyboard ----------------------------------------------------------
    key_interval_ms: list[float] = field(default_factory=list)
    digraph_samples: list[DigraphSample] = field(default_factory=list)
    estimated_wpm_samples: list[float] = field(default_factory=list)
    typed_char_count: int = 0
    typo_count: int = 0
    detected_typo_count: int = 0
    corrected_typo_count: int = 0
    backspace_count: int = 0
    backspace_runs: int = 0
    typo_source: Literal["timeline_events", "backspace_proxy", "unavailable"] = "unavailable"

    # -- pointer -----------------------------------------------------------
    click_dwell_ms: list[float] = field(default_factory=list)
    pointer_speed_px_s: list[float] = field(default_factory=list)
    curvature_ratio: list[float] = field(default_factory=list)
    max_lateral_norm: list[float] = field(default_factory=list)
    curvature_rad_per_px: list[float] = field(default_factory=list)
    fitts_points: list[FittsPoint] = field(default_factory=list)
    overshoot_flags: list[int] = field(default_factory=list)
    tremor_estimates: list[TremorEstimate] = field(default_factory=list)

    # -- apps --------------------------------------------------------------
    app_dwell_s: list[float] = field(default_factory=list)
    app_dwell_by_kind: dict[AppKind, list[float]] = field(default_factory=lambda: defaultdict(list))
    app_counts_by_kind: dict[AppKind, int] = field(default_factory=lambda: defaultdict(int))
    app_switch_count: int = 0

    # -- temporal ----------------------------------------------------------
    hourly_activity_counts: list[float] = field(default_factory=lambda: [0.0] * 24)
    observed_hours_24h: list[int] = field(default_factory=lambda: [0] * 24)
    work_start_minutes: list[float] = field(default_factory=list)
    work_end_minutes: list[float] = field(default_factory=list)
    work_days_observed: set[int] = field(default_factory=set)
    lunch_start_minutes: list[float] = field(default_factory=list)
    lunch_durations_min: list[float] = field(default_factory=list)
    distraction_count: int = 0
    attention_span_minutes: list[float] = field(default_factory=list)
    total_active_hours: float = 0.0
    total_span_hours: float = 0.0

    # -- tasks -------------------------------------------------------------
    task_duration_s: list[float] = field(default_factory=list)

    # -- network / process -------------------------------------------------
    process_interval_s: list[float] = field(default_factory=list)
    network_interval_s: list[float] = field(default_factory=list)
    processes_per_hour: list[float] = field(default_factory=list)
    process_count: int = 0
    distinct_app_kinds: set[AppKind] = field(default_factory=set)
    traffic_source_kind: Literal["observed", "projected", "unavailable"] = "unavailable"

    def bump_dropped(self, feature: str, count: int = 1) -> None:
        if count > 0:
            self.dropped_counts[feature] = self.dropped_counts.get(feature, 0) + count

    def merge(self, other: ExtractedFeatures) -> None:
        """Merge another session's aggregate features into this instance."""
        self.session_count += other.session_count
        for fmt in other.source_formats:
            if fmt not in self.source_formats:
                self.source_formats.append(fmt)
        for k, v in other.dropped_counts.items():
            self.bump_dropped(k, v)

        self.key_interval_ms.extend(other.key_interval_ms)
        self.digraph_samples.extend(other.digraph_samples)
        self.estimated_wpm_samples.extend(other.estimated_wpm_samples)
        self.typed_char_count += other.typed_char_count
        self.typo_count += other.typo_count
        self.detected_typo_count += other.detected_typo_count
        self.corrected_typo_count += other.corrected_typo_count
        self.backspace_count += other.backspace_count
        self.backspace_runs += other.backspace_runs
        if other.typo_source == "timeline_events":
            self.typo_source = "timeline_events"
        elif other.typo_source == "backspace_proxy" and self.typo_source == "unavailable":
            self.typo_source = "backspace_proxy"

        self.click_dwell_ms.extend(other.click_dwell_ms)
        self.pointer_speed_px_s.extend(other.pointer_speed_px_s)
        self.curvature_ratio.extend(other.curvature_ratio)
        self.max_lateral_norm.extend(other.max_lateral_norm)
        self.curvature_rad_per_px.extend(other.curvature_rad_per_px)
        self.fitts_points.extend(other.fitts_points)
        self.overshoot_flags.extend(other.overshoot_flags)
        self.tremor_estimates.extend(other.tremor_estimates)

        self.app_dwell_s.extend(other.app_dwell_s)
        for kind, vals in other.app_dwell_by_kind.items():
            self.app_dwell_by_kind[kind].extend(vals)
        for kind, count in other.app_counts_by_kind.items():
            self.app_counts_by_kind[kind] += count
        self.app_switch_count += other.app_switch_count

        for h in range(24):
            self.hourly_activity_counts[h] += other.hourly_activity_counts[h]
            self.observed_hours_24h[h] += other.observed_hours_24h[h]
        self.work_start_minutes.extend(other.work_start_minutes)
        self.work_end_minutes.extend(other.work_end_minutes)
        self.work_days_observed.update(other.work_days_observed)
        self.lunch_start_minutes.extend(other.lunch_start_minutes)
        self.lunch_durations_min.extend(other.lunch_durations_min)
        self.distraction_count += other.distraction_count
        self.attention_span_minutes.extend(other.attention_span_minutes)
        self.total_active_hours += other.total_active_hours
        self.total_span_hours += other.total_span_hours

        self.task_duration_s.extend(other.task_duration_s)

        self.process_interval_s.extend(other.process_interval_s)
        self.network_interval_s.extend(other.network_interval_s)
        self.processes_per_hour.extend(other.processes_per_hour)
        self.process_count += other.process_count
        self.distinct_app_kinds.update(other.distinct_app_kinds)
        if other.traffic_source_kind == "observed":
            self.traffic_source_kind = "observed"
        elif other.traffic_source_kind == "projected" and self.traffic_source_kind == "unavailable":
            self.traffic_source_kind = "projected"


def _is_finite(val: float | int | None) -> bool:
    if val is None or isinstance(val, bool):
        return False
    return math.isfinite(float(val))


def _key_delta_ms(prev_key: str, key: str) -> float:
    d = QWERTY_LAYOUT.distance(prev_key, key)
    delta = _DIST_COEFF_MS * d
    if QWERTY_LAYOUT.same_finger(prev_key, key):
        delta += _SAME_FINGER_MS
    elif QWERTY_LAYOUT.same_hand(prev_key, key):
        delta += _SAME_HAND_MS
    delta -= _FAST_BIGRAMS.get((prev_key + key).lower(), 0.0)
    return max(0.0, delta)


def _cognitive_pause_ms(prev_key: str, key: str) -> float:
    if prev_key == "\n":
        return 380.0
    if key == "\n":
        return 160.0
    if prev_key and prev_key in ".!?":
        return 240.0
    if prev_key and prev_key in ",;:":
        return 90.0
    if key == " ":
        return 55.0
    if key.isdigit() or key in "[]\\-=/'`":
        return 65.0
    return 0.0


def _normalise_key_in_memory(raw_key: str | None) -> str | None:
    """Normalise a key identifier in memory solely for geometry/category checks."""
    if not raw_key:
        return None
    low = raw_key.lower()
    if low == "space":
        return " "
    if low in ("enter", "return"):
        return "\n"
    if low == "tab":
        return "\t"
    if low in ("backspace", "bksp", "\b"):
        return "\b"
    if len(low) == 1:
        key, _ = char_to_keys(low)
        return key
    return low


def _parse_app_kind(value: str | None) -> AppKind | None:
    if not value:
        return None
    low = value.strip().lower()
    try:
        return AppKind(low)
    except ValueError:
        pass
    basename = low.replace("/", "\\").rsplit("\\", 1)[-1]
    return _KNOWN_PROCESS_TO_APP.get(basename)


def _opaque_key(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=6).hexdigest()


def _estimate_tremor(
    ts_ms: NDArray[np.float64],
    xs_px: NDArray[np.float64],
    ys_px: NDArray[np.float64],
) -> TremorEstimate | None:
    """Estimate dominant 6-13 Hz vertical tremor peak from a single move burst.

    Uses a degree-5 polynomial detrend over the pre-correction ballistic
    segment (which spans Flash-Hogan minimum-jerk trajectories exactly), then
    evaluates the Hann-windowed FFT peak in ``[6, 13]`` Hz.
    """
    if ts_ms.size < 14 or xs_px.size != ts_ms.size or ys_px.size != ts_ms.size:
        return None
    diffs = np.diff(ts_ms)
    pos_diffs = diffs[diffs > 0.0]
    if pos_diffs.size < 12:
        return None
    median_dt_ms = float(np.median(pos_diffs))
    if median_dt_ms < 2.0 or median_dt_ms > 38.0:
        # Either implausibly dense or below Nyquist for 13 Hz tremor.
        return None
    duration_ms = float(ts_ms[-1] - ts_ms[0])
    if duration_ms < 160.0:
        return None

    # Deduplicate strictly increasing timestamps for interpolation.
    unique_mask = np.concatenate(([True], diffs > 0.0))
    t_u = ts_ms[unique_mask] - ts_ms[0]
    x_u = xs_px[unique_mask]
    y_u = ys_px[unique_mask]
    if t_u.size < 14 or float(t_u[-1]) < 160.0:
        return None

    # Stop before overshoot/correction reversal so WindMouse turns do not leak
    # energy into the 6-13 Hz physiological tremor band.
    dx = float(x_u[-1] - x_u[0])
    dy = float(y_u[-1] - y_u[0])
    chord = math.hypot(dx, dy)
    if chord >= 20.0:
        proj = ((x_u - x_u[0]) * dx + (y_u - y_u[0]) * dy) / chord
        peak_idx_proj = int(np.argmax(proj))
        if peak_idx_proj >= 12:
            t_u = t_u[:peak_idx_proj]
            y_u = y_u[:peak_idx_proj]
    if t_u.size < 12 or float(t_u[-1]) < 150.0:
        return None

    # Degree-5 polynomial spans the ballistic minimum-jerk curve exactly.
    span_t = max(1e-6, float(t_u[-1] - t_u[0]))
    u = (t_u - t_u[0]) / span_t
    coeffs = np.polyfit(u, y_u, 5)
    residual = y_u - np.polyval(coeffs, u)

    fs = 100.0
    dt_s = 1.0 / fs
    n_grid = math.floor(float(t_u[-1]) / 1000.0 * fs) + 1
    if n_grid < 18:
        return None
    t_grid_ms = np.linspace(0.0, (n_grid - 1) * 1000.0 * dt_s, n_grid)
    sig = np.interp(t_grid_ms, t_u - t_u[0], residual)
    if float(np.std(sig)) < 1e-6:
        return None

    window = np.hanning(sig.size)
    win_sum = float(np.sum(window))
    if win_sum <= 1e-9:
        return None
    n_fft = max(256, 1 << (sig.size - 1).bit_length() << 2)
    spec = np.fft.rfft(sig * window, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=dt_s)
    amp_spec = (2.0 / win_sum) * np.abs(spec)

    band = (freqs >= 6.0) & (freqs <= 13.0)
    if not np.any(band):
        return None
    band_indices = np.flatnonzero(band)
    band_amps = amp_spec[band_indices]
    rel_peak = int(np.argmax(band_amps))
    peak_idx = int(band_indices[rel_peak])
    peak_freq = float(freqs[peak_idx])

    # Parabolic sub-bin interpolation.
    if 0 < peak_idx < amp_spec.size - 1:
        a_l = float(amp_spec[peak_idx - 1])
        a_c = float(amp_spec[peak_idx])
        a_r = float(amp_spec[peak_idx + 1])
        denom = a_l - 2.0 * a_c + a_r
        if abs(denom) > 1e-12:
            df = float(freqs[1] - freqs[0])
            shift = max(-0.5, min(0.5, 0.5 * (a_l - a_r) / denom))
            peak_freq = float(freqs[peak_idx] + shift * df)

    peak_amp = float(amp_spec[peak_idx])
    mean_band = float(np.mean(band_amps))
    hi_band = (freqs >= 14.0) & (freqs <= 30.0)
    noise_floor = float(np.median(amp_spec[hi_band])) if np.any(hi_band) else mean_band
    snr = peak_amp / max(1e-6, noise_floor)
    # Subtract broadband noise floor estimate in quadrature for cleaner amplitude.
    clean_amp = math.sqrt(max(0.0, peak_amp * peak_amp - noise_floor * noise_floor))
    if not (math.isfinite(clean_amp) and math.isfinite(peak_freq) and math.isfinite(snr)):
        return None
    return TremorEstimate(
        amplitude_px=clean_amp,
        frequency_hz=max(6.0, min(13.0, peak_freq)),
        snr=snr,
    )


def _analyse_burst(
    points: list[tuple[float, float, float]],
    features: ExtractedFeatures,
    target_width_px: float = 120.0,
) -> None:
    """Compute Fitts, curvature, overshoot, and tremor stats for a move burst."""
    if len(points) < 2:
        return
    t0, x0, y0 = points[0]
    t1, x1, y1 = points[-1]
    dt_ms = t1 - t0
    chord = math.hypot(x1 - x0, y1 - y0)
    if not (_is_finite(dt_ms) and _is_finite(chord)) or dt_ms <= 0.0:
        features.bump_dropped("pointer_burst")
        return
    if chord < 15.0 or dt_ms < 40.0 or dt_ms > 3000.0:
        return

    ux = (x1 - x0) / chord
    uy = (y1 - y0) / chord
    px_u, py_u = -uy, ux

    path_len = 0.0
    max_lat = 0.0
    max_proj = 0.0
    turn_sum = 0.0
    prev_ang: float | None = None
    for i in range(1, len(points)):
        dx = points[i][1] - points[i - 1][1]
        dy = points[i][2] - points[i - 1][2]
        seg = math.hypot(dx, dy)
        path_len += seg
        if seg > 0.5:
            ang = math.atan2(dy, dx)
            if prev_ang is not None:
                d_ang = ang - prev_ang
                while d_ang > math.pi:
                    d_ang -= 2.0 * math.pi
                while d_ang < -math.pi:
                    d_ang += 2.0 * math.pi
                turn_sum += abs(d_ang)
            prev_ang = ang
        rx = points[i][1] - x0
        ry = points[i][2] - y0
        lat = abs(rx * px_u + ry * py_u)
        if lat > max_lat:
            max_lat = lat
        proj = rx * ux + ry * uy
        if proj > max_proj:
            max_proj = proj

    if path_len > 0.0 and chord > 0.0:
        ratio = path_len / chord
        if _is_finite(ratio) and 0.99 <= ratio <= 10.0:
            features.curvature_ratio.append(ratio)
        lat_norm = max_lat / chord
        if _is_finite(lat_norm) and 0.0 <= lat_norm <= 5.0:
            features.max_lateral_norm.append(lat_norm)
        curv = turn_sum / path_len
        if _is_finite(curv) and 0.0 <= curv <= 2.0:
            features.curvature_rad_per_px.append(curv)

    if chord > 60.0:
        overshot = 1 if (max_proj - chord) > 1.0 else 0
        features.overshoot_flags.append(overshot)

    features.fitts_points.append(
        FittsPoint(
            distance_px=chord,
            target_width_px=max(4.0, target_width_px),
            duration_ms=dt_ms,
        )
    )

    if len(points) >= 14:
        ts_arr = np.fromiter((p[0] for p in points), dtype=np.float64, count=len(points))
        xs_arr = np.fromiter((p[1] for p in points), dtype=np.float64, count=len(points))
        ys_arr = np.fromiter((p[2] for p in points), dtype=np.float64, count=len(points))
        est = _estimate_tremor(ts_arr, xs_arr, ys_arr)
        if est is not None:
            features.tremor_estimates.append(est)


def _record_hourly_window(features: ExtractedFeatures, start_dt: datetime, end_dt: datetime) -> None:
    if end_dt <= start_dt:
        return
    total_h = (end_dt - start_dt).total_seconds() / 3600.0
    if not _is_finite(total_h) or total_h <= 0.0:
        return
    features.total_span_hours += total_h
    features.work_days_observed.add(start_dt.weekday())
    # Mark observed hour bins (capped at 720h to guard against corrupted timestamps).
    steps = min(720, max(1, math.ceil(total_h)))
    base_hour = start_dt.hour
    for idx in range(steps):
        features.observed_hours_24h[(base_hour + idx) % 24] += 1


def extract_plan_features(
    plan: RunPlan,
    *,
    desktop: tuple[int, int] = (1920, 1080),
) -> ExtractedFeatures:
    """Extract aggregate, privacy-safe features from a :class:`RunPlan`.

    Note: ``ev.text`` and ``TimelineEvent.detail`` are never read or retained.
    Key strings are inspected strictly in memory to compute physical QWERTY
    reach distance and modifier/backspace counts, then discarded.
    """
    feats = ExtractedFeatures(session_count=1, source_formats=["plan"])
    w, h = float(desktop[0]), float(desktop[1])

    # Sort safely without mutating caller's plan.
    valid_inputs: list[InputEvent] = []
    for ev in plan.inputs:
        if not _is_finite(ev.t_ms) or ev.t_ms < 0.0:
            feats.bump_dropped("invalid_timestamp")
            continue
        valid_inputs.append(ev)
    valid_inputs.sort(key=lambda e: e.t_ms)

    # -- keyboard ----------------------------------------------------------
    last_down_t: float | None = None
    last_key_norm: str | None = None
    in_backspace_run = False
    burst_intervals: list[float] = []

    for ev in valid_inputs:
        if ev.kind is not InputKind.KEY_DOWN:
            continue
        key_norm = _normalise_key_in_memory(ev.key)
        if key_norm in _MODIFIERS:
            continue
        if key_norm == "\b":
            feats.backspace_count += 1
            if not in_backspace_run:
                feats.backspace_runs += 1
                in_backspace_run = True
            last_down_t = None
            last_key_norm = None
            continue
        in_backspace_run = False
        feats.typed_char_count += 1
        if last_down_t is not None:
            gap = ev.t_ms - last_down_t
            if not _is_finite(gap):
                feats.bump_dropped("key_interval_ms")
            elif 5.0 < gap < 3000.0:
                feats.key_interval_ms.append(gap)
                burst_intervals.append(gap)
                if last_key_norm is not None and key_norm is not None:
                    extra = _key_delta_ms(last_key_norm, key_norm)
                    pause = _cognitive_pause_ms(last_key_norm, key_norm)
                    feats.digraph_samples.append(
                        DigraphSample(extra_ms=extra, pause_ms=pause, interval_ms=gap)
                    )
            else:
                feats.bump_dropped("key_interval_ms")
        else:
            if len(burst_intervals) >= 5:
                mean_gap = sum(burst_intervals) / len(burst_intervals)
                if mean_gap > 0:
                    feats.estimated_wpm_samples.append(60_000.0 / (mean_gap * 5.0))
            burst_intervals = []
        last_down_t = ev.t_ms
        last_key_norm = key_norm

    if len(burst_intervals) >= 5:
        mean_gap = sum(burst_intervals) / len(burst_intervals)
        if mean_gap > 0:
            feats.estimated_wpm_samples.append(60_000.0 / (mean_gap * 5.0))

    # -- pointer -----------------------------------------------------------
    prev_move: tuple[float, float, float] | None = None
    down_at: float | None = None
    burst_points: list[tuple[float, float, float]] = []

    def flush_burst() -> None:
        nonlocal burst_points
        if burst_points:
            _analyse_burst(burst_points, feats)
            burst_points = []

    for ev in valid_inputs:
        if ev.kind is InputKind.MOUSE_MOVE:
            if not (_is_finite(ev.x) and _is_finite(ev.y)):
                feats.bump_dropped("pointer_move")
                continue
            assert ev.x is not None and ev.y is not None
            px, py = ev.x * w, ev.y * h
            if prev_move is not None:
                dt_ms = ev.t_ms - prev_move[2]
                if dt_ms > 250.0:
                    flush_burst()
                elif dt_ms > 0.0:
                    dist = math.dist((px, py), (prev_move[0], prev_move[1]))
                    speed = dist / (dt_ms / 1000.0)
                    if _is_finite(speed) and 0.0 < speed <= 6000.0:
                        feats.pointer_speed_px_s.append(speed)
                    else:
                        feats.bump_dropped("pointer_speed_px_s")
            burst_points.append((ev.t_ms, px, py))
            prev_move = (px, py, ev.t_ms)
        elif ev.kind is InputKind.MOUSE_DOWN:
            flush_burst()
            prev_move = None
            down_at = ev.t_ms
        elif ev.kind is InputKind.MOUSE_UP:
            if down_at is not None:
                dwell = ev.t_ms - down_at
                if _is_finite(dwell) and 5.0 < dwell < 800.0:
                    feats.click_dwell_ms.append(dwell)
                else:
                    feats.bump_dropped("click_dwell_ms")
                down_at = None
        elif ev.kind in (InputKind.KEY_DOWN, InputKind.APP_SWITCH, InputKind.APP_LAUNCH):
            flush_burst()
            prev_move = None
    flush_burst()

    # -- timeline events (never reading .detail!) --------------------------
    valid_events = [te for te in plan.events if _is_finite(te.t_ms) and te.t_ms >= 0.0]
    if len(valid_events) < len(plan.events):
        feats.bump_dropped("invalid_timeline_ts", len(plan.events) - len(valid_events))
    valid_events.sort(key=lambda e: e.t_ms)

    typo_events = 0
    detected_events = 0
    corrected_events = 0
    task_started: dict[str, float] = {}
    last_app_t: float | None = None
    last_app_kind: AppKind | None = None
    lunch_started_t: float | None = None
    lunch_total_s = 0.0
    last_focus_boundary_t = 0.0
    launch_times_s: list[float] = []
    network_times_s: list[float] = []
    activity_times_ms: list[float] = []
    saw_timeline_app = False

    for te in valid_events:
        if te.kind == "typo":
            typo_events += 1
            if bool(te.payload.get("detected", False)):
                detected_events += 1
            if bool(te.payload.get("corrected", False)):
                corrected_events += 1
        elif te.kind == "task_start":
            raw_key = str(te.payload.get("template", ""))
            # Opaque hash only; template strings are never retained.
            key = _opaque_key(raw_key) if raw_key else _opaque_key(f"idx:{te.t_ms}")
            task_started[key] = te.t_ms
            activity_times_ms.append(te.t_ms)
        elif te.kind == "task_end":
            raw_key = str(te.payload.get("template", ""))
            key = _opaque_key(raw_key) if raw_key else ""
            start_t = task_started.pop(key, None)
            if start_t is None and len(task_started) == 1:
                _, start_t = task_started.popitem()
            if start_t is not None:
                dur_s = (te.t_ms - start_t) / 1000.0
                if _is_finite(dur_s) and 1.0 <= dur_s <= 14_400.0:
                    feats.task_duration_s.append(dur_s)
                else:
                    feats.bump_dropped("task_duration_s")
        elif te.kind in ("app_launch", "app_focus", "app_switch"):
            saw_timeline_app = True
            kind = _parse_app_kind(str(te.payload.get("app", "")))
            if last_app_t is not None:
                dwell_s = (te.t_ms - last_app_t) / 1000.0
                if _is_finite(dwell_s) and 0.5 < dwell_s < 7200.0:
                    feats.app_dwell_s.append(dwell_s)
                    if last_app_kind is not None:
                        feats.app_dwell_by_kind[last_app_kind].append(dwell_s)
                else:
                    feats.bump_dropped("app_dwell_s")
            if kind is not None:
                feats.app_counts_by_kind[kind] += 1
                feats.distinct_app_kinds.add(kind)
            if te.kind == "app_launch":
                launch_times_s.append(te.t_ms / 1000.0)
                if kind is AppKind.BROWSER:
                    network_times_s.append(te.t_ms / 1000.0 + 2.5)
            else:
                feats.app_switch_count += 1
            last_app_t = te.t_ms
            last_app_kind = kind
            activity_times_ms.append(te.t_ms)
        elif te.kind == "distraction":
            feats.distraction_count += 1
            gap_min = (te.t_ms - last_focus_boundary_t) / 60_000.0
            if _is_finite(gap_min) and 1.0 <= gap_min <= 240.0:
                feats.attention_span_minutes.append(gap_min)
            last_focus_boundary_t = te.t_ms
            activity_times_ms.append(te.t_ms)
        elif te.kind == "lunch":
            lunch_started_t = te.t_ms
            dt_lunch = plan.started_at + _td_ms(te.t_ms)
            feats.lunch_start_minutes.append(dt_lunch.hour * 60.0 + dt_lunch.minute)
            last_focus_boundary_t = te.t_ms
        elif lunch_started_t is not None and te.kind in ("task_start", "app_focus", "reading"):
            dur_min = (te.t_ms - lunch_started_t) / 60_000.0
            if 10.0 <= dur_min <= 120.0:
                feats.lunch_durations_min.append(dur_min)
                lunch_total_s += dur_min * 60.0
            lunch_started_t = None

    # Fallback: read app transitions from InputEvent stream if TimelineEvents lacked them.
    if not saw_timeline_app:
        last_input_app_t: float | None = None
        last_input_app_kind: AppKind | None = None
        for ev in valid_inputs:
            if ev.kind not in (InputKind.APP_LAUNCH, InputKind.APP_SWITCH):
                continue
            kind = _parse_app_kind(ev.app)
            if last_input_app_t is not None:
                dwell_s = (ev.t_ms - last_input_app_t) / 1000.0
                if _is_finite(dwell_s) and 0.5 < dwell_s < 7200.0:
                    feats.app_dwell_s.append(dwell_s)
                    if last_input_app_kind is not None:
                        feats.app_dwell_by_kind[last_input_app_kind].append(dwell_s)
            if kind is not None:
                feats.app_counts_by_kind[kind] += 1
                feats.distinct_app_kinds.add(kind)
            if ev.kind is InputKind.APP_LAUNCH:
                launch_times_s.append(ev.t_ms / 1000.0)
                if kind is AppKind.BROWSER:
                    network_times_s.append(ev.t_ms / 1000.0 + 2.5)
            else:
                feats.app_switch_count += 1
            last_input_app_t = ev.t_ms
            last_input_app_kind = kind

    # Typo attribution.
    if typo_events > 0 and feats.typed_char_count > 0:
        feats.typo_count = typo_events
        feats.detected_typo_count = detected_events
        feats.corrected_typo_count = corrected_events
        feats.typo_source = "timeline_events"
    elif feats.backspace_runs > 0 and feats.typed_char_count >= 20:
        feats.typo_count = feats.backspace_runs
        feats.detected_typo_count = feats.backspace_runs
        feats.corrected_typo_count = feats.backspace_runs
        feats.typo_source = "backspace_proxy"

    # Process / network inter-arrival projection from app launches.
    launch_times_s.sort()
    network_times_s.sort()
    if launch_times_s:
        feats.traffic_source_kind = "projected"
        feats.process_count += len(launch_times_s)
        for i in range(1, len(launch_times_s)):
            gap_s = launch_times_s[i] - launch_times_s[i - 1]
            if _is_finite(gap_s) and gap_s >= 0.0:
                feats.process_interval_s.append(gap_s)
    for i in range(1, len(network_times_s)):
        gap_s = network_times_s[i] - network_times_s[i - 1]
        if _is_finite(gap_s) and gap_s >= 0.0:
            feats.network_interval_s.append(gap_s)

    # Temporal histograms and active hours (aware timestamps normalised to UTC).
    started_utc = plan.started_at.astimezone(timezone.utc) if plan.started_at.tzinfo else plan.started_at
    finished_utc = plan.finished_at.astimezone(timezone.utc) if plan.finished_at.tzinfo else plan.finished_at
    span_s = max(0.0, (finished_utc - started_utc).total_seconds())
    if _is_finite(span_s) and span_s > 0.0:
        _record_hourly_window(feats, started_utc, finished_utc)
        active_s = max(0.0, span_s - lunch_total_s)
        active_h = active_s / 3600.0
        feats.total_active_hours += active_h
        if launch_times_s and active_h > 0.0:
            feats.processes_per_hour.append(len(launch_times_s) / active_h)
        feats.work_start_minutes.append(started_utc.hour * 60.0 + started_utc.minute)
        feats.work_end_minutes.append(finished_utc.hour * 60.0 + finished_utc.minute)

    # Bin non-move input events (or timeline events) into 24h UTC activity histogram.
    if valid_inputs:
        for ev in valid_inputs:
            if ev.kind is InputKind.MOUSE_MOVE:
                continue
            dt = started_utc + _td_ms(ev.t_ms)
            feats.hourly_activity_counts[dt.hour] += 1.0
    else:
        for t_ms in activity_times_ms:
            dt = started_utc + _td_ms(t_ms)
            feats.hourly_activity_counts[dt.hour] += 1.0

    return feats


def _td_ms(ms: float) -> Any:
    from datetime import timedelta

    return timedelta(milliseconds=ms)


def extract_telemetry_features_for_fit(
    events: Sequence[TelemetryEvent],
    *,
    source_format: str = "telemetry",
) -> ExtractedFeatures:
    """Extract aggregate, privacy-safe features from normalised ``TelemetryEvent``s.

    Only timestamps, known ``AppKind`` mappings, and Sysmon/Security event IDs
    are used.  Command lines, usernames, hostnames, URLs, IPs, and raw payloads
    are never read or stored.  Timezone-aware timestamps are converted to UTC
    before bucketing ``work_days_observed``, ``work_start_minutes``,
    ``work_end_minutes``, and ``hourly_activity_counts``; naive timestamps are
    used as-is.
    """
    feats = ExtractedFeatures(session_count=1 if events else 0, source_formats=[source_format])
    if not events:
        return feats

    ordered = sorted(events, key=lambda e: e.ts.astimezone(timezone.utc) if e.ts.tzinfo else e.ts)
    processes = [
        e
        for e in ordered
        if (e.channel is Channel.SYSMON and e.event_id == 1)
        or (e.channel is Channel.SECURITY and e.event_id == 4688)
    ]
    networks = [e for e in ordered if e.channel is Channel.SYSMON and e.event_id in (3, 22)]

    for i in range(1, len(processes)):
        gap_s = (processes[i].ts - processes[i - 1].ts).total_seconds()
        if _is_finite(gap_s) and gap_s >= 0.0:
            feats.process_interval_s.append(gap_s)
        else:
            feats.bump_dropped("process_interval_s")

    for i in range(1, len(networks)):
        gap_s = (networks[i].ts - networks[i - 1].ts).total_seconds()
        if _is_finite(gap_s) and gap_s >= 0.0:
            feats.network_interval_s.append(gap_s)
        else:
            feats.bump_dropped("network_interval_s")

    if processes:
        feats.traffic_source_kind = "observed"
        feats.process_count = len(processes)
        span_s = max(0.0, (processes[-1].ts - processes[0].ts).total_seconds())
        if span_s > 0.0:
            feats.processes_per_hour.append(len(processes) / (span_s / 3600.0))

    # Map only known AppKind executables; unknown process names are ignored.
    last_app_ts: datetime | None = None
    last_app_kind: AppKind | None = None
    for proc in processes:
        kind = _parse_app_kind(proc.process_name)
        if last_app_ts is not None:
            dwell_s = (proc.ts - last_app_ts).total_seconds()
            if _is_finite(dwell_s) and 0.5 < dwell_s < 7200.0:
                feats.app_dwell_s.append(dwell_s)
                if last_app_kind is not None:
                    feats.app_dwell_by_kind[last_app_kind].append(dwell_s)
        if kind is not None:
            feats.app_counts_by_kind[kind] += 1
            feats.distinct_app_kinds.add(kind)
            if last_app_kind is not None and kind is not last_app_kind:
                feats.app_switch_count += 1
        last_app_ts = proc.ts
        last_app_kind = kind

    # Group by UTC day for active hours & circadian intensity (naive timestamps used as-is).
    by_day: dict[Any, list[datetime]] = defaultdict(list)
    for ev in ordered:
        ts_utc = ev.ts.astimezone(timezone.utc) if ev.ts.tzinfo else ev.ts
        by_day[ts_utc.date()].append(ts_utc)
        feats.hourly_activity_counts[ts_utc.hour] += 1.0

    for day_times in by_day.values():
        day_times.sort()
        start_dt, end_dt = day_times[0], day_times[-1]
        feats.work_days_observed.add(start_dt.weekday())
        feats.work_start_minutes.append(start_dt.hour * 60.0 + start_dt.minute)
        feats.work_end_minutes.append(end_dt.hour * 60.0 + end_dt.minute)
        span_h = max(0.0, (end_dt - start_dt).total_seconds() / 3600.0)
        if span_h > 0.0:
            _record_hourly_window(feats, start_dt, end_dt)
            feats.total_active_hours += span_h

    return feats


def extract_features(
    source: RunPlan | Sequence[RunPlan] | Sequence[TelemetryEvent],
    *,
    desktop: tuple[int, int] = (1920, 1080),
) -> ExtractedFeatures:
    """Unified extractor accepting one or more ``RunPlan``s or ``TelemetryEvent``s."""
    if isinstance(source, RunPlan):
        return extract_plan_features(source, desktop=desktop)
    items = list(source)
    if not items:
        return ExtractedFeatures()
    if all(isinstance(x, RunPlan) for x in items):
        combined = ExtractedFeatures()
        for item in items:
            assert isinstance(item, RunPlan)
            combined.merge(extract_plan_features(item, desktop=desktop))
        return combined
    if all(isinstance(x, TelemetryEvent) for x in items):
        events: list[TelemetryEvent] = [x for x in items if isinstance(x, TelemetryEvent)]
        return extract_telemetry_features_for_fit(events)
    raise TypeError(
        "extract_features expects a RunPlan, a sequence of RunPlans, "
        "or a sequence of TelemetryEvents"
    )
