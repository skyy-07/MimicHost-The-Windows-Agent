"""Versioned persona calibration profile, provenance, and consent gate.

A :class:`PersonaProfile` captures *aggregate* timing, cadence, pointer,
application-usage, and circadian statistics fitted from consented telemetry.
It deliberately forbids storing raw user content (typed text, keystroke
characters, window titles, URLs, command lines, usernames, or hostnames).

See ``docs/RESPONSIBLE_USE.md`` for authorisation and data-handling rules.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mimichost.models import (
    DEFAULT_APPS,
    AppKind,
    AppProfile,
    Chronotype,
    Persona,
    Role,
    Seniority,
    clamp,
)

__all__ = [
    "CALIBRATION_BOUNDS",
    "FALLBACK_DEFAULTS",
    "FORBIDDEN_CONTENT_KEYS",
    "POLICY_REFERENCE",
    "SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_MAJOR",
    "AppUsageFit",
    "CalibrationBounds",
    "ConsentRecord",
    "ConsentRequiredError",
    "FeatureSummary",
    "FitDiagnostic",
    "KinematicParameters",
    "PersonaProfile",
    "ProfileVersionError",
    "Provenance",
    "TemporalSummary",
    "TrafficSummary",
    "anonymise_source_id",
    "load_profile",
    "save_profile",
    "validate_no_raw_content_keys",
]

SCHEMA_VERSION = "1.0.0"
SUPPORTED_SCHEMA_MAJOR = 1
POLICY_REFERENCE = "docs/RESPONSIBLE_USE.md"

_SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")

#: Field names that must never appear anywhere in a persisted profile artifact.
FORBIDDEN_CONTENT_KEYS: frozenset[str] = frozenset(
    {
        "text",
        "raw_text",
        "typed_text",
        "final_text",
        "key",
        "keys",
        "keystroke",
        "keystrokes",
        "bigram",
        "bigrams",
        "digraph",
        "digraphs",
        "char",
        "chars",
        "character",
        "characters",
        "intended",
        "actual",
        "title",
        "window_title",
        "window_titles",
        "url",
        "urls",
        "domain",
        "domains",
        "uri",
        "command_line",
        "cmdline",
        "parent_command_line",
        "user",
        "username",
        "email",
        "host",
        "hostname",
        "ip",
        "destination_ip",
        "destination_hostname",
        "target_filename",
        "target_object",
        "image",
        "parent_image",
        "executable",
        "raw",
        "detail",
        "display_name",
    }
)


class ConsentRequiredError(PermissionError):
    """Raised when calibration is attempted without explicit consent metadata."""


class ProfileVersionError(ValueError):
    """Raised when a profile schema version is missing, malformed, or incompatible."""


class CalibrationBounds(BaseModel):
    """Explicit valid range for a calibrated scalar parameter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    low: float
    high: float

    @model_validator(mode="after")
    def _ordered(self) -> CalibrationBounds:
        if self.low > self.high:
            raise ValueError(f"low ({self.low}) must be <= high ({self.high})")
        return self

    def clamp(self, value: float) -> tuple[float, bool]:
        clamped = clamp(value, self.low, self.high)
        return clamped, (clamped != value)


#: Bounds aligned with :class:`mimichost.models.Persona` validators.
CALIBRATION_BOUNDS: dict[str, CalibrationBounds] = {
    "baseline_wpm": CalibrationBounds(low=15.0, high=170.0),
    "keyboard_intercept_ms": CalibrationBounds(low=25.0, high=900.0),
    "digraph_sigma": CalibrationBounds(low=0.06, high=0.95),
    "typo_rate": CalibrationBounds(low=0.0, high=0.2),
    "typo_detection_rate": CalibrationBounds(low=0.0, high=1.0),
    "fitts_a_ms": CalibrationBounds(low=40.0, high=260.0),
    "fitts_b_ms": CalibrationBounds(low=60.0, high=260.0),
    "tremor_amplitude": CalibrationBounds(low=0.0, high=3.0),
    "tremor_frequency_hz": CalibrationBounds(low=6.0, high=13.0),
    "overshoot_rate": CalibrationBounds(low=0.0, high=0.6),
    "click_dwell_min_ms": CalibrationBounds(low=20.0, high=300.0),
    "click_dwell_max_ms": CalibrationBounds(low=30.0, high=500.0),
    "distraction_rate_per_hour": CalibrationBounds(low=0.0, high=12.0),
    "attention_span_minutes": CalibrationBounds(low=4.0, high=120.0),
    "fatigue_per_hour": CalibrationBounds(low=0.0, high=0.3),
    "lunch_minutes": CalibrationBounds(low=20.0, high=90.0),
    "app_weight": CalibrationBounds(low=0.05, high=10.0),
    "app_dwell_s": CalibrationBounds(low=1.0, high=7200.0),
}

#: Fallback defaults used when a feature is missing, sparse, or degenerate.
FALLBACK_DEFAULTS: dict[str, Any] = {
    "baseline_wpm": 52.0,
    "keyboard_intercept_ms": 175.0,
    "digraph_sigma": 0.26,
    "typo_rate": 0.017,
    "typo_detection_rate": 0.82,
    "fitts_a_ms": 118.0,
    "fitts_b_ms": 132.0,
    "tremor_amplitude": 0.55,
    "tremor_frequency_hz": 9.4,
    "overshoot_rate": 0.14,
    "click_dwell_ms": (64.0, 132.0),
    "distraction_rate_per_hour": 2.4,
    "attention_span_minutes": 23.0,
    "fatigue_per_hour": 0.055,
    "chronotype": Chronotype.INTERMEDIATE,
    "work_start": time(8, 45),
    "work_end": time(17, 30),
    "work_days": (0, 1, 2, 3, 4),
    "lunch_start": time(12, 30),
    "lunch_minutes": 42,
}


class ConsentRecord(BaseModel):
    """Explicit authorisation record required before any fitting runs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    consent_ref: str = Field(min_length=1, max_length=128)
    acknowledged_responsible_use: bool
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    policy_ref: str = POLICY_REFERENCE
    scope: Literal["aggregate_timing_only"] = "aggregate_timing_only"

    @field_validator("consent_ref")
    @classmethod
    def _clean_ref(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("consent_ref must not be empty or whitespace")
        if any(ch in cleaned for ch in ("\n", "\r", "\x00")):
            raise ValueError("consent_ref must be a single-line identifier")
        return cleaned

    @model_validator(mode="after")
    def _require_ack(self) -> ConsentRecord:
        if not self.acknowledged_responsible_use:
            raise ValueError(
                f"explicit consent acknowledgement is required (see {POLICY_REFERENCE})"
            )
        return self


class Provenance(BaseModel):
    """Lineage, consent, and sample-count metadata stored with the profile."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str = Field(min_length=1, max_length=128)
    source_formats: tuple[str, ...] = ()
    session_count: int = Field(default=1, ge=0)
    consent: ConsentRecord
    sample_counts: dict[str, int] = Field(default_factory=dict)
    dropped_counts: dict[str, int] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    calibrator_version: str = SCHEMA_VERSION
    retained_features: tuple[str, ...] = (
        "aggregate_timing_and_cadence",
        "fitts_and_tremor_parameters",
        "known_app_kind_dwell_and_weights",
        "hourly_circadian_intensity_curve",
        "task_duration_quantiles",
        "process_and_network_interarrival_stats",
    )
    excluded_content: tuple[str, ...] = (
        "raw_typed_text",
        "keystroke_characters_and_bigrams",
        "window_titles",
        "urls_and_domains",
        "command_lines",
        "usernames_and_hostnames",
        "file_paths_and_ip_addresses",
    )


class FitDiagnostic(BaseModel):
    """Per-parameter fit quality, confidence, bounds, and fallback metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    parameter: str
    value: float | tuple[float, float] | str
    method: str
    sample_count: int = Field(ge=0)
    dropped_count: int = Field(default=0, ge=0)
    used_fallback: bool = False
    fallback_reason: str | None = None
    clamped: bool = False
    bounds: tuple[float, float] | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    ci_95: tuple[float, float] | None = None
    goodness_of_fit: dict[str, float] = Field(default_factory=dict)

    @field_validator("confidence")
    @classmethod
    def _finite_conf(cls, v: float) -> float:
        if not math.isfinite(v):
            return 0.0
        return v


class FeatureSummary(BaseModel):
    """Privacy-safe numeric summary of an extracted 1-D feature distribution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    feature: str
    n: int = Field(ge=0)
    dropped: int = Field(default=0, ge=0)
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    p05: float | None = None
    p25: float | None = None
    p75: float | None = None
    p95: float | None = None
    source_kind: Literal["observed", "projected", "proxy", "unavailable"] = "observed"


class KinematicParameters(BaseModel):
    """Calibrated motor-model constants mapped directly onto kinematics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline_wpm: float = Field(default=52.0, gt=10, lt=180)
    keyboard_intercept_ms: float = Field(default=175.0, ge=25.0, le=900.0)
    digraph_sigma: float = Field(default=0.26, gt=0.05, lt=1.0)
    typo_rate: float = Field(default=0.017, ge=0.0, le=0.2)
    typo_detection_rate: float = Field(default=0.82, ge=0.0, le=1.0)
    repair_rate: float = Field(default=0.82, ge=0.0, le=1.0)
    fitts_a_ms: float = Field(default=118.0, ge=40.0, le=260.0)
    fitts_b_ms: float = Field(default=132.0, ge=60.0, le=260.0)
    tremor_amplitude: float = Field(default=0.55, ge=0.0, le=3.0)
    tremor_frequency_hz: float = Field(default=9.4, ge=6.0, le=13.0)
    overshoot_rate: float = Field(default=0.14, ge=0.0, le=0.6)
    click_dwell_ms: tuple[float, float] = (64.0, 132.0)

    @field_validator("click_dwell_ms")
    @classmethod
    def _valid_dwell(cls, v: tuple[float, float]) -> tuple[float, float]:
        lo, hi = v
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0 or hi < lo:
            raise ValueError(f"invalid click_dwell_ms range: {v}")
        return (lo, hi)


class AppUsageFit(BaseModel):
    """Aggregate usage weight and dwell distribution for a known ``AppKind``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: AppKind
    weight: float = Field(gt=0.0)
    dwell_seconds: tuple[float, float]
    sample_count: int = Field(ge=0)
    used_fallback: bool = False

    @field_validator("dwell_seconds")
    @classmethod
    def _valid_dwell(cls, v: tuple[float, float]) -> tuple[float, float]:
        lo, hi = v
        if lo <= 0 or hi < lo:
            raise ValueError(f"invalid dwell_seconds range: {v}")
        return (lo, hi)


class TemporalSummary(BaseModel):
    """Active schedule, circadian curve, attention span, and distraction rate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chronotype: Chronotype = Chronotype.INTERMEDIATE
    work_start: str = "08:45"
    work_end: str = "17:30"
    work_days: tuple[int, ...] = (0, 1, 2, 3, 4)
    lunch_start: str = "12:30"
    lunch_minutes: int = Field(default=42, ge=20, le=90)
    fatigue_per_hour: float = Field(default=0.055, ge=0.0, le=0.3)
    distraction_rate_per_hour: float = Field(default=2.4, ge=0.0, le=12.0)
    attention_span_minutes: float = Field(default=23.0, gt=3.0, le=120.0)
    app_switches_per_hour: float | None = Field(default=None, ge=0.0)
    #: Normalised hourly activity intensity across hours 0..23 (sums to ~1 when populated).
    #: Aware timestamps are converted to UTC before bucketing; naive timestamps use their wall clock as-is.
    circadian_curve_24h: tuple[float, ...] = Field(default_factory=lambda: tuple(0.0 for _ in range(24)))
    observed_hours_24h: tuple[int, ...] = Field(default_factory=lambda: tuple(0 for _ in range(24)))

    @field_validator("circadian_curve_24h", "observed_hours_24h")
    @classmethod
    def _len_24(cls, v: tuple[Any, ...]) -> tuple[Any, ...]:
        if len(v) != 24:
            raise ValueError("hourly circadian vectors must have length 24")
        return v

    @field_validator("work_start", "work_end", "lunch_start")
    @classmethod
    def _valid_hhmm(cls, v: str) -> str:
        time.fromisoformat(v)
        return v

    @field_validator("work_days")
    @classmethod
    def _valid_days(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v or any(d < 0 or d > 6 for d in v):
            raise ValueError("work_days must be non-empty entries in 0..6")
        return v


class TrafficSummary(BaseModel):
    """Diagnostic-only aggregate process/network arrival statistics.

    Informational in v1: these summaries are recorded for inspection and fit
    diagnostics only and are not consumed by ``to_persona()``,
    ``SimulationRunner``, ``plan_to_telemetry()``, or ``export-telemetry``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    process_interval_s: FeatureSummary | None = None
    network_interval_s: FeatureSummary | None = None
    processes_per_hour: float | None = Field(default=None, ge=0.0)
    distinct_app_kinds: int = Field(default=0, ge=0)


class PersonaProfile(BaseModel):
    """Versioned, privacy-preserving calibrated persona artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = SCHEMA_VERSION
    persona_id: str = Field(min_length=1, max_length=64)
    role: Role = Role.FINANCE
    seniority: Seniority = Seniority.MID
    kinematics: KinematicParameters = Field(default_factory=KinematicParameters)
    temporal: TemporalSummary = Field(default_factory=TemporalSummary)
    apps: tuple[AppUsageFit, ...] = ()
    traffic: TrafficSummary = Field(default_factory=TrafficSummary)
    #: Informational diagnostic summaries (includes pointer speed/curvature and task duration quantiles,
    #: which are not consumed by kinematics or simulation in v1).
    features: dict[str, FeatureSummary] = Field(default_factory=dict)
    diagnostics: dict[str, FitDiagnostic] = Field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    provenance: Provenance

    @field_validator("schema_version")
    @classmethod
    def _check_schema_version(cls, v: str) -> str:
        match = _SEMVER_RE.match(v.strip())
        if match is None:
            raise ProfileVersionError(
                f"invalid schema_version {v!r}; expected semantic version X.Y.Z"
            )
        major = int(match.group(1))
        if major != SUPPORTED_SCHEMA_MAJOR:
            raise ProfileVersionError(
                f"incompatible persona profile schema_version {v!r} "
                f"(supported major: {SUPPORTED_SCHEMA_MAJOR}.x.x)"
            )
        return v.strip()

    @model_validator(mode="after")
    def _check_clean_keys(self) -> PersonaProfile:
        # Ensure dynamic dict keys never mimic raw content fields.
        for key in (*self.features, *self.diagnostics, *self.provenance.sample_counts):
            if key.lower() in FORBIDDEN_CONTENT_KEYS:
                raise ValueError(f"forbidden raw content key in profile: {key!r}")
        return self

    def to_persona(
        self,
        *,
        persona_id: str | None = None,
        display_name: str = "Calibrated Persona",
        role: Role | None = None,
        seniority: Seniority | None = None,
    ) -> Persona:
        """Materialise a runnable :class:`mimichost.models.Persona`."""
        app_overrides = {a.kind: a for a in self.apps}
        apps: list[AppProfile] = []
        for default_app in DEFAULT_APPS:
            override = app_overrides.get(default_app.kind)
            if override is not None:
                apps.append(
                    default_app.model_copy(
                        update={
                            "weight": override.weight,
                            "dwell_seconds": override.dwell_seconds,
                        }
                    )
                )
            else:
                apps.append(default_app)

        return Persona(
            persona_id=persona_id or self.persona_id,
            display_name=display_name,
            role=role or self.role,
            seniority=seniority or self.seniority,
            department="Calibrated",
            chronotype=self.temporal.chronotype,
            work_start=time.fromisoformat(self.temporal.work_start),
            work_end=time.fromisoformat(self.temporal.work_end),
            work_days=self.temporal.work_days,
            lunch_start=time.fromisoformat(self.temporal.lunch_start),
            lunch_minutes=self.temporal.lunch_minutes,
            baseline_wpm=self.kinematics.baseline_wpm,
            keyboard_intercept_ms=self.kinematics.keyboard_intercept_ms,
            digraph_sigma=self.kinematics.digraph_sigma,
            typo_rate=self.kinematics.typo_rate,
            typo_detection_rate=self.kinematics.typo_detection_rate,
            fitts_a_ms=self.kinematics.fitts_a_ms,
            fitts_b_ms=self.kinematics.fitts_b_ms,
            tremor_amplitude=self.kinematics.tremor_amplitude,
            tremor_frequency_hz=self.kinematics.tremor_frequency_hz,
            overshoot_rate=self.kinematics.overshoot_rate,
            click_dwell_ms=self.kinematics.click_dwell_ms,
            fatigue_per_hour=self.temporal.fatigue_per_hour,
            distraction_rate_per_hour=self.temporal.distraction_rate_per_hour,
            attention_span_minutes=self.temporal.attention_span_minutes,
            apps=tuple(apps),
        )


def anonymise_source_id(raw_identifier: str) -> str:
    """Return a non-identifying SHA-256 fingerprint for a source path or name."""
    digest = hashlib.sha256(raw_identifier.encode("utf-8", errors="replace")).hexdigest()
    return f"sha256:{digest[:16]}"


def validate_no_raw_content_keys(obj: Any, *, path: str = "$") -> None:
    """Recursively verify that a JSON-like payload contains no forbidden keys."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k).lower()
            if key_str in FORBIDDEN_CONTENT_KEYS:
                raise ValueError(f"forbidden raw content field at {path}.{k}")
            validate_no_raw_content_keys(v, path=f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            validate_no_raw_content_keys(item, path=f"{path}[{idx}]")


def save_profile(profile: PersonaProfile, path: str | Path) -> Path:
    """Persist a :class:`PersonaProfile` as canonical versioned JSON."""
    payload = json.loads(profile.model_dump_json())
    validate_no_raw_content_keys(payload)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def load_profile(path: str | Path) -> PersonaProfile:
    """Load and validate a :class:`PersonaProfile`, rejecting incompatible versions."""
    raw_text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid persona profile JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"persona profile in {path} must be a JSON object")
    if "schema_version" not in data:
        raise ProfileVersionError(f"persona profile in {path} is missing schema_version")
    raw_version = data.get("schema_version")
    if not isinstance(raw_version, str):
        raise ProfileVersionError(
            f"persona profile in {path} has non-string schema_version: {raw_version!r}"
        )
    match = _SEMVER_RE.match(raw_version.strip())
    if match is None:
        raise ProfileVersionError(
            f"invalid schema_version {raw_version!r} in {path}; expected X.Y.Z"
        )
    if int(match.group(1)) != SUPPORTED_SCHEMA_MAJOR:
        raise ProfileVersionError(
            f"incompatible persona profile schema_version {raw_version!r} in {path} "
            f"(supported major: {SUPPORTED_SCHEMA_MAJOR}.x.x)"
        )
    validate_no_raw_content_keys(data)
    return PersonaProfile.model_validate(data)
