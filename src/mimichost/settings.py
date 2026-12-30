"""Layered user and project settings/preferences for MimicHost.

Precedence (highest wins):

    explicit CLI / API override
      > project ``.mimichost.toml``
      > user ``~/.config/mimichost/config.toml`` (or ``$XDG_CONFIG_HOME/mimichost/config.toml``)
      > built-in defaults

Safety invariant
----------------
Settings store *non-sensitive defaults only*.  Secrets/tokens, live actuation
flags (``live``, ``arm``), executable allow-lists, kill switches, and
consent/approval bypass flags are rejected recursively on load, save, and
mutation so configuration files can never silently weaken MimicHost's safety
interlocks.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qsl, urlparse

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on Python 3.10
    import tomli as tomllib

__all__ = [
    "FORBIDDEN_SETTINGS_KEYS",
    "PROJECT_CONFIG_FILENAME",
    "SETTINGS_SCHEMA_VERSION",
    "USER_CONFIG_SUBPATH",
    "AgentDefaults",
    "CalibrationSettings",
    "GeneralSettings",
    "MimicHostSettings",
    "MiningSettings",
    "OfficeSettings",
    "PerceptionSettings",
    "ResolvedSettings",
    "ServerSettings",
    "SettingsError",
    "SettingsScope",
    "SettingsSecurityError",
    "SettingsSource",
    "default_user_config_path",
    "discover_project_config",
    "dump_toml",
    "get_setting_value",
    "load_settings",
    "parse_setting_value",
    "reset_settings",
    "save_settings",
    "set_setting_value",
    "unset_setting_value",
    "update_settings",
    "validate_settings_file",
    "validate_settings_mapping",
]

SETTINGS_SCHEMA_VERSION = 1
PROJECT_CONFIG_FILENAME = ".mimichost.toml"
USER_CONFIG_SUBPATH = Path("mimichost") / "config.toml"

SettingsScope = Literal["user", "project"]
SettingsSource = Literal["default", "user", "project", "override"]

#: Keys forbidden anywhere inside a settings file, update payload, or dotted path.
FORBIDDEN_SETTINGS_KEYS: frozenset[str] = frozenset(
    {
        # Secrets, tokens & auth headers
        "token",
        "tokens",
        "api_key",
        "apikey",
        "secret",
        "secrets",
        "password",
        "passwd",
        "credential",
        "credentials",
        "auth",
        "authorization",
        "extra_headers",
        "headers",
        "private_key",
        "bearer",
        # Live actuation / safety interlocks
        "arm",
        "armed",
        "live",
        "allow",
        "allow_launch",
        "allowed_executables",
        "kill_switch",
        "spoof_parent",
        # Consent & approval bypasses
        "consent",
        "consent_ref",
        "acknowledge_consent",
        "acknowledged_responsible_use",
        "authorised",
        "authorized",
        "require_authorised",
        "approved",
        "approval",
        "auto_approve",
        "skip_approval",
        "pre_approved",
    }
)

_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {"api_key", "apikey", "key", "token", "access_token", "auth", "secret", "password", "sig"}
)

_SECTION_MODELS: dict[str, type[BaseModel]] = {}


class SettingsError(ValueError):
    """Raised when a settings file or dotted key/value is invalid."""


class SettingsSecurityError(SettingsError):
    """Raised when settings attempt to store secrets, safety flags, or consent."""


def _normalise_key_name(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _validate_safe_url(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"vision_url must use http or https with a host: {value!r}")
    if parsed.username is not None or parsed.password is not None:
        raise SettingsSecurityError("vision_url must not contain embedded credentials")
    if parsed.query:
        for qk, _ in parse_qsl(parsed.query, keep_blank_values=True):
            if _normalise_key_name(qk) in _SENSITIVE_QUERY_KEYS:
                raise SettingsSecurityError(
                    f"vision_url must not contain sensitive query parameter {qk!r}"
                )
    return cleaned


def _validate_no_forbidden_keys(obj: Any, *, path: str = "$") -> None:
    if isinstance(obj, Mapping):
        for raw_key, value in obj.items():
            key_str = str(raw_key)
            norm = _normalise_key_name(key_str)
            if norm in FORBIDDEN_SETTINGS_KEYS:
                raise SettingsSecurityError(
                    f"forbidden setting key {path}.{key_str!r}: secrets, live/arm flags, "
                    "allow-lists, and consent/approval fields cannot be stored in settings"
                )
            _validate_no_forbidden_keys(value, path=f"{path}.{key_str}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _validate_no_forbidden_keys(item, path=f"{path}[{idx}]")


def _validate_no_control_chars(value: str, field_name: str) -> str:
    if any(ch in value for ch in ("\n", "\r", "\x00")):
        raise ValueError(f"{field_name} must not contain control characters")
    return value


# --------------------------------------------------------------------------- #
# Schema models
# --------------------------------------------------------------------------- #


class GeneralSettings(BaseModel):
    """Cross-command simulation, scoring, and path defaults."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_seed: int = Field(default=20260101, ge=0)
    default_hours: float = Field(default=2.0, gt=0.02, le=10.0)
    default_out_dir: str = Field(default="runs", min_length=1)
    default_db_path: str = Field(default="data/telemetry.duckdb", min_length=1)
    desktop_width: int = Field(default=1920, ge=320, le=16384)
    desktop_height: int = Field(default=1080, ge=240, le=16384)
    include_distractions: bool = True
    baseline_seed: int = Field(default=777, ge=0)

    @field_validator("default_out_dir", "default_db_path")
    @classmethod
    def _clean_path(cls, v: str, info: Any) -> str:
        return _validate_no_control_chars(v.strip(), str(info.field_name))


class ServerSettings(BaseModel):
    """Dashboard / FastAPI server defaults."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)
    max_runs_in_memory: int = Field(default=64, ge=1, le=10_000)
    max_personas_in_memory: int = Field(default=256, ge=1, le=50_000)

    @field_validator("host")
    @classmethod
    def _clean_host(cls, v: str) -> str:
        return _validate_no_control_chars(v.strip(), "host")


class AgentDefaults(BaseModel):
    """Non-sensitive connection and replay-pacing defaults for the Windows agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    port: int = Field(default=8787, ge=1, le=65535)
    replay_speed: float = Field(default=0.0, ge=0.0, le=100.0)


class OfficeSettings(BaseModel):
    """Defaults for closed-loop office job execution (``run-job``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pace: bool = False
    speed: float = Field(default=1.0, ge=0.0, le=100.0)
    strict_templates: bool = True
    local_ocr: bool = False
    retry_max_attempts: int = Field(default=3, ge=1, le=20)
    popup_recover: bool = True


class MiningSettings(BaseModel):
    """Defaults for deterministic workflow mining (``mine``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    idle_gap_s: float = Field(default=30.0, gt=0.0, le=3600.0)
    min_workflow_support: int = Field(default=2, ge=1)
    min_node_support: int = Field(default=2, ge=1)
    min_edge_support: int = Field(default=1, ge=1)
    min_region_support: int = Field(default=2, ge=1)
    min_sequence_length: int = Field(default=2, ge=1)
    split_on_app_transition: bool = False
    #: Privacy-safe built-in default: redact typed literal text in mined templates.
    redact_text: bool = True


class PerceptionSettings(BaseModel):
    """Non-sensitive OCR and optional vision endpoint defaults."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    local_ocr: bool = False
    ocr_lang: str | None = None
    vision_url: str | None = None
    vision_model: str | None = None
    vision_timeout_s: float = Field(default=30.0, gt=0.0, le=600.0)

    @field_validator("vision_url")
    @classmethod
    def _check_vision_url(cls, v: str | None) -> str | None:
        return _validate_safe_url(v)

    @field_validator("ocr_lang", "vision_model")
    @classmethod
    def _clean_opt(cls, v: str | None, info: Any) -> str | None:
        if v is None:
            return None
        cleaned = _validate_no_control_chars(v.strip(), str(info.field_name))
        return cleaned or None


class CalibrationSettings(BaseModel):
    """Non-sensitive defaults for persona calibration (``fit-persona``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    desktop_width: int = Field(default=1920, ge=320, le=16384)
    desktop_height: int = Field(default=1080, ge=240, le=16384)
    default_format: Literal["auto", "plan", "evtx", "csv", "jsonl"] = "auto"


class MimicHostSettings(BaseModel):
    """Top-level validated settings document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = Field(default=SETTINGS_SCHEMA_VERSION)
    general: GeneralSettings = Field(default_factory=GeneralSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)
    agent: AgentDefaults = Field(default_factory=AgentDefaults)
    office: OfficeSettings = Field(default_factory=OfficeSettings)
    mining: MiningSettings = Field(default_factory=MiningSettings)
    perception: PerceptionSettings = Field(default_factory=PerceptionSettings)
    calibration: CalibrationSettings = Field(default_factory=CalibrationSettings)

    @field_validator("schema_version")
    @classmethod
    def _check_version(cls, v: int) -> int:
        if v != SETTINGS_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported settings schema_version {v!r} "
                f"(supported: {SETTINGS_SCHEMA_VERSION})"
            )
        return v


_SECTION_MODELS.update(
    {
        "general": GeneralSettings,
        "server": ServerSettings,
        "agent": AgentDefaults,
        "office": OfficeSettings,
        "mining": MiningSettings,
        "perception": PerceptionSettings,
        "calibration": CalibrationSettings,
    }
)


class ResolvedSettings(BaseModel):
    """Effective settings paired with per-key provenance and layer file paths."""

    model_config = ConfigDict(frozen=True)

    settings: MimicHostSettings
    #: Dotted key -> layer that supplied its effective value.
    sources: dict[str, SettingsSource]
    user_path: str
    project_path: str | None = None
    user_exists: bool = False
    project_exists: bool = False


# --------------------------------------------------------------------------- #
# Path discovery
# --------------------------------------------------------------------------- #


def default_user_config_path() -> Path:
    """Return the XDG-aware user configuration file path."""
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg) / USER_CONFIG_SUBPATH
    return Path.home() / ".config" / USER_CONFIG_SUBPATH


def discover_project_config(start: str | Path | None = None) -> Path | None:
    """Walk upward from ``start`` (or cwd) to find ``.mimichost.toml``.

    Stops at the nearest directory containing ``.git`` or the filesystem root so
    unrelated parent directories never leak configuration into a repository.
    """
    current = Path(start).resolve() if start is not None else Path.cwd().resolve()
    if current.is_file():
        current = current.parent
    for directory in (current, *current.parents):
        candidate = directory / PROJECT_CONFIG_FILENAME
        if candidate.is_file():
            return candidate
        if (directory / ".git").exists():
            return None
    return None


def _target_path_for_scope(
    scope: SettingsScope,
    *,
    path: str | Path | None = None,
    cwd: str | Path | None = None,
) -> Path:
    if path is not None:
        return Path(path)
    if scope == "user":
        return default_user_config_path()
    found = discover_project_config(cwd)
    if found is not None:
        return found
    base = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()
    return base / PROJECT_CONFIG_FILENAME


# --------------------------------------------------------------------------- #
# TOML read / write (minimal stdlib writer — no extra runtime dependency)
# --------------------------------------------------------------------------- #


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SettingsError(f"non-finite float cannot be serialised to TOML: {value!r}")
        return repr(value)
    if isinstance(value, str):
        escaped = (
            value.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\b", "\\b")
            .replace("\t", "\\t")
            .replace("\n", "\\n")
            .replace("\f", "\\f")
            .replace("\r", "\\r")
        )
        return f'"{escaped}"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format_toml_value(item) for item in value) + "]"
    raise SettingsError(f"unsupported TOML value type: {type(value).__name__}")


def dump_toml(data: Mapping[str, Any]) -> str:
    """Serialise a nested mapping (top scalars + section tables) into deterministic TOML."""
    lines: list[str] = []
    scalar_items: list[tuple[str, Any]] = []
    table_items: list[tuple[str, Mapping[str, Any]]] = []

    for key in sorted(data):
        val = data[key]
        if val is None:
            continue
        if isinstance(val, Mapping):
            table_items.append((key, val))
        else:
            scalar_items.append((key, val))

    for key, val in scalar_items:
        lines.append(f"{key} = {_format_toml_value(val)}")

    for section, sub in table_items:
        entries = [(k, sub[k]) for k in sorted(sub) if sub[k] is not None]
        if not entries:
            continue
        if lines:
            lines.append("")
        lines.append(f"[{section}]")
        for k, v in entries:
            if isinstance(v, Mapping):
                raise SettingsError(f"nested TOML table {section}.{k} is not supported")
            lines.append(f"{k} = {_format_toml_value(v)}")

    return "\n".join(lines) + ("\n" if lines else "")


def _read_toml_file(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise SettingsError(f"cannot read settings file {path}: {exc}") from exc
    try:
        parsed = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise SettingsError(f"invalid TOML in {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SettingsError(f"settings file {path} must contain a TOML table")
    return parsed


def _write_toml_atomic(path: Path, data: Mapping[str, Any], *, private: bool) -> Path:
    text = dump_toml(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".mimichost-", suffix=".toml", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if private and os.name == "posix":
            os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


# --------------------------------------------------------------------------- #
# Validation, merging & provenance
# --------------------------------------------------------------------------- #


def _deep_merge(
    base: dict[str, Any],
    overlay: Mapping[str, Any],
    sources: dict[str, SettingsSource],
    layer: SettingsSource,
    *,
    prefix: str = "",
) -> dict[str, Any]:
    out = dict(base)
    for raw_key, value in overlay.items():
        key = str(raw_key)
        dotted = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            existing = out.get(key)
            if isinstance(existing, dict):
                out[key] = _deep_merge(existing, value, sources, layer, prefix=dotted)
            else:
                nested = dict(value)
                out[key] = nested
                for sk in nested:
                    sources[f"{dotted}.{sk}"] = layer
        else:
            out[key] = value
            sources[dotted] = layer
    return out


def _flatten_sources(settings: MimicHostSettings) -> dict[str, SettingsSource]:
    out: dict[str, SettingsSource] = {"schema_version": "default"}
    for section in _SECTION_MODELS:
        sub = getattr(settings, section)
        for field_name in type(sub).model_fields:
            out[f"{section}.{field_name}"] = "default"
    return out


def _format_validation_error(exc: ValidationError, *, label: str) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ()))
        msg = err.get("msg", "invalid value")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return f"invalid settings in {label}: " + "; ".join(parts)


def _expand_dotted_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Expand dotted keys (e.g. ``{"mining.redact_text": false}``) into nested dicts."""
    expanded: dict[str, Any] = {}
    for raw_key, value in mapping.items():
        key = str(raw_key).strip()
        if "." in key:
            parts = key.split(".")
            if len(parts) != 2 or not all(parts):
                raise SettingsError(f"invalid dotted setting key {key!r} (expected section.key)")
            section, field_name = parts
            sub = expanded.setdefault(section, {})
            if not isinstance(sub, dict):
                raise SettingsError(f"conflicting setting key {key!r}")
            sub[field_name] = value
        elif isinstance(value, Mapping):
            existing = expanded.get(key)
            if isinstance(existing, dict):
                existing.update(value)
            else:
                expanded[key] = dict(value)
        else:
            expanded[key] = value
    return expanded


def _raise_from_validation_error(exc: ValidationError, *, label: str) -> None:
    for err in exc.errors():
        ctx = err.get("ctx")
        if isinstance(ctx, Mapping) and isinstance(ctx.get("error"), SettingsSecurityError):
            raise ctx["error"] from exc
    raise SettingsError(_format_validation_error(exc, label=label)) from exc


def validate_settings_mapping(
    data: Mapping[str, Any],
    *,
    label: str = "settings",
) -> MimicHostSettings:
    """Validate a raw settings dict (security checks + strict Pydantic schema)."""
    expanded = _expand_dotted_mapping(data)
    _validate_no_forbidden_keys(expanded)
    try:
        return MimicHostSettings.model_validate(expanded)
    except ValidationError as exc:
        _raise_from_validation_error(exc, label=label)
        raise AssertionError("unreachable") from exc


def validate_settings_file(path: str | Path) -> MimicHostSettings:
    """Read, security-check, and strictly validate one TOML settings file."""
    target = Path(path)
    if not target.is_file():
        raise SettingsError(f"settings file not found: {target}")
    raw = _read_toml_file(target)
    return validate_settings_mapping(raw, label=str(target))


def load_settings(
    *,
    project_path: str | Path | None = None,
    user_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    cwd: str | Path | None = None,
) -> ResolvedSettings:
    """Load merged settings honoring strict precedence and safety exclusions."""
    resolved_user = Path(user_path) if user_path is not None else default_user_config_path()
    resolved_project = (
        Path(project_path) if project_path is not None else discover_project_config(cwd)
    )

    defaults = MimicHostSettings()
    merged: dict[str, Any] = defaults.model_dump()
    sources = _flatten_sources(defaults)

    user_exists = resolved_user.is_file()
    if user_exists:
        user_raw = _read_toml_file(resolved_user)
        _validate_no_forbidden_keys(user_raw)
        validate_settings_mapping(user_raw, label=str(resolved_user))
        merged = _deep_merge(merged, user_raw, sources, "user")

    project_exists = resolved_project is not None and resolved_project.is_file()
    if project_exists and resolved_project is not None:
        project_raw = _read_toml_file(resolved_project)
        _validate_no_forbidden_keys(project_raw)
        validate_settings_mapping(project_raw, label=str(resolved_project))
        merged = _deep_merge(merged, project_raw, sources, "project")

    if overrides:
        expanded_overrides = _expand_dotted_mapping(overrides)
        _validate_no_forbidden_keys(expanded_overrides)
        merged = _deep_merge(merged, expanded_overrides, sources, "override")

    try:
        effective = MimicHostSettings.model_validate(merged)
    except ValidationError as exc:
        _raise_from_validation_error(exc, label="merged settings")
        raise AssertionError("unreachable") from exc

    return ResolvedSettings(
        settings=effective,
        sources=sources,
        user_path=str(resolved_user),
        project_path=str(resolved_project) if resolved_project is not None else None,
        user_exists=user_exists,
        project_exists=project_exists,
    )


# --------------------------------------------------------------------------- #
# Lookup, coercion & mutation helpers
# --------------------------------------------------------------------------- #


def _split_dotted_key(key: str) -> tuple[str, str]:
    cleaned = key.strip()
    parts = cleaned.split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise SettingsError(
            f"invalid setting key {key!r}; expected 'section.field' "
            f"(sections: {', '.join(sorted(_SECTION_MODELS))})"
        )
    section, field_name = parts[0], parts[1]
    if _normalise_key_name(section) in FORBIDDEN_SETTINGS_KEYS or (
        _normalise_key_name(field_name) in FORBIDDEN_SETTINGS_KEYS
    ):
        raise SettingsSecurityError(
            f"forbidden setting key {cleaned!r}: secrets, live/arm flags, allow-lists, "
            "and consent/approval fields cannot be stored in settings"
        )
    model_cls = _SECTION_MODELS.get(section)
    if model_cls is None:
        known = ", ".join(sorted(_SECTION_MODELS))
        raise SettingsError(f"unknown settings section {section!r} (available: {known})")
    if field_name not in model_cls.model_fields:
        known = ", ".join(sorted(model_cls.model_fields))
        raise SettingsError(f"unknown setting {cleaned!r} (available in {section}: {known})")
    return section, field_name


def get_setting_value(settings: MimicHostSettings, key: str) -> Any:
    """Return the effective value for a validated ``section.field`` key."""
    section, field_name = _split_dotted_key(key)
    return getattr(getattr(settings, section), field_name)


def parse_setting_value(key: str, raw: str) -> Any:
    """Parse a CLI string value according to the target field's type."""
    section, field_name = _split_dotted_key(key)
    field_info = _SECTION_MODELS[section].model_fields[field_name]
    ann = field_info.annotation
    stripped = raw.strip()
    if stripped.lower() in ("null", "none", ""):
        return None
    if ann is bool:
        lower = stripped.lower()
        if lower in ("true", "1", "yes", "on"):
            return True
        if lower in ("false", "0", "no", "off"):
            return False
        raise SettingsError(f"expected boolean (true/false) for {key!r}, got {raw!r}")
    if ann is int:
        try:
            return int(stripped)
        except ValueError as exc:
            raise SettingsError(f"expected integer for {key!r}, got {raw!r}") from exc
    if ann is float:
        try:
            return float(stripped)
        except ValueError as exc:
            raise SettingsError(f"expected number for {key!r}, got {raw!r}") from exc
    return stripped


def save_settings(
    settings: MimicHostSettings | Mapping[str, Any],
    *,
    scope: SettingsScope = "user",
    path: str | Path | None = None,
    cwd: str | Path | None = None,
) -> Path:
    """Validate and atomically write a full or sparse settings layer to TOML."""
    if isinstance(settings, MimicHostSettings):
        payload: dict[str, Any] = settings.model_dump()
    else:
        payload = _expand_dotted_mapping(settings)
        validate_settings_mapping(payload, label=f"{scope} settings")
    payload["schema_version"] = SETTINGS_SCHEMA_VERSION
    _validate_no_forbidden_keys(payload)
    target = _target_path_for_scope(scope, path=path, cwd=cwd)
    return _write_toml_atomic(target, payload, private=(scope == "user"))


def update_settings(
    values: Mapping[str, Any],
    *,
    scope: SettingsScope = "user",
    path: str | Path | None = None,
    cwd: str | Path | None = None,
) -> Path:
    """Atomically read, merge, validate, and persist a partial settings update.

    Accepts either dotted keys (``{"mining.redact_text": false}``) or nested
    section dicts (``{"mining": {"redact_text": false}}``). Passing ``None``
    for a field removes that override from the target layer.
    """
    if not values:
        raise SettingsError("values must not be empty")
    _validate_no_forbidden_keys(values)
    expanded = _expand_dotted_mapping(values)
    _validate_no_forbidden_keys(expanded)

    flat_items: list[tuple[str, Any]] = []
    for key, val in expanded.items():
        if isinstance(val, Mapping):
            for sub_key, sub_val in val.items():
                dotted = f"{key}.{sub_key}"
                _split_dotted_key(dotted)
                flat_items.append((dotted, sub_val))
        else:
            _split_dotted_key(key)
            flat_items.append((key, val))

    target = _target_path_for_scope(scope, path=path, cwd=cwd)
    existing: dict[str, Any] = _read_toml_file(target) if target.is_file() else {}
    _validate_no_forbidden_keys(existing)
    candidate: dict[str, Any] = {
        k: (dict(v) if isinstance(v, Mapping) else v) for k, v in existing.items()
    }
    candidate["schema_version"] = SETTINGS_SCHEMA_VERSION

    for dotted, val in flat_items:
        section, field_name = _split_dotted_key(dotted)
        raw_sub = candidate.get(section)
        sub = dict(raw_sub) if isinstance(raw_sub, Mapping) else {}
        if val is None:
            sub.pop(field_name, None)
        else:
            sub[field_name] = val
        if sub:
            candidate[section] = sub
        else:
            candidate.pop(section, None)

    validate_settings_mapping(candidate, label=f"{scope} settings")
    return _write_toml_atomic(target, candidate, private=(scope == "user"))


def set_setting_value(
    key: str,
    value: Any,
    *,
    scope: SettingsScope = "user",
    path: str | Path | None = None,
    cwd: str | Path | None = None,
) -> Path:
    """Validate and persist one ``section.field`` override into ``scope``."""
    return update_settings({key: value}, scope=scope, path=path, cwd=cwd)


def unset_setting_value(
    key: str,
    *,
    scope: SettingsScope = "user",
    path: str | Path | None = None,
    cwd: str | Path | None = None,
) -> tuple[Path, bool]:
    """Remove ``section.field`` from ``scope``. Returns ``(path, removed)``."""
    section, field_name = _split_dotted_key(key)
    target = _target_path_for_scope(scope, path=path, cwd=cwd)
    if not target.is_file():
        return target, False
    existing = _read_toml_file(target)
    _validate_no_forbidden_keys(existing)
    sub = existing.get(section)
    if not isinstance(sub, dict) or field_name not in sub:
        return target, False
    sub = dict(sub)
    sub.pop(field_name, None)
    if sub:
        existing[section] = sub
    else:
        existing.pop(section, None)
    existing["schema_version"] = SETTINGS_SCHEMA_VERSION
    validate_settings_mapping(existing, label=str(target))
    _write_toml_atomic(target, existing, private=(scope == "user"))
    return target, True


def reset_settings(
    *,
    scope: SettingsScope = "user",
    path: str | Path | None = None,
    cwd: str | Path | None = None,
) -> tuple[Path, bool]:
    """Remove the config file for ``scope`` so built-in defaults apply."""
    target = _target_path_for_scope(scope, path=path, cwd=cwd)
    if not target.is_file():
        return target, False
    target.unlink()
    return target, True
