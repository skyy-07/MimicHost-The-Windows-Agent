"""MimicHost — neuromorphic Windows telemetry & persona simulation engine.

Public entry points live here so downstream code has one stable import surface::

    from mimichost import PersonaFactory, SimulationRunner, compare_distributions
"""

from __future__ import annotations

__version__ = "0.1.0"

from mimichost.models import (
    ActionKind,
    ActionSpec,
    AppKind,
    Channel,
    Chronotype,
    Comparison,
    InputEvent,
    InputKind,
    Persona,
    Role,
    RunPlan,
    ScoreReport,
    Seeded,
    TaskNode,
    TelemetryEvent,
    TimelineEvent,
    WorkflowTemplate,
)
from mimichost.persona.calibrate import fit_persona, fit_persona_from_paths
from mimichost.persona.profile import PersonaProfile, load_profile, save_profile
from mimichost.settings import (
    MimicHostSettings,
    ResolvedSettings,
    SettingsError,
    SettingsSecurityError,
    load_settings,
    save_settings,
)

__all__ = [
    "ActionKind",
    "ActionSpec",
    "AppKind",
    "Channel",
    "Chronotype",
    "Comparison",
    "InputEvent",
    "InputKind",
    "MimicHostSettings",
    "Persona",
    "PersonaProfile",
    "ResolvedSettings",
    "Role",
    "RunPlan",
    "ScoreReport",
    "Seeded",
    "SettingsError",
    "SettingsSecurityError",
    "TaskNode",
    "TelemetryEvent",
    "TimelineEvent",
    "WorkflowTemplate",
    "__version__",
    "fit_persona",
    "fit_persona_from_paths",
    "load_profile",
    "load_settings",
    "save_profile",
    "save_settings",
]
