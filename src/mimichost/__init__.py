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

__all__ = [
    "ActionKind",
    "ActionSpec",
    "AppKind",
    "Channel",
    "Chronotype",
    "Comparison",
    "InputEvent",
    "InputKind",
    "Persona",
    "Role",
    "RunPlan",
    "ScoreReport",
    "Seeded",
    "TaskNode",
    "TelemetryEvent",
    "TimelineEvent",
    "WorkflowTemplate",
    "__version__",
]
