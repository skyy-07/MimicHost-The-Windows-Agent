"""Loader for approved mined workflow templates and UI target maps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mimichost.mining.artifacts import (
    ApprovalRequiredError,
    ApprovedCatalog,
    ArtifactValidationError,
    load_approved_templates,
)
from mimichost.models import AppKind, WorkflowTemplate
from mimichost.planner.catalog import UI_MAP, Region

__all__ = [
    "ApprovalRequiredError",
    "ArtifactValidationError",
    "MinedPlannerCatalog",
    "load_mined_catalog",
]


@dataclass(frozen=True, slots=True)
class MinedPlannerCatalog:
    """Approved mined templates paired with a ready-to-use planner UI map."""

    templates: tuple[WorkflowTemplate, ...]
    ui_map: dict[AppKind, dict[str, Region]]
    approved: ApprovedCatalog


def load_mined_catalog(
    path: str | Path,
    *,
    ui_map_path: str | Path | None = None,
    template_id: str | None = None,
    merge_default_ui_map: bool = True,
) -> MinedPlannerCatalog:
    """Load approved mined workflow templates and UI regions for ``SimulationRunner``.

    Enforces the default-deny approval gate: unapproved, rejected, or
    structurally invalid templates raise :class:`ApprovalRequiredError` or
    :class:`ArtifactValidationError`.
    """
    approved = load_approved_templates(
        path,
        ui_map_path=ui_map_path,
        template_id=template_id,
    )
    if merge_default_ui_map:
        merged: dict[AppKind, dict[str, Region]] = {
            app: dict(regions) for app, regions in UI_MAP.items()
        }
        for app, mined_regions in approved.ui_map.items():
            target = merged.setdefault(app, {})
            target.update(mined_regions)
        ui_map = merged
    else:
        ui_map = {app: dict(regions) for app, regions in approved.ui_map.items()}
    return MinedPlannerCatalog(
        templates=approved.templates,
        ui_map=ui_map,
        approved=approved,
    )
