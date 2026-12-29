"""Reviewable data artifacts and approval gates for mined workflows.

Mined workflows are exported strictly as JSON data artifacts — never generated
Python code.  Every artifact starts with ``approval.status == "draft"``
(unapproved) and loaders enforce a default-deny gate: unapproved, rejected, or
structurally invalid templates cannot be loaded for simulation or replay.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mimichost.models import AppKind, WorkflowTemplate
from mimichost.office.workflow import TargetConfig
from mimichost.perception.grounding import TargetSpec
from mimichost.planner.catalog import Region

__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "ApprovalRecord",
    "ApprovalRequiredError",
    "ApprovalStatus",
    "ApprovedCatalog",
    "ArtifactValidationError",
    "MinedBundle",
    "MinedTarget",
    "MinedUiMap",
    "MinedWorkflowArtifact",
    "load_approved_templates",
    "load_mined_bundle",
    "load_ui_map_artifact",
    "load_workflow_artifact",
    "save_mined_artifacts",
    "update_artifact_approval",
    "validate_ui_map",
    "validate_workflow_artifact",
]

ARTIFACT_SCHEMA_VERSION = "1.0"

ApprovalStatus = Literal["draft", "approved", "rejected"]


class ArtifactValidationError(ValueError):
    """Raised when a mined workflow or UI map artifact fails structural checks."""


class ApprovalRequiredError(PermissionError):
    """Raised when code attempts to load or execute an unapproved mined artifact."""


class ApprovalRecord(BaseModel):
    """Human review and approval status for a mined artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: ApprovalStatus = "draft"
    reviewer: str | None = None
    reviewed_at: str | None = None
    notes: str = ""

    @property
    def is_approved(self) -> bool:
        return self.status == "approved"


class MinedTarget(BaseModel):
    """Normalised clickable region paired with semantic UIA/OCR/vision metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target_id: str = Field(min_length=1)
    app: AppKind
    #: Normalised rectangle ``(cx, cy, w, h)`` in ``[0, 1]`` desktop coordinates.
    cx: float = Field(gt=0.0, lt=1.0)
    cy: float = Field(gt=0.0, lt=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)
    label: str = ""
    #: Semantic descriptors learned from UIA/OCR/vision observations.
    source: Literal["uia", "ocr", "vision", "heuristic", "manual"] = "heuristic"
    name: str | None = None
    automation_id: str | None = None
    control_type: str | None = None
    visual_description: str | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    support: int = Field(default=0, ge=0)
    distinct_sessions: int = Field(default=0, ge=0)

    def to_region(self) -> Region:
        """Convert to a planner :class:`Region` for ``SimulationRunner``."""
        return Region(
            cx=self.cx,
            cy=self.cy,
            w=self.w,
            h=self.h,
            label=self.label or self.name or self.target_id,
        )

    def to_target_spec(self, *, desktop: tuple[int, int] = (1920, 1080)) -> TargetSpec:
        """Convert to a perception :class:`TargetSpec` for grounded replay."""
        dw, dh = desktop
        left = max(0, round((self.cx - self.w / 2.0) * dw))
        top = max(0, round((self.cy - self.h / 2.0) * dh))
        width = max(1, round(self.w * dw))
        height = max(1, round(self.h * dh))
        return TargetSpec(
            name=self.name,
            automation_id=self.automation_id,
            control_type=self.control_type,
            label=self.label or None,
            visual_description=self.visual_description,
            region=(left, top, width, height),
            prefer_visual=self.source == "vision" and not self.name and not self.automation_id,
        )

    def to_target_config(self, *, desktop: tuple[int, int] = (1920, 1080)) -> TargetConfig:
        """Convert to a serialisable :class:`TargetConfig` for ``OfficeWorkflow``."""
        spec = self.to_target_spec(desktop=desktop)
        return TargetConfig(
            name=spec.name,
            automation_id=spec.automation_id,
            control_type=spec.control_type,
            label=spec.label,
            visual_description=spec.visual_description,
            region=spec.region,
            prefer_visual=spec.prefer_visual,
        )


class MinedUiMap(BaseModel):
    """Reviewable JSON counterpart of ``planner.catalog.UI_MAP``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = ARTIFACT_SCHEMA_VERSION
    approval: ApprovalRecord = Field(default_factory=ApprovalRecord)
    apps: dict[str, dict[str, MinedTarget]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_apps(self) -> MinedUiMap:
        for app_key, targets in self.apps.items():
            try:
                app_kind = AppKind(app_key)
            except ValueError as exc:
                raise ValueError(f"unknown app kind in ui_map: {app_key!r}") from exc
            for tid, target in targets.items():
                if target.app is not app_kind:
                    raise ValueError(
                        f"ui_map target {app_key}:{tid} app mismatch ({target.app.value!r})"
                    )
        return self

    def to_ui_map(self) -> dict[AppKind, dict[str, Region]]:
        """Project into the ``dict[AppKind, dict[str, Region]]`` planner shape."""
        out: dict[AppKind, dict[str, Region]] = {}
        for app_key in sorted(self.apps):
            kind = AppKind(app_key)
            out[kind] = {
                tid: self.apps[app_key][tid].to_region()
                for tid in sorted(self.apps[app_key])
            }
        return out

    def total_targets(self) -> int:
        return sum(len(targets) for targets in self.apps.values())


class MinedWorkflowArtifact(BaseModel):
    """Reviewable JSON wrapper around a mined :class:`WorkflowTemplate`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = ARTIFACT_SCHEMA_VERSION
    template: WorkflowTemplate
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    support: int = Field(default=0, ge=0)
    distinct_sessions: int = Field(default=0, ge=0)
    source_sessions: tuple[str, ...] = ()
    detected_loops: tuple[str, ...] = ()
    approval: ApprovalRecord = Field(default_factory=ApprovalRecord)
    stats: dict[str, Any] = Field(default_factory=dict)


class MinedBundle(BaseModel):
    """Complete mined artifact bundle: manifest + workflows + UI target map."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = ARTIFACT_SCHEMA_VERSION
    bundle_id: str = Field(min_length=1)
    source_sessions: tuple[str, ...] = ()
    config: dict[str, Any] = Field(default_factory=dict)
    workflows: tuple[MinedWorkflowArtifact, ...] = ()
    ui_map: MinedUiMap = Field(default_factory=MinedUiMap)
    approval: ApprovalRecord = Field(default_factory=ApprovalRecord)
    stats: dict[str, Any] = Field(default_factory=dict)


class ApprovedCatalog(BaseModel):
    """Validated, explicitly approved templates and UI regions ready for execution."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    templates: tuple[WorkflowTemplate, ...]
    ui_map: dict[AppKind, dict[str, Region]]
    artifacts: tuple[MinedWorkflowArtifact, ...]
    mined_ui_map: MinedUiMap


def validate_ui_map(ui_map: MinedUiMap) -> None:
    """Validate that every region in ``ui_map`` stays strictly inside the desktop."""
    for app_key, targets in ui_map.apps.items():
        try:
            AppKind(app_key)
        except ValueError as exc:
            raise ArtifactValidationError(f"unknown app kind {app_key!r}") from exc
        for tid, target in targets.items():
            if not (0.0 < target.cx < 1.0 and 0.0 < target.cy < 1.0):
                raise ArtifactValidationError(
                    f"target {app_key}:{tid} centre out of bounds: ({target.cx}, {target.cy})"
                )
            if target.w <= 0.0 or target.h <= 0.0 or target.w > 1.0 or target.h > 1.0:
                raise ArtifactValidationError(
                    f"target {app_key}:{tid} invalid size: ({target.w}, {target.h})"
                )


def validate_workflow_artifact(
    artifact: MinedWorkflowArtifact,
    *,
    ui_map: MinedUiMap | None = None,
) -> None:
    """Verify DAG integrity, weights, durations, and optional UI map references."""
    tmpl = artifact.template
    if not tmpl.nodes:
        raise ArtifactValidationError(f"workflow {tmpl.template_id!r} has no nodes")
    if not tmpl.entry_nodes:
        raise ArtifactValidationError(f"workflow {tmpl.template_id!r} has no entry_nodes")
    if tmpl.weight <= 0:
        raise ArtifactValidationError(f"workflow {tmpl.template_id!r} weight must be > 0")

    node_ids: set[str] = set()
    for node in tmpl.nodes:
        if node.node_id in node_ids:
            raise ArtifactValidationError(
                f"workflow {tmpl.template_id!r} has duplicate node_id {node.node_id!r}"
            )
        node_ids.add(node.node_id)
        if node.expected_seconds <= 0:
            raise ArtifactValidationError(
                f"workflow {tmpl.template_id!r} node {node.node_id!r} has non-positive expected_seconds"
            )

    nodes = tmpl.node_map()
    for entry in tmpl.entry_nodes:
        if entry not in nodes:
            raise ArtifactValidationError(
                f"workflow {tmpl.template_id!r} entry node {entry!r} not in nodes"
            )

    for node in tmpl.nodes:
        for target_id, weight in node.transitions.items():
            if target_id not in nodes:
                raise ArtifactValidationError(
                    f"workflow {tmpl.template_id!r} dangling edge {node.node_id!r} -> {target_id!r}"
                )
            if weight <= 0:
                raise ArtifactValidationError(
                    f"workflow {tmpl.template_id!r} non-positive edge weight "
                    f"{node.node_id!r} -> {target_id!r}: {weight}"
                )
        if ui_map is not None and node.app is not None:
            app_regions = ui_map.apps.get(node.app.value, {})
            for action in node.actions:
                reg = action.params.get("region")
                if isinstance(reg, str) and reg and reg not in app_regions:
                    raise ArtifactValidationError(
                        f"workflow {tmpl.template_id!r} node {node.node_id!r} references "
                        f"unknown region {node.app.value}:{reg}"
                    )


def save_mined_artifacts(bundle: MinedBundle, out_dir: str | Path) -> Path:
    """Write a mined bundle as reviewable JSON files under ``out_dir``.

    Layout::

        <out_dir>/
            manifest.json
            ui_map.json
            workflows/
                <template_id>.json
    """
    dest = Path(out_dir)
    wf_dir = dest / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)

    (dest / "ui_map.json").write_text(bundle.ui_map.model_dump_json(indent=2), encoding="utf-8")
    for wf in bundle.workflows:
        wf_path = wf_dir / f"{wf.template.template_id}.json"
        wf_path.write_text(wf.model_dump_json(indent=2), encoding="utf-8")
    manifest_path = dest / "manifest.json"
    manifest_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    return manifest_path


def load_workflow_artifact(path: str | Path) -> MinedWorkflowArtifact:
    """Load one :class:`MinedWorkflowArtifact` JSON file."""
    src = Path(path)
    try:
        payload = json.loads(src.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactValidationError(f"cannot read workflow artifact {src}: {exc}") from exc
    try:
        return MinedWorkflowArtifact.model_validate(payload)
    except Exception as exc:
        raise ArtifactValidationError(f"invalid workflow artifact {src}: {exc}") from exc


def load_ui_map_artifact(path: str | Path) -> MinedUiMap:
    """Load a :class:`MinedUiMap` JSON file."""
    src = Path(path)
    try:
        payload = json.loads(src.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactValidationError(f"cannot read UI map artifact {src}: {exc}") from exc
    try:
        return MinedUiMap.model_validate(payload)
    except Exception as exc:
        raise ArtifactValidationError(f"invalid UI map artifact {src}: {exc}") from exc


def load_mined_bundle(path: str | Path) -> MinedBundle:
    """Load a :class:`MinedBundle` from a bundle directory or ``manifest.json`` file."""
    src = Path(path)
    manifest = src / "manifest.json" if src.is_dir() else src
    if not manifest.exists():
        raise ArtifactValidationError(f"mined bundle not found: {manifest}")
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactValidationError(f"cannot read mined bundle {manifest}: {exc}") from exc
    try:
        bundle = MinedBundle.model_validate(payload)
    except Exception as exc:
        raise ArtifactValidationError(f"invalid mined bundle {manifest}: {exc}") from exc
    return bundle


def update_artifact_approval(
    path: str | Path,
    *,
    status: ApprovalStatus,
    reviewer: str | None = None,
    reviewed_at: str | None = None,
    notes: str = "",
    template_id: str | None = None,
) -> MinedBundle | MinedWorkflowArtifact:
    """Update the review/approval status of a bundle directory, manifest, or workflow file.

    When updating a bundle directory (or ``manifest.json``), approving all
    workflows updates both the bundle's ``manifest.json``, ``ui_map.json``, and
    each selected ``workflows/<id>.json`` file consistently.
    """
    src = Path(path)
    record = ApprovalRecord(
        status=status,
        reviewer=reviewer,
        reviewed_at=reviewed_at,
        notes=notes,
    )

    if src.is_file() and src.name != "manifest.json":
        wf = load_workflow_artifact(src)
        validate_workflow_artifact(wf)
        updated_wf = wf.model_copy(update={"approval": record})
        src.write_text(updated_wf.model_dump_json(indent=2), encoding="utf-8")
        return updated_wf

    bundle_dir = src if src.is_dir() else src.parent
    bundle = load_mined_bundle(bundle_dir)
    validate_ui_map(bundle.ui_map)

    matched = False
    new_workflows: list[MinedWorkflowArtifact] = []
    for wf in bundle.workflows:
        if template_id is None or wf.template.template_id == template_id:
            matched = True
            validate_workflow_artifact(wf, ui_map=bundle.ui_map)
            updated_wf = wf.model_copy(update={"approval": record})
            new_workflows.append(updated_wf)
        else:
            new_workflows.append(wf)

    if template_id is not None and not matched:
        known = ", ".join(wf.template.template_id for wf in bundle.workflows)
        raise ArtifactValidationError(
            f"unknown template_id {template_id!r} (available: {known})"
        )

    if status == "approved":
        ui_map_approval = record
        bundle_approval = (
            record if all(wf.approval.is_approved for wf in new_workflows) else bundle.approval
        )
    elif status == "rejected":
        ui_map_approval = record if template_id is None else bundle.ui_map.approval
        bundle_approval = record if template_id is None else bundle.approval
    else:
        ui_map_approval = record if template_id is None else bundle.ui_map.approval
        bundle_approval = record if template_id is None else bundle.approval

    updated_bundle = bundle.model_copy(
        update={
            "workflows": tuple(new_workflows),
            "ui_map": bundle.ui_map.model_copy(update={"approval": ui_map_approval}),
            "approval": bundle_approval,
        }
    )
    save_mined_artifacts(updated_bundle, bundle_dir)
    return updated_bundle


def load_approved_templates(
    path: str | Path,
    *,
    ui_map_path: str | Path | None = None,
    template_id: str | None = None,
) -> ApprovedCatalog:
    """Load strictly approved and validated mined templates + UI regions.

    Default-deny: raises :class:`ApprovalRequiredError` if any selected
    workflow or the UI map is not explicitly approved, and
    :class:`ArtifactValidationError` if structural validation fails.
    """
    src = Path(path)
    if src.is_file() and src.name != "manifest.json":
        wf = load_workflow_artifact(src)
        if ui_map_path is not None:
            mined_ui_map = load_ui_map_artifact(ui_map_path)
        else:
            sibling = src.parent.parent / "ui_map.json"
            mined_ui_map = load_ui_map_artifact(sibling) if sibling.exists() else MinedUiMap()
        if not wf.approval.is_approved:
            raise ApprovalRequiredError(
                f"workflow {wf.template.template_id!r} is not approved "
                f"(status={wf.approval.status!r})"
            )
        if mined_ui_map.apps and not mined_ui_map.approval.is_approved:
            raise ApprovalRequiredError(
                f"UI map is not approved (status={mined_ui_map.approval.status!r})"
            )
        validate_ui_map(mined_ui_map)
        validate_workflow_artifact(wf, ui_map=mined_ui_map)
        return ApprovedCatalog(
            templates=(wf.template,),
            ui_map=mined_ui_map.to_ui_map(),
            artifacts=(wf,),
            mined_ui_map=mined_ui_map,
        )

    bundle = load_mined_bundle(src)
    mined_ui_map = load_ui_map_artifact(ui_map_path) if ui_map_path is not None else bundle.ui_map

    candidates = (
        tuple(wf for wf in bundle.workflows if wf.template.template_id == template_id)
        if template_id is not None
        else bundle.workflows
    )
    if template_id is not None and not candidates:
        known = ", ".join(wf.template.template_id for wf in bundle.workflows)
        raise ArtifactValidationError(
            f"unknown template_id {template_id!r} (available: {known})"
        )
    if not candidates:
        raise ArtifactValidationError("mined bundle contains no workflow templates")

    if not mined_ui_map.approval.is_approved and mined_ui_map.apps:
        raise ApprovalRequiredError(
            f"UI map is not approved (status={mined_ui_map.approval.status!r})"
        )
    validate_ui_map(mined_ui_map)

    unapproved = [
        f"{wf.template.template_id} (status={wf.approval.status})"
        for wf in candidates
        if not wf.approval.is_approved
    ]
    if unapproved:
        raise ApprovalRequiredError(
            "refusing to load unapproved workflow template(s): " + ", ".join(unapproved)
        )

    for wf in candidates:
        validate_workflow_artifact(wf, ui_map=mined_ui_map)

    return ApprovedCatalog(
        templates=tuple(wf.template for wf in candidates),
        ui_map=mined_ui_map.to_ui_map(),
        artifacts=candidates,
        mined_ui_map=mined_ui_map,
    )
