"""Champion/challenger self-learning loop for workflow patterns.

The loop implements a deterministic, validation-gated online learning
algorithm over authorised session traces:

1. **Ingest** new traces into a workspace trace library with content-hash
   deduplication. When ``redact_text`` is enabled (the default), typed content
   and single-character keystroke runs are replaced before storage.
2. **Split** the accumulated trace library into training and validation sets
   using a stable hash bucket per session, so a session keeps the same split
   across cycles.
3. **Search** a small deterministic grid of :class:`MiningConfig` values on the
   training split. Each candidate bundle is mined from scratch with the existing
   deterministic miner.
4. **Evaluate** every candidate on the held-out validation split using a
   sequence-aware F1 score (node set, transition edges, entry node), UI target
   coverage, and a parsimony penalty for oversized models.
5. **Gate** promotion: a challenger must pass ``min_validation_score``, beat the
   current champion by at least ``min_improvement``, and not regress either
   coverage metric by more than ``max_metric_regression``.

Promotion only ever writes a **draft** bundle to ``<workspace>/current``. It
never approves artifacts and never inherits approval from the previous model.
Executing the learned model still requires the existing human approval gate
(``mimichost review-mined --approve`` / ``load_mined_catalog``). Previous
current bundles are archived before replacement so human edits are not lost.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mimichost.mining.artifacts import (
    ArtifactValidationError,
    MinedBundle,
    load_mined_bundle,
    save_mined_artifacts,
    validate_ui_map,
    validate_workflow_artifact,
)
from mimichost.mining.miner import (
    MiningConfig,
    TaskSequence,
    extract_task_sequences,
    mine_traces,
)
from mimichost.mining.trace import (
    SessionTrace,
    load_session_trace,
    redact_session_trace,
    save_session_trace,
    slugify_identifier,
)
from mimichost.models import WorkflowTemplate

__all__ = [
    "LEARNING_SCHEMA_VERSION",
    "EvaluationMetrics",
    "LearningConfig",
    "LearningCycleRecord",
    "LearningState",
    "SelfLearningLoop",
    "bundle_fingerprint",
    "evaluate_bundle",
    "load_learning_state",
    "run_self_learning_cycle",
]

LEARNING_SCHEMA_VERSION = "1.0"

Outcome = Literal[
    "promoted",
    "kept_champion",
    "below_threshold",
    "no_candidate",
    "insufficient_data",
]


class LearningConfig(BaseModel):
    """Hyperparameters for the validation-gated self-learning loop."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Fraction of sessions assigned to the held-out validation split.
    validation_fraction: float = Field(default=0.25, ge=0.1, le=0.5)
    #: Minimum number of unique authorised sessions before learning can run.
    min_sessions: int = Field(default=2, ge=2)
    #: Minimum validation-score gain required to replace the current champion.
    min_improvement: float = Field(default=0.01, ge=0.0, le=1.0)
    #: Absolute minimum validation score for any candidate to be staged.
    min_validation_score: float = Field(default=0.35, ge=0.0, le=1.0)
    #: Maximum number of mining configurations tried per cycle.
    max_candidates: int = Field(default=24, ge=1, le=128)
    #: Redact typed text before persisting traces in the workspace.
    redact_text: bool = True
    #: Allowed drop in sequence/target coverage versus the champion.
    max_metric_regression: float = Field(default=0.05, ge=0.0, le=1.0)

    idle_gap_ms_grid: tuple[float, ...] = Field(
        default=(15_000.0, 30_000.0, 60_000.0), min_length=1
    )
    cluster_similarity_grid: tuple[float, ...] = Field(default=(0.4, 0.55), min_length=1)
    split_on_app_grid: tuple[bool, ...] = Field(default=(False, True), min_length=1)
    min_workflow_support_grid: tuple[int, ...] = Field(default=(1, 2), min_length=1)

    base_mining_config: MiningConfig = Field(default_factory=MiningConfig)
    evaluation_mining_config: MiningConfig = Field(default_factory=MiningConfig)

    @model_validator(mode="after")
    def _validate_grids(self) -> LearningConfig:
        if any(value <= 0.0 for value in self.idle_gap_ms_grid):
            raise ValueError("idle_gap_ms_grid values must be > 0")
        if any(not 0.0 < value <= 1.0 for value in self.cluster_similarity_grid):
            raise ValueError("cluster_similarity_grid values must be in (0, 1]")
        if any(value < 1 for value in self.min_workflow_support_grid):
            raise ValueError("min_workflow_support_grid values must be >= 1")
        return self


class EvaluationMetrics(BaseModel):
    """Held-out validation metrics for one bundle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sequence_coverage: float = Field(ge=0.0, le=1.0)
    target_coverage: float = Field(ge=0.0, le=1.0)
    complexity_penalty: float = Field(ge=0.0, le=1.0)
    score: float = Field(ge=0.0, le=1.0)
    validation_instances: int = Field(ge=0)
    matched_instances: int = Field(ge=0)
    observed_targets: int = Field(ge=0)
    covered_targets: int = Field(ge=0)


class LearningCycleRecord(BaseModel):
    """Audit record for one self-learning cycle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cycle: int = Field(ge=1)
    recorded_at: str
    outcome: Outcome
    new_trace_ids: tuple[str, ...] = ()
    total_traces: int = Field(ge=0)
    train_sessions: tuple[str, ...] = ()
    validation_sessions: tuple[str, ...] = ()
    evaluated_candidates: int = Field(default=0, ge=0)
    candidate_config: dict[str, Any] | None = None
    candidate_bundle_id: str | None = None
    candidate_digest: str | None = None
    candidate_evaluation: EvaluationMetrics | None = None
    champion_digest: str | None = None
    champion_evaluation: EvaluationMetrics | None = None
    candidate_path: str | None = None
    current_path: str | None = None
    archived_previous: str | None = None
    approval_required: bool = False
    notes: str = ""


class LearningState(BaseModel):
    """Persistent ledger for a learning workspace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = LEARNING_SCHEMA_VERSION
    cycle: int = Field(default=0, ge=0)
    current_bundle_id: str | None = None
    current_digest: str | None = None
    current_cycle: int | None = Field(default=None, ge=1)
    history: tuple[LearningCycleRecord, ...] = ()


def bundle_fingerprint(bundle: MinedBundle) -> str:
    """Stable content fingerprint ignoring approval metadata."""
    workflows: list[dict[str, Any]] = []
    for wf in sorted(bundle.workflows, key=lambda item: item.template.template_id):
        workflows.append(
            {
                "template": wf.template.model_dump(mode="json"),
                "support": wf.support,
                "distinct_sessions": wf.distinct_sessions,
                "confidence": wf.confidence,
                "detected_loops": list(wf.detected_loops),
            }
        )
    ui_map: dict[str, dict[str, Any]] = {}
    for app_key in sorted(bundle.ui_map.apps):
        ui_map[app_key] = {
            tid: bundle.ui_map.apps[app_key][tid].model_dump(mode="json")
            for tid in sorted(bundle.ui_map.apps[app_key])
        }
    payload = json.dumps(
        {"workflows": workflows, "ui_map": ui_map},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def _f1(predicted: frozenset[Any], observed: frozenset[Any]) -> float:
    if not predicted and not observed:
        return 1.0
    if not predicted or not observed:
        return 0.0
    overlap = len(predicted & observed)
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(observed)
    return 2.0 * precision * recall / (precision + recall)


def _template_match(sequence: TaskSequence, template: WorkflowTemplate) -> float:
    observed_nodes = frozenset(sequence.node_keys)
    observed_edges = frozenset(itertools.pairwise(sequence.node_keys))
    template_nodes = frozenset(node.node_id for node in template.nodes)
    template_edges = frozenset(
        (node.node_id, target) for node in template.nodes for target in node.transitions
    )
    node_f1 = _f1(template_nodes, observed_nodes)
    edge_f1 = _f1(template_edges, observed_edges)
    entry_match = (
        1.0 if sequence.node_keys and sequence.node_keys[0] in template.entry_nodes else 0.0
    )
    return 0.50 * node_f1 + 0.35 * edge_f1 + 0.15 * entry_match


def evaluate_bundle(
    bundle: MinedBundle,
    sequences: Iterable[TaskSequence],
) -> EvaluationMetrics:
    """Score how well ``bundle`` explains held-out task sequences."""
    val_sequences = list(sequences)
    if not val_sequences:
        return EvaluationMetrics(
            sequence_coverage=0.0,
            target_coverage=0.0,
            complexity_penalty=0.0,
            score=0.0,
            validation_instances=0,
            matched_instances=0,
            observed_targets=0,
            covered_targets=0,
        )

    matches: list[float] = []
    matched_instances = 0
    for sequence in val_sequences:
        best = 0.0
        for wf in bundle.workflows:
            best = max(best, _template_match(sequence, wf.template))
        matches.append(best)
        if best >= 0.5:
            matched_instances += 1
    sequence_coverage = sum(matches) / len(matches)

    observed_targets: set[tuple[str, str]] = set()
    for sequence in val_sequences:
        for app, target_key in sequence.target_keys:
            observed_targets.add((app.value, target_key))
    candidate_targets = {
        (app_key, target_key)
        for app_key, targets in bundle.ui_map.apps.items()
        for target_key in targets
    }
    covered_targets = len(observed_targets & candidate_targets)
    target_coverage = covered_targets / len(observed_targets) if observed_targets else 1.0

    total_template_nodes = sum(len(wf.template.nodes) for wf in bundle.workflows)
    total_template_edges = sum(
        len(node.transitions) for wf in bundle.workflows for node in wf.template.nodes
    )
    model_size = total_template_nodes + 0.5 * total_template_edges
    validation_size = sum(len(seq.node_keys) for seq in val_sequences)
    complexity_penalty = min(
        0.10,
        0.10 * model_size / max(1.0, float(validation_size)),
    )
    raw_score = (
        0.80 * sequence_coverage + 0.20 * target_coverage if observed_targets else sequence_coverage
    )
    score = max(0.0, min(1.0, raw_score - complexity_penalty))
    return EvaluationMetrics(
        sequence_coverage=round(sequence_coverage, 6),
        target_coverage=round(target_coverage, 6),
        complexity_penalty=round(complexity_penalty, 6),
        score=round(score, 6),
        validation_instances=len(val_sequences),
        matched_instances=matched_instances,
        observed_targets=len(observed_targets),
        covered_targets=covered_targets,
    )


def _trace_digest(trace: SessionTrace) -> str:
    payload = trace.model_dump_json()
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def _split_bucket(session_id: str) -> int:
    digest = hashlib.blake2b(session_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % 1000


def _candidate_mining_configs(config: LearningConfig) -> list[MiningConfig]:
    base = config.base_mining_config
    configs: list[MiningConfig] = []
    seen: set[str] = set()
    for idle, similarity, split_on_app, support in itertools.product(
        config.idle_gap_ms_grid,
        config.cluster_similarity_grid,
        config.split_on_app_grid,
        config.min_workflow_support_grid,
    ):
        mining_config = base.model_copy(
            update={
                "idle_gap_ms": idle,
                "cluster_similarity": similarity,
                "split_on_app_transition": split_on_app,
                "min_workflow_support": support,
                "redact_text": config.redact_text,
            }
        )
        key = mining_config.model_dump_json()
        if key in seen:
            continue
        seen.add(key)
        configs.append(mining_config)
        if len(configs) >= config.max_candidates:
            break
    return configs


def _load_trace_library(workspace: Path) -> list[SessionTrace]:
    trace_dir = workspace / "traces"
    if not trace_dir.is_dir():
        return []
    traces_by_session: dict[str, SessionTrace] = {}
    for path in sorted(trace_dir.glob("*.json")):
        if not path.is_file():
            continue
        trace = load_session_trace(path)
        traces_by_session.setdefault(trace.session_id, trace)
    return [traces_by_session[sid] for sid in sorted(traces_by_session)]


def _store_new_traces(
    workspace: Path,
    traces: list[SessionTrace],
    config: LearningConfig,
) -> tuple[str, ...]:
    if not traces:
        return ()
    unauthorised = [trace.session_id for trace in traces if not trace.authorised]
    if unauthorised:
        raise PermissionError(
            "refusing to learn from unauthorised session trace(s): " + ", ".join(unauthorised)
        )
    prepared = [redact_session_trace(trace) if config.redact_text else trace for trace in traces]
    existing_sessions = {trace.session_id for trace in _load_trace_library(workspace)}
    trace_dir = workspace / "traces"
    new_ids: list[str] = []
    for trace in sorted(prepared, key=lambda item: (item.session_id, _trace_digest(item))):
        if trace.session_id in existing_sessions:
            continue
        existing_sessions.add(trace.session_id)
        digest = _trace_digest(trace)
        filename = f"{slugify_identifier(trace.session_id, max_length=40)}-{digest[:12]}.json"
        save_session_trace(trace, trace_dir / filename)
        new_ids.append(trace.session_id)
    return tuple(new_ids)


def _split_traces(
    traces: list[SessionTrace],
    config: LearningConfig,
) -> tuple[list[SessionTrace], list[SessionTrace]] | None:
    grouped: dict[str, list[SessionTrace]] = {}
    for trace in sorted(traces, key=lambda item: (item.session_id, _trace_digest(item))):
        grouped.setdefault(trace.session_id, []).append(trace)
    session_ids = sorted(grouped)
    if len(session_ids) < config.min_sessions or len(session_ids) < 2:
        return None
    cutoff = round(config.validation_fraction * 1000.0)
    validation_sids = [sid for sid in session_ids if _split_bucket(sid) < cutoff]
    train_sids = [sid for sid in session_ids if _split_bucket(sid) >= cutoff]
    if not validation_sids:
        validation_sids = [session_ids[0]]
        train_sids = session_ids[1:]
    elif not train_sids:
        train_sids = [session_ids[-1]]
        validation_sids = session_ids[:-1]
    if not validation_sids or not train_sids:
        return None
    train = [trace for sid in train_sids for trace in grouped[sid]]
    validation = [trace for sid in validation_sids for trace in grouped[sid]]
    return (
        sorted(train, key=lambda trace: trace.session_id),
        sorted(validation, key=lambda trace: trace.session_id),
    )


def _replace_directory(staging: Path, destination: Path) -> None:
    backup: Path | None = None
    try:
        if destination.exists():
            backup = destination.parent / f".{destination.name}.bak-{uuid.uuid4().hex[:8]}"
            os.replace(destination, backup)
        try:
            os.replace(staging, destination)
        except Exception:
            if backup is not None and backup.exists() and not destination.exists():
                os.replace(backup, destination)
            raise
    finally:
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)


def _install_bundle(bundle: MinedBundle, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=str(destination.parent))
    )
    try:
        save_mined_artifacts(bundle, staging)
        _replace_directory(staging, destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise


def _archive_bundle(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=str(destination.parent))
    )
    try:
        shutil.copytree(source, staging, dirs_exist_ok=True)
        _replace_directory(staging, destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise


def _validate_bundle(bundle: MinedBundle) -> None:
    validate_ui_map(bundle.ui_map)
    for workflow in bundle.workflows:
        validate_workflow_artifact(workflow, ui_map=bundle.ui_map)


def load_learning_state(workspace: str | Path) -> LearningState:
    """Load the persisted learning ledger, or return an empty state."""
    path = Path(workspace) / "state.json"
    if not path.exists():
        return LearningState()
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactValidationError(f"cannot read learning state {path}: {exc}") from exc
    try:
        return LearningState.model_validate(payload)
    except Exception as exc:
        raise ArtifactValidationError(f"invalid learning state {path}: {exc}") from exc


class SelfLearningLoop:
    """Workspace-backed online learner for workflow/UI patterns."""

    def __init__(
        self,
        workspace: str | Path,
        config: LearningConfig | None = None,
        *,
        baseline_bundle: str | Path | None = None,
    ) -> None:
        self.workspace = Path(workspace)
        self.config = config or LearningConfig()
        self.workspace.mkdir(parents=True, exist_ok=True)
        if baseline_bundle is not None and not self._current_dir.joinpath("manifest.json").exists():
            bundle = load_mined_bundle(baseline_bundle)
            _validate_bundle(bundle)
            _install_bundle(bundle, self._current_dir)

    @property
    def _current_dir(self) -> Path:
        return self.workspace / "current"

    def _load_current_bundle(self) -> MinedBundle | None:
        manifest = self._current_dir / "manifest.json"
        if not manifest.is_file():
            return None
        bundle = load_mined_bundle(self._current_dir)
        _validate_bundle(bundle)
        return bundle

    def _record(
        self,
        state: LearningState,
        record: LearningCycleRecord,
    ) -> LearningCycleRecord:
        history_dir = self.workspace / "history"
        history_dir.mkdir(parents=True, exist_ok=True)
        (history_dir / f"cycle-{record.cycle:04d}.json").write_text(
            record.model_dump_json(indent=2),
            encoding="utf-8",
        )
        history = state.history
        if history and history[-1].cycle == record.cycle:
            history = history[:-1]
        updated_state = state.model_copy(
            update={
                "cycle": record.cycle,
                "current_bundle_id": (
                    record.candidate_bundle_id
                    if record.outcome == "promoted"
                    else state.current_bundle_id
                ),
                "current_digest": (
                    record.candidate_digest
                    if record.outcome == "promoted"
                    else state.current_digest
                ),
                "current_cycle": (
                    record.cycle if record.outcome == "promoted" else state.current_cycle
                ),
                "history": (*history, record),
            }
        )
        (self.workspace / "state.json").write_text(
            updated_state.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return record

    def _sync_champion_state(
        self,
        champion: MinedBundle | None,
        champion_digest: str | None,
    ) -> None:
        """Keep the ledger aligned with an externally seeded/edited current bundle."""
        if champion is None or champion_digest is None:
            return
        latest = load_learning_state(self.workspace)
        if latest.current_digest == champion_digest:
            return
        sync = latest.model_copy(
            update={
                "current_bundle_id": champion.bundle_id,
                "current_digest": champion_digest,
            }
        )
        (self.workspace / "state.json").write_text(
            sync.model_dump_json(indent=2),
            encoding="utf-8",
        )

    def run_cycle(self, traces: Iterable[SessionTrace]) -> LearningCycleRecord:
        """Ingest traces, learn a challenger, validate it, and gate promotion."""
        state = load_learning_state(self.workspace)
        new_trace_ids = _store_new_traces(self.workspace, list(traces), self.config)
        library = _load_trace_library(self.workspace)
        cycle_no = state.cycle + 1
        recorded_at = datetime.now(timezone.utc).isoformat()
        champion = self._load_current_bundle()
        champion_digest = bundle_fingerprint(champion) if champion is not None else None
        champion_metrics: EvaluationMetrics | None = None

        split = _split_traces(library, self.config)
        if split is None:
            current_exists = (self._current_dir / "manifest.json").is_file()
            unique_sessions = len({trace.session_id for trace in library})
            record = LearningCycleRecord(
                cycle=cycle_no,
                recorded_at=recorded_at,
                outcome="insufficient_data",
                new_trace_ids=new_trace_ids,
                total_traces=len(library),
                champion_digest=champion_digest,
                current_path="current" if current_exists else None,
                notes=(
                    f"need at least {self.config.min_sessions} unique authorised "
                    f"sessions (have {unique_sessions})"
                ),
            )
            recorded = self._record(state, record)
            self._sync_champion_state(champion, champion_digest)
            return recorded

        train_traces, validation_traces = split
        validation_sequences = extract_task_sequences(
            validation_traces, self.config.evaluation_mining_config
        )
        if champion is not None:
            champion_metrics = evaluate_bundle(champion, validation_sequences)

        best_bundle: MinedBundle | None = None
        best_metrics: EvaluationMetrics | None = None
        best_config: MiningConfig | None = None
        best_key: tuple[float, float, float, int] | None = None
        evaluated = 0
        for index, mining_config in enumerate(_candidate_mining_configs(self.config)):
            try:
                candidate = mine_traces(train_traces, config=mining_config)
            except (ValueError, PermissionError):
                continue
            if not candidate.workflows:
                continue
            metrics = evaluate_bundle(candidate, validation_sequences)
            evaluated += 1
            key = (
                metrics.score,
                metrics.sequence_coverage,
                metrics.target_coverage,
                -index,
            )
            if best_key is None or key > best_key:
                best_key = key
                best_bundle = candidate
                best_metrics = metrics
                best_config = mining_config

        candidate_path: Path | None = None
        candidate_digest: str | None = None
        if best_bundle is not None:
            candidate_dir = self.workspace / "candidates" / f"cycle-{cycle_no:04d}"
            _install_bundle(best_bundle, candidate_dir)
            candidate_path = candidate_dir
            candidate_digest = bundle_fingerprint(best_bundle)

        candidate_rel = (
            candidate_path.relative_to(self.workspace).as_posix()
            if candidate_path is not None
            else None
        )
        current_exists = (self._current_dir / "manifest.json").is_file()
        archived_previous: str | None = None
        approval_required = False
        notes = ""

        if best_bundle is None or best_metrics is None or best_config is None:
            outcome: Outcome = "no_candidate"
            notes = "no mining configuration produced workflow templates"
            current_path = "current" if current_exists else None
        elif best_metrics.score < self.config.min_validation_score:
            outcome = "below_threshold"
            notes = (
                f"best validation score {best_metrics.score:.3f} < required "
                f"{self.config.min_validation_score:.3f}"
            )
            current_path = "current" if current_exists else None
        elif champion is None or champion_metrics is None:
            _install_bundle(best_bundle, self._current_dir)
            outcome = "promoted"
            approval_required = True
            current_path = "current"
            notes = (
                "initial candidate passed validation and was staged as draft; "
                "human approval is required before execution"
            )
        else:
            score_gain = best_metrics.score - champion_metrics.score
            same_model = candidate_digest == champion_digest
            regression_ok = (
                best_metrics.sequence_coverage
                >= champion_metrics.sequence_coverage - self.config.max_metric_regression
                and best_metrics.target_coverage
                >= champion_metrics.target_coverage - self.config.max_metric_regression
            )
            improved = (
                not same_model
                and score_gain > 0.0
                and score_gain + 1e-12 >= self.config.min_improvement
                and regression_ok
            )
            if improved:
                if current_exists:
                    archive_dir = self.workspace / "archive" / f"cycle-{cycle_no:04d}-previous"
                    _archive_bundle(self._current_dir, archive_dir)
                    archived_previous = archive_dir.relative_to(self.workspace).as_posix()
                _install_bundle(best_bundle, self._current_dir)
                outcome = "promoted"
                approval_required = True
                current_path = "current"
                notes = (
                    f"validation score improved {champion_metrics.score:.3f} -> "
                    f"{best_metrics.score:.3f}; new model staged as draft"
                )
                if champion.approval.is_approved:
                    notes += "; previous approval was not inherited"
            else:
                outcome = "kept_champion"
                current_path = "current"
                if same_model:
                    notes = "candidate matches the current champion"
                elif not regression_ok:
                    notes = "candidate regressed held-out coverage beyond tolerance"
                else:
                    notes = (
                        f"score gain {score_gain:+.3f} did not meet min_improvement "
                        f"{self.config.min_improvement:.3f}"
                    )

        record = LearningCycleRecord(
            cycle=cycle_no,
            recorded_at=recorded_at,
            outcome=outcome,
            new_trace_ids=new_trace_ids,
            total_traces=len(library),
            train_sessions=tuple(trace.session_id for trace in train_traces),
            validation_sessions=tuple(trace.session_id for trace in validation_traces),
            evaluated_candidates=evaluated,
            candidate_config=(
                best_config.model_dump(mode="json") if best_config is not None else None
            ),
            candidate_bundle_id=(best_bundle.bundle_id if best_bundle is not None else None),
            candidate_digest=candidate_digest,
            candidate_evaluation=best_metrics,
            champion_digest=champion_digest,
            champion_evaluation=champion_metrics,
            candidate_path=candidate_rel,
            current_path=current_path,
            archived_previous=archived_previous,
            approval_required=approval_required,
            notes=notes,
        )
        recorded = self._record(state, record)
        if outcome != "promoted":
            self._sync_champion_state(champion, champion_digest)
        return recorded


def run_self_learning_cycle(
    workspace: str | Path,
    traces: Iterable[SessionTrace],
    config: LearningConfig | None = None,
    *,
    baseline_bundle: str | Path | None = None,
) -> LearningCycleRecord:
    """Convenience wrapper running one :class:`SelfLearningLoop` cycle."""
    loop = SelfLearningLoop(
        workspace,
        config=config,
        baseline_bundle=baseline_bundle,
    )
    return loop.run_cycle(traces)
