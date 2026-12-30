"""Deterministic segmentation and workflow/UI-region mining.

Pipeline stages (all strictly deterministic given input traces + config):

1. Validate authorisation (default-deny) and sort trace events stably.
2. Coalesce raw typing runs, attach preceding UIA/OCR/vision observations to
   subsequent pointer actions, and aggregate UI region observations per app.
3. Group contiguous app/target interactions into draft task nodes, then split
   sessions into task instances using idle gaps, explicit task boundaries, and
   repeated multi-app entry sequences.
4. Cluster repeated task instances with Jaccard similarity, filter one-off
   noise using configurable support thresholds, infer weighted DAG transitions
   and cyclic visit loops, and compute confidence scores.
5. Export reviewable, unapproved (``draft``) JSON data artifacts via
   :class:`MinedBundle`.
"""

from __future__ import annotations

import hashlib
import itertools
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from mimichost.kinematics.layout import shifted_char
from mimichost.mining.artifacts import (
    ApprovalRecord,
    MinedBundle,
    MinedTarget,
    MinedUiMap,
    MinedWorkflowArtifact,
)
from mimichost.mining.trace import (
    SessionTrace,
    SessionTraceEvent,
    TargetIdentity,
    TraceEventKind,
    printable_key_char,
    slugify_identifier,
)
from mimichost.models import ActionKind, ActionSpec, AppKind, TaskNode, WorkflowTemplate, clamp

__all__ = [
    "MiningConfig",
    "TaskSequence",
    "extract_task_sequences",
    "mine_session",
    "mine_traces",
]

_SOURCE_PRIORITY: dict[str, int] = {
    "uia": 4,
    "manual": 4,
    "ocr": 3,
    "vision": 2,
    "heuristic": 1,
}


class MiningConfig(BaseModel):
    """Tunable thresholds controlling segmentation, clustering and noise filtering."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Split trace chunks wherever silence between events meets/exceeds this value.
    idle_gap_ms: float = Field(default=30_000.0, gt=0.0)
    #: Maximum age for attaching a ``target_observed`` perception event to a click.
    perception_attach_window_ms: float = Field(default=5_000.0, ge=0.0)
    #: Coalesce consecutive single-character ``press_key`` events within this gap.
    typing_coalesce_gap_ms: float = Field(default=1_500.0, ge=0.0)
    #: Split into a new task segment whenever an app transition occurs (single-app mode).
    split_on_app_transition: bool = False
    #: Split long continuous chunks when a repeated entry node starts a new cycle.
    split_on_repeated_sequence: bool = True
    #: Minimum number of task instances required to emit a workflow template.
    min_workflow_support: int = Field(default=2, ge=1)
    #: Minimum occurrences of a node inside a cluster (filters one-off misclicks).
    min_node_support: int = Field(default=2, ge=1)
    #: Minimum occurrences of a directed transition edge inside a cluster.
    min_edge_support: int = Field(default=1, ge=1)
    #: Minimum observations for a UI region/target to be retained in ``ui_map.json``.
    min_region_support: int = Field(default=2, ge=1)
    #: Minimum number of nodes required in a task segment.
    min_sequence_length: int = Field(default=2, ge=1)
    #: Minimum Jaccard similarity on node sets to merge two instances into one cluster.
    cluster_similarity: float = Field(default=0.5, gt=0.0, le=1.0)
    #: Grid resolution used when coordinates lack UIA/OCR/vision labels.
    spatial_grid_size: int = Field(default=10, ge=2, le=50)
    #: Minimum normalised width/height assigned to point-derived UI regions.
    min_region_width: float = Field(default=0.04, gt=0.0, le=0.5)
    min_region_height: float = Field(default=0.025, gt=0.0, le=0.5)
    #: Replace typed literal text with a safe placeholder during mining.
    redact_text: bool = False
    #: Default-deny unauthorised traces unless caller explicitly opts out.
    require_authorised: bool = True


@dataclass(slots=True)
class _RegionObs:
    app: AppKind
    target_key: str
    points: list[tuple[float, float]] = field(default_factory=list)
    bboxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    identities: list[TargetIdentity] = field(default_factory=list)
    sessions: set[str] = field(default_factory=set)
    support: int = 0

    def add(
        self,
        *,
        session_id: str,
        x: float | None,
        y: float | None,
        target: TargetIdentity | None,
    ) -> None:
        self.support += 1
        self.sessions.add(session_id)
        if x is not None and y is not None:
            self.points.append((x, y))
        if target is not None:
            self.identities.append(target)
            if target.bbox is not None:
                self.bboxes.append(target.bbox)

    def to_mined_target(self, cfg: MiningConfig) -> MinedTarget:
        if self.bboxes:
            cx = sum(b[0] for b in self.bboxes) / len(self.bboxes)
            cy = sum(b[1] for b in self.bboxes) / len(self.bboxes)
            w = sum(b[2] for b in self.bboxes) / len(self.bboxes)
            h = sum(b[3] for b in self.bboxes) / len(self.bboxes)
        elif self.points:
            xs = [p[0] for p in self.points]
            ys = [p[1] for p in self.points]
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)
            span_w = (max(xs) - min(xs)) + cfg.min_region_width
            span_h = (max(ys) - min(ys)) + cfg.min_region_height
            w = span_w
            h = span_h
        else:
            cx, cy = 0.5, 0.5
            w, h = cfg.min_region_width, cfg.min_region_height

        cx = round(clamp(cx, 0.01, 0.99), 5)
        cy = round(clamp(cy, 0.01, 0.99), 5)
        w = round(clamp(w, cfg.min_region_width, 0.98), 5)
        h = round(clamp(h, cfg.min_region_height, 0.98), 5)

        best_ident: TargetIdentity | None = None
        if self.identities:
            best_ident = max(
                self.identities,
                key=lambda i: (
                    _SOURCE_PRIORITY.get(i.source, 0),
                    round(i.confidence, 6),
                    1 if i.automation_id else 0,
                    1 if i.label else 0,
                    1 if i.name else 0,
                ),
            )
            mean_conf = sum(i.confidence for i in self.identities) / len(self.identities)
        else:
            mean_conf = 0.5

        source: Literal["uia", "ocr", "vision", "heuristic", "manual"] = (
            best_ident.source if best_ident is not None else "heuristic"
        )
        best_label = best_ident.best_label() if best_ident is not None else None
        label = best_label if best_label is not None else self.target_key.replace("_", " ")
        return MinedTarget(
            target_id=self.target_key,
            app=self.app,
            cx=cx,
            cy=cy,
            w=w,
            h=h,
            label=label,
            source=source,
            name=best_ident.name if best_ident is not None else None,
            automation_id=best_ident.automation_id if best_ident is not None else None,
            control_type=best_ident.control_type if best_ident is not None else None,
            visual_description=best_ident.visual_description if best_ident is not None else None,
            confidence=round(clamp(mean_conf, 0.0, 1.0), 4),
            support=self.support,
            distinct_sessions=len(self.sessions),
        )


@dataclass(slots=True)
class _DraftNode:
    node_key: str
    app: AppKind | None
    anchor: str
    label: str
    start_ms: float
    end_ms: float
    actions: list[ActionSpec] = field(default_factory=list)
    window_title: str | None = None
    has_grounded_target: bool = False

    @property
    def duration_s(self) -> float:
        return max(0.5, (self.end_ms - self.start_ms) / 1000.0)


@dataclass(slots=True)
class _TaskInstance:
    session_id: str
    index: int
    nodes: list[_DraftNode]

    @property
    def node_keys(self) -> list[str]:
        return [n.node_key for n in self.nodes]

    @property
    def node_set(self) -> frozenset[str]:
        return frozenset(n.node_key for n in self.nodes)

    @property
    def entry_key(self) -> str:
        return self.nodes[0].node_key if self.nodes else ""


@dataclass(frozen=True, slots=True)
class TaskSequence:
    """Public, evaluation-friendly view of one extracted task instance."""

    session_id: str
    node_keys: tuple[str, ...]
    #: Observed pointer anchors ``(app, target_key)`` for UI-map coverage checks.
    target_keys: tuple[tuple[AppKind, str], ...] = ()


def _target_key_for(
    target: TargetIdentity | None,
    x: float | None,
    y: float | None,
    grid_size: int,
) -> str:
    if target is not None:
        key = target.canonical_key()
        if key:
            return key
    if x is not None and y is not None:
        col = min(grid_size - 1, max(0, int(x * grid_size)))
        row = min(grid_size - 1, max(0, int(y * grid_size)))
        return f"region_r{row}_c{col}"
    return "target_default"


def _normalise_events(
    trace: SessionTrace,
    cfg: MiningConfig,
) -> list[SessionTraceEvent]:
    """Sort stably, drop raw mouse moves, attach perception events, coalesce typing."""
    ordered = [
        ev for _, ev in sorted(enumerate(trace.events), key=lambda pair: (pair[1].t_ms, pair[0]))
    ]
    out: list[SessionTraceEvent] = []
    pending_target: SessionTraceEvent | None = None
    current_app: AppKind | None = None
    current_title: str | None = None
    typing_buf: list[SessionTraceEvent] = []

    def typed_char(ev: SessionTraceEvent) -> str:
        ch = printable_key_char(ev.key) or ""
        modifiers = ev.metadata.get("modifiers", ())
        if "shift" in modifiers:
            if ch.isalpha():
                return ch.upper()
            shifted = shifted_char(ch)
            if shifted is not None:
                return shifted
        return ch

    def flush_typing() -> None:
        if not typing_buf:
            return
        if len(typing_buf) == 1:
            out.append(typing_buf[0])
        else:
            first = typing_buf[0]
            last = typing_buf[-1]
            combined = "".join(typed_char(ev) for ev in typing_buf)
            out.append(
                SessionTraceEvent(
                    t_ms=first.t_ms,
                    kind=TraceEventKind.TYPE_TEXT,
                    duration_ms=max(0.0, (last.t_ms + last.duration_ms) - first.t_ms),
                    app=first.app,
                    window_title=first.window_title,
                    text=combined,
                    metadata={"coalesced_keys": len(typing_buf)},
                )
            )
        typing_buf.clear()

    for ev in ordered:
        resolved = ev.resolved_app()
        if resolved is not None:
            current_app = resolved
        if ev.window_title:
            current_title = ev.window_title

        if ev.kind is TraceEventKind.MOUSE_MOVE:
            continue

        if ev.kind is TraceEventKind.TARGET_OBSERVED:
            pending_target = ev.model_copy(
                update={"app": current_app, "window_title": current_title}
            )
            continue

        # Coalesce printable single-character press_key runs.
        if ev.kind is TraceEventKind.PRESS_KEY and printable_key_char(ev.key) is not None:
            enriched_key = ev.model_copy(
                update={"app": current_app, "window_title": current_title}
            )
            if typing_buf:
                prev = typing_buf[-1]
                same_ctx = (
                    prev.app == enriched_key.app
                    and prev.window_title == enriched_key.window_title
                )
                gap = enriched_key.t_ms - (prev.t_ms + prev.duration_ms)
                if same_ctx and gap <= cfg.typing_coalesce_gap_ms:
                    typing_buf.append(enriched_key)
                    continue
                flush_typing()
            typing_buf.append(enriched_key)
            continue

        flush_typing()

        merged_target = ev.target
        merged_x = ev.x
        merged_y = ev.y
        if ev.kind in (TraceEventKind.CLICK, TraceEventKind.DOUBLE_CLICK) and pending_target is not None:
            age = ev.t_ms - pending_target.t_ms
            same_app = pending_target.app is None or current_app is None or pending_target.app is current_app
            close_enough = age >= 0.0 and age <= cfg.perception_attach_window_ms
            if same_app and close_enough:
                if merged_target is None and pending_target.target is not None:
                    merged_target = pending_target.target
                if merged_x is None:
                    merged_x = pending_target.x
                if merged_y is None:
                    merged_y = pending_target.y
                pending_target = None
            elif age > cfg.perception_attach_window_ms:
                pending_target = None

        out.append(
            ev.model_copy(
                update={
                    "app": current_app,
                    "window_title": current_title,
                    "target": merged_target,
                    "x": merged_x,
                    "y": merged_y,
                }
            )
        )

    flush_typing()
    return out


def _action_for_event(
    ev: SessionTraceEvent,
    *,
    target_key: str | None,
    cfg: MiningConfig,
) -> ActionSpec | None:
    if ev.kind is TraceEventKind.APP_LAUNCH:
        app_val = ev.app.value if ev.app is not None else "browser"
        return ActionSpec(kind=ActionKind.LAUNCH_APP, label=f"launch {app_val}", params={"app": app_val})
    if ev.kind in (TraceEventKind.APP_SWITCH, TraceEventKind.WINDOW_CHANGE):
        if ev.app is None:
            return None
        return ActionSpec(
            kind=ActionKind.FOCUS_WINDOW,
            label=f"focus {ev.app.value}",
            params={"app": ev.app.value},
        )
    if ev.kind in (TraceEventKind.CLICK, TraceEventKind.DOUBLE_CLICK):
        params: dict[str, Any] = {}
        if target_key:
            params["region"] = target_key
        if ev.button:
            params["button"] = ev.button
        target_label = ev.target.best_label() if ev.target is not None else None
        label_text = target_label or target_key or "click"
        if target_label:
            params["target_label"] = target_label
        kind = ActionKind.DOUBLE_CLICK if ev.kind is TraceEventKind.DOUBLE_CLICK else ActionKind.CLICK
        return ActionSpec(kind=kind, label=f"click {label_text}", params=params)
    if ev.kind is TraceEventKind.SCROLL:
        notches = ev.wheel_delta if ev.wheel_delta is not None else -3
        return ActionSpec(kind=ActionKind.SCROLL, label="scroll", params={"notches": notches})
    if ev.kind is TraceEventKind.TYPE_TEXT:
        raw_text = ev.text or ""
        text = "{input_text}" if (cfg.redact_text and raw_text) else raw_text
        if not text:
            return None
        return ActionSpec(kind=ActionKind.TYPE_TEXT, label="type text", params={"text": text})
    if ev.kind is TraceEventKind.PRESS_KEY:
        key = ev.key or "enter"
        return ActionSpec(kind=ActionKind.PRESS_KEY, label=f"press {key}", params={"key": key})
    if ev.kind is TraceEventKind.HOTKEY:
        if not ev.keys:
            return None
        return ActionSpec(
            kind=ActionKind.HOTKEY,
            label="hotkey " + "+".join(ev.keys),
            params={"keys": list(ev.keys)},
        )
    if ev.kind is TraceEventKind.WAIT:
        seconds = round(max(0.1, ev.duration_ms / 1000.0), 3)
        return ActionSpec(kind=ActionKind.WAIT, label=f"wait {seconds}s", params={"seconds": seconds})
    if ev.kind is TraceEventKind.READ:
        seconds = max(1.0, ev.duration_ms / 1000.0)
        tokens = max(20, round(seconds * 3.5))
        return ActionSpec(kind=ActionKind.READ, label="read", params={"tokens": tokens})
    return None


def _node_key(app: AppKind | None, anchor: str) -> str:
    app_prefix = app.value if app is not None else "unknown"
    return f"{app_prefix}:{slugify_identifier(anchor, default='step')}"


def _split_idle_chunks(
    events: Sequence[SessionTraceEvent],
    cfg: MiningConfig,
) -> list[list[SessionTraceEvent]]:
    """Split normalised trace events on idle gaps and explicit task boundaries."""
    chunks: list[list[SessionTraceEvent]] = []
    current: list[SessionTraceEvent] = []
    prev_end_ms: float | None = None
    prev_app: AppKind | None = None

    for ev in events:
        if ev.kind is TraceEventKind.TASK_BOUNDARY:
            if current:
                chunks.append(current)
                current = []
            prev_end_ms = ev.t_ms + ev.duration_ms
            continue

        gap = (ev.t_ms - prev_end_ms) if prev_end_ms is not None else 0.0
        idle_split = prev_end_ms is not None and gap >= cfg.idle_gap_ms
        app_split = (
            cfg.split_on_app_transition
            and ev.app is not None
            and prev_app is not None
            and ev.app is not prev_app
        )
        if (idle_split or app_split) and current:
            chunks.append(current)
            current = []

        current.append(ev)
        prev_end_ms = max(prev_end_ms or 0.0, ev.t_ms + ev.duration_ms)
        if ev.app is not None:
            prev_app = ev.app

    if current:
        chunks.append(current)
    return chunks


def _build_draft_nodes(
    session_id: str,
    chunk: Sequence[SessionTraceEvent],
    cfg: MiningConfig,
    region_obs: dict[tuple[AppKind, str], _RegionObs],
) -> list[_DraftNode]:
    """Fold a chunk of semantic events into contiguous app/target ``_DraftNode``s."""
    nodes: list[_DraftNode] = []
    current: _DraftNode | None = None
    current_has_anchor = False

    def flush() -> None:
        nonlocal current, current_has_anchor
        if current is not None and current.actions:
            nodes.append(current)
        current = None
        current_has_anchor = False

    for ev in chunk:
        app = ev.app
        target_key: str | None = None
        is_pointer = ev.kind in (TraceEventKind.CLICK, TraceEventKind.DOUBLE_CLICK)
        if is_pointer:
            target_key = _target_key_for(ev.target, ev.x, ev.y, cfg.spatial_grid_size)
            if app is not None:
                obs = region_obs.get((app, target_key))
                if obs is None:
                    obs = _RegionObs(app=app, target_key=target_key)
                    region_obs[(app, target_key)] = obs
                obs.add(session_id=session_id, x=ev.x, y=ev.y, target=ev.target)

        action = _action_for_event(ev, target_key=target_key, cfg=cfg)
        if action is None:
            continue

        ev_end = ev.t_ms + ev.duration_ms
        # Pure window_change without an app change doesn't force a new node.
        app_changed = current is not None and app is not None and current.app is not app
        is_new_target = (
            is_pointer
            and target_key is not None
            and current is not None
            and current_has_anchor
            and current.anchor != target_key
        )
        if app_changed or is_new_target:
            flush()

        if current is None:
            anchor = target_key if (is_pointer and target_key) else "step"
            target_label = ev.target.best_label() if (is_pointer and ev.target is not None) else None
            label_text = (
                target_label
                if target_label is not None
                else (
                    f"{app.value} {anchor.replace('_', ' ')}"
                    if app is not None
                    else anchor.replace("_", " ")
                )
            )
            current = _DraftNode(
                node_key=_node_key(app, anchor),
                app=app,
                anchor=anchor,
                label=label_text,
                start_ms=ev.t_ms,
                end_ms=ev_end,
                actions=[action],
                window_title=ev.window_title,
                has_grounded_target=bool(is_pointer and ev.target is not None),
            )
            current_has_anchor = bool(is_pointer and target_key)
        else:
            if is_pointer and target_key and not current_has_anchor:
                current.anchor = target_key
                current.node_key = _node_key(current.app, target_key)
                target_label = ev.target.best_label() if ev.target is not None else None
                if target_label:
                    current.label = target_label
                    current.has_grounded_target = True
                current_has_anchor = True
            current.actions.append(action)
            current.end_ms = max(current.end_ms, ev_end)
            if current.window_title is None and ev.window_title:
                current.window_title = ev.window_title

    flush()
    return nodes


def _split_repeated_sequences(
    nodes: list[_DraftNode],
    cfg: MiningConfig,
) -> list[list[_DraftNode]]:
    """Split a continuous multi-app chunk into repeated task instances.

    Splits only when returning to the chunk's entry node from a *different* app
    (or after an explicit app launch), keeping intra-app loops intact inside
    each workflow instance.
    """
    if not cfg.split_on_repeated_sequence or len(nodes) < cfg.min_sequence_length * 2:
        return [nodes] if nodes else []

    entry_key = nodes[0].node_key
    entry_app = nodes[0].app
    occurrences = [i for i, n in enumerate(nodes) if n.node_key == entry_key]
    if len(occurrences) < 2:
        return [nodes]

    # Collect valid restart boundaries.
    cuts: list[int] = [0]
    for idx in occurrences[1:]:
        prev_app = nodes[idx - 1].app
        starts_with_launch = any(a.kind is ActionKind.LAUNCH_APP for a in nodes[idx].actions)
        crosses_app = entry_app is not None and prev_app is not None and prev_app is not entry_app
        span_len = idx - cuts[-1]
        if span_len >= cfg.min_sequence_length and (crosses_app or starts_with_launch):
            cuts.append(idx)

    if len(cuts) == 1:
        return [nodes]

    segments: list[list[_DraftNode]] = []
    for pos, start in enumerate(cuts):
        end = cuts[pos + 1] if pos + 1 < len(cuts) else len(nodes)
        part = nodes[start:end]
        if part:
            segments.append(part)
    return segments


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _cluster_instances(
    instances: Sequence[_TaskInstance],
    cfg: MiningConfig,
) -> list[list[_TaskInstance]]:
    """Deterministically cluster repeated task instances by node-set similarity."""
    clusters: list[tuple[frozenset[str], list[_TaskInstance]]] = []
    for inst in sorted(instances, key=lambda item: (item.session_id, item.index)):
        best_idx: int | None = None
        best_score = -1.0
        for idx, (rep_set, members) in enumerate(clusters):
            sim = _jaccard(inst.node_set, rep_set)
            # Small bonus when instances start on the same entry node.
            same_entry = 0.05 if inst.entry_key == members[0].entry_key else 0.0
            if sim >= cfg.cluster_similarity and (sim + same_entry) > best_score:
                best_score = sim + same_entry
                best_idx = idx
        if best_idx is None:
            clusters.append((inst.node_set, [inst]))
        else:
            rep_set, members = clusters[best_idx]
            members.append(inst)
            clusters[best_idx] = (rep_set | inst.node_set, members)
    return [members for _, members in clusters]


def _detect_loops(
    node_ids: Sequence[str],
    edges: dict[str, dict[str, float]],
) -> tuple[str, ...]:
    """Detect self-loops and DFS back-edges deterministically."""
    loops: set[str] = set()
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

    def dfs(u: str) -> None:
        state[u] = 1
        for v in sorted(edges.get(u, ())):
            if v == u or state.get(v, 0) == 1:
                loops.add(f"{u}->{v}")
            elif state.get(v, 0) == 0:
                dfs(v)
        state[u] = 2

    for nid in sorted(node_ids):
        if state.get(nid, 0) == 0:
            dfs(nid)
    return tuple(sorted(loops))


def _canonical_actions(
    samples: Sequence[list[ActionSpec]],
    *,
    app: AppKind | None,
    valid_regions: dict[str, MinedTarget],
) -> tuple[ActionSpec, ...]:
    """Pick the most frequent representative action sequence (tie-broken stably)."""
    def sanitise(seq: list[ActionSpec]) -> tuple[ActionSpec, ...]:
        cleaned: list[ActionSpec] = []
        for act in seq:
            reg = act.params.get("region")
            if isinstance(reg, str) and reg and app is not None and reg not in valid_regions:
                params = {k: v for k, v in act.params.items() if k != "region"}
                cleaned.append(ActionSpec(kind=act.kind, label=act.label, params=params))
            else:
                cleaned.append(act)
        return tuple(cleaned)

    counter: Counter[str] = Counter()
    by_sig: dict[str, tuple[ActionSpec, ...]] = {}
    for seq in samples:
        sanitised = sanitise(seq)
        sig = repr([(a.kind.value, tuple(sorted(a.params.items(), key=lambda kv: kv[0]))) for a in sanitised])
        counter[sig] += 1
        by_sig.setdefault(sig, sanitised)

    best_sig = sorted(counter.keys(), key=lambda s: (-counter[s], s))[0]
    return by_sig[best_sig]


def _make_template_id(app_seq: Sequence[str], node_ids: Sequence[str]) -> str:
    slug = "_".join(app_seq[:3]) if app_seq else "workflow"
    digest_input = "|".join(sorted(node_ids)).encode("utf-8")
    digest = hashlib.blake2b(digest_input, digest_size=4).hexdigest()
    return f"mined_{slugify_identifier(slug, max_length=28)}_{digest}"


def _build_workflow_artifact(
    members: Sequence[_TaskInstance],
    cfg: MiningConfig,
    ui_map: MinedUiMap,
) -> MinedWorkflowArtifact | None:
    """Infer a ``MinedWorkflowArtifact`` from one cluster of repeated task instances."""
    node_counts: Counter[str] = Counter()
    node_samples: dict[str, list[_DraftNode]] = defaultdict(list)
    for inst in members:
        seen_in_inst: set[str] = set()
        for node in inst.nodes:
            node_samples[node.node_key].append(node)
            if node.node_key not in seen_in_inst:
                seen_in_inst.add(node.node_key)
                node_counts[node.node_key] += 1

    # Retain nodes meeting support threshold across instances.
    kept_keys = sorted(k for k, c in node_counts.items() if c >= cfg.min_node_support)
    if len(kept_keys) < cfg.min_sequence_length:
        return None
    kept_set = set(kept_keys)

    # Count transitions along each instance's kept-node projection.
    edge_counts: dict[str, Counter[str]] = defaultdict(Counter)
    entry_counts: Counter[str] = Counter()
    for inst in members:
        filtered = [n.node_key for n in inst.nodes if n.node_key in kept_set]
        if not filtered:
            continue
        entry_counts[filtered[0]] += 1
        for src, dst in itertools.pairwise(filtered):
            edge_counts[src][dst] += 1

    pruned_edges: dict[str, dict[str, float]] = {}
    for src in kept_keys:
        targets = {
            dst: float(count)
            for dst, count in sorted(edge_counts.get(src, Counter()).items())
            if count >= cfg.min_edge_support
        }
        if targets:
            total = sum(targets.values())
            pruned_edges[src] = {k: round(v / total, 6) for k, v in targets.items()}

    # Build TaskNode definitions.
    task_nodes: list[TaskNode] = []
    app_order: list[str] = []
    grounded_nodes = 0
    for key in kept_keys:
        samples = node_samples[key]
        app_counts = Counter(s.app for s in samples if s.app is not None)
        app: AppKind | None = (
            sorted(app_counts.items(), key=lambda kv: (-kv[1], kv[0].value))[0][0]
            if app_counts
            else None
        )
        if app is not None and app.value not in app_order:
            app_order.append(app.value)
        label_counts = Counter(s.label for s in samples if s.label)
        label = (
            sorted(label_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            if label_counts
            else key
        )
        durations = [s.duration_s for s in samples]
        expected_s = round(max(0.5, float(statistics.median(durations))), 3)
        valid_regions = ui_map.apps.get(app.value, {}) if app is not None else {}
        actions = _canonical_actions(
            [s.actions for s in samples],
            app=app,
            valid_regions=valid_regions,
        )
        if any(s.has_grounded_target for s in samples):
            grounded_nodes += 1

        task_nodes.append(
            TaskNode(
                node_id=key,
                label=label,
                actions=actions,
                transitions=pruned_edges.get(key, {}),
                expected_seconds=expected_s,
                app=app,
            )
        )

    entry_nodes = tuple(
        k for k, _ in sorted(entry_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:1]
    ) or (kept_keys[0],)
    detected_loops = _detect_loops(kept_keys, pruned_edges)
    source_sessions = tuple(sorted({inst.session_id for inst in members}))
    template_id = _make_template_id(app_order, kept_keys)
    name = (
        "Mined workflow: " + " → ".join(app_order)
        if app_order
        else f"Mined workflow ({template_id})"
    )

    # Confidence = blend of support saturation, structural consistency, and grounding quality.
    support_score = min(1.0, len(members) / max(1.0, cfg.min_workflow_support * 2.0))
    inst_sets = [inst.node_set & kept_set for inst in members]
    if len(inst_sets) >= 2:
        sims = [
            _jaccard(inst_sets[i], inst_sets[j])
            for i in range(len(inst_sets))
            for j in range(i + 1, len(inst_sets))
        ]
        consistency = sum(sims) / len(sims) if sims else 1.0
    else:
        consistency = 1.0
    grounding_ratio = grounded_nodes / max(1, len(kept_keys))
    confidence = round(clamp(0.45 * support_score + 0.35 * consistency + 0.20 * grounding_ratio, 0.0, 1.0), 4)

    template = WorkflowTemplate(
        template_id=template_id,
        name=name,
        entry_nodes=entry_nodes,
        nodes=tuple(task_nodes),
        weight=round(max(0.1, float(len(members))), 3),
        roles=(),
    )
    filtered_noise_nodes = len(node_counts) - len(kept_keys)
    return MinedWorkflowArtifact(
        template=template,
        confidence=confidence,
        support=len(members),
        distinct_sessions=len(source_sessions),
        source_sessions=source_sessions,
        detected_loops=detected_loops,
        approval=ApprovalRecord(status="draft"),
        stats={
            "nodes_kept": len(kept_keys),
            "nodes_filtered_as_noise": filtered_noise_nodes,
            "edges": sum(len(v) for v in pruned_edges.values()),
            "apps": app_order,
            "consistency": round(consistency, 4),
            "grounding_ratio": round(grounding_ratio, 4),
        },
    )


def extract_task_sequences(
    traces: Iterable[SessionTrace],
    config: MiningConfig | None = None,
) -> list[TaskSequence]:
    """Extract deterministic task node sequences without clustering/filtering.

    This is the same segmentation used internally by :func:`mine_traces`, exposed
    so self-learning evaluation can hold out whole sessions and measure which
    observed sequences a candidate bundle explains.
    """
    cfg = config or MiningConfig()
    ordered_traces = sorted(traces, key=lambda t: t.session_id)
    if not ordered_traces:
        raise ValueError("no session traces supplied")
    if cfg.require_authorised:
        unauthorised = [t.session_id for t in ordered_traces if not t.authorised]
        if unauthorised:
            raise PermissionError(
                "refusing to mine unauthorised session trace(s): " + ", ".join(unauthorised)
            )

    sequences: list[TaskSequence] = []
    for trace in ordered_traces:
        events = _normalise_events(trace, cfg)
        chunks = _split_idle_chunks(events, cfg)
        for chunk in chunks:
            draft_nodes = _build_draft_nodes(trace.session_id, chunk, cfg, {})
            for seg in _split_repeated_sequences(draft_nodes, cfg):
                if len(seg) < cfg.min_sequence_length:
                    continue
                target_keys: list[tuple[AppKind, str]] = []
                seen_targets: set[tuple[AppKind, str]] = set()
                for node in seg:
                    if node.app is None or node.anchor == "step":
                        continue
                    pair = (node.app, node.anchor)
                    if pair not in seen_targets:
                        seen_targets.add(pair)
                        target_keys.append(pair)
                sequences.append(
                    TaskSequence(
                        session_id=trace.session_id,
                        node_keys=tuple(node.node_key for node in seg),
                        target_keys=tuple(target_keys),
                    )
                )
    return sequences


def mine_traces(
    traces: Iterable[SessionTrace],
    config: MiningConfig | None = None,
) -> MinedBundle:
    """Mine workflow templates and UI target maps from one or more traces.

    Output is 100% deterministic for a given set of traces and ``config``, and
    all emitted artifacts default to ``approval.status == "draft"``.
    """
    cfg = config or MiningConfig()
    ordered_traces = sorted(traces, key=lambda t: t.session_id)
    if not ordered_traces:
        raise ValueError("no session traces supplied")

    if cfg.require_authorised:
        unauthorised = [t.session_id for t in ordered_traces if not t.authorised]
        if unauthorised:
            raise PermissionError(
                "refusing to mine unauthorised session trace(s): " + ", ".join(unauthorised)
            )

    region_obs: dict[tuple[AppKind, str], _RegionObs] = {}
    instances: list[_TaskInstance] = []
    raw_chunk_count = 0

    for trace in ordered_traces:
        events = _normalise_events(trace, cfg)
        chunks = _split_idle_chunks(events, cfg)
        raw_chunk_count += len(chunks)
        for chunk in chunks:
            draft_nodes = _build_draft_nodes(trace.session_id, chunk, cfg, region_obs)
            for seg in _split_repeated_sequences(draft_nodes, cfg):
                if len(seg) >= cfg.min_sequence_length:
                    instances.append(
                        _TaskInstance(
                            session_id=trace.session_id,
                            index=len(instances),
                            nodes=seg,
                        )
                    )

    # Filter UI region observations by min_region_support.
    apps_map: dict[str, dict[str, MinedTarget]] = defaultdict(dict)
    filtered_regions = 0
    for (app, target_key), obs in sorted(region_obs.items(), key=lambda kv: (kv[0][0].value, kv[0][1])):
        if obs.support < cfg.min_region_support:
            filtered_regions += 1
            continue
        apps_map[app.value][target_key] = obs.to_mined_target(cfg)
    mined_ui_map = MinedUiMap(
        approval=ApprovalRecord(status="draft"),
        apps={k: dict(sorted(v.items())) for k, v in sorted(apps_map.items())},
    )

    # Cluster task instances and filter low-support workflows.
    clusters = _cluster_instances(instances, cfg)
    workflows: list[MinedWorkflowArtifact] = []
    filtered_workflows = 0
    for members in clusters:
        if len(members) < cfg.min_workflow_support:
            filtered_workflows += 1
            continue
        wf = _build_workflow_artifact(members, cfg, mined_ui_map)
        if wf is None:
            filtered_workflows += 1
            continue
        workflows.append(wf)

    workflows.sort(key=lambda w: (-w.support, -w.confidence, w.template.template_id))
    session_ids = tuple(t.session_id for t in ordered_traces)
    bundle_digest = hashlib.blake2b(
        "|".join((*session_ids, *(w.template.template_id for w in workflows))).encode("utf-8"),
        digest_size=4,
    ).hexdigest()
    return MinedBundle(
        bundle_id=f"mined-bundle-{bundle_digest}",
        source_sessions=session_ids,
        config=cfg.model_dump(mode="json"),
        workflows=tuple(workflows),
        ui_map=mined_ui_map,
        approval=ApprovalRecord(status="draft"),
        stats={
            "sessions": len(ordered_traces),
            "raw_chunks": raw_chunk_count,
            "instances_extracted": len(instances),
            "clusters_total": len(clusters),
            "workflows_emitted": len(workflows),
            "workflows_filtered_as_noise": filtered_workflows,
            "regions_emitted": mined_ui_map.total_targets(),
            "regions_filtered_as_noise": filtered_regions,
        },
    )


def mine_session(
    trace: SessionTrace,
    config: MiningConfig | None = None,
) -> MinedBundle:
    """Convenience wrapper for mining a single :class:`SessionTrace`."""
    return mine_traces([trace], config=config)
