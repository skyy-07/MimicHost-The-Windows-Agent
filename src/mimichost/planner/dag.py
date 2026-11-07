"""DAG traversal with stochastic routing and loop guards.

Each workflow is a graph of :class:`TaskNode` objects.  Traversal is a random
walk over the weighted transition table, which is what makes two runs of the
same template differ: one invoice is paid immediately, another is re-read
twice and parked for tomorrow.

A loop guard caps repeated visits per node so a high self-transition
probability (e.g. "read another email") cannot stall a run.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from mimichost.models import TaskNode, WorkflowTemplate

__all__ = ["DagWalker", "WalkStats"]


@dataclass
class WalkStats:
    nodes_visited: int = 0
    repeated_visits: int = 0
    expected_seconds: float = 0.0
    visited: list[str] = field(default_factory=list)


class DagWalker:
    """Iterate over the nodes of a workflow for one execution."""

    def __init__(
        self,
        template: WorkflowTemplate,
        rng: object,
        *,
        max_nodes: int = 80,
        max_visits_per_node: int = 3,
    ) -> None:
        self.template = template
        self.rng = rng
        self.max_nodes = max_nodes
        self.max_visits_per_node = max_visits_per_node
        self._nodes = template.node_map()
        self.stats = WalkStats()

    def _pick_entry(self) -> TaskNode:
        entries = [self._nodes[n] for n in self.template.entry_nodes if n in self._nodes]
        if not entries:
            # Defensive: fall back to any node so a malformed template still runs.
            return next(iter(self._nodes.values()))
        return entries[self.rng.randrange(len(entries))]  # type: ignore[attr-defined]

    def __iter__(self) -> Iterator[TaskNode]:
        counts: dict[str, int] = {}
        node = self._pick_entry()
        for _ in range(self.max_nodes):
            counts[node.node_id] = counts.get(node.node_id, 0) + 1
            if counts[node.node_id] > self.max_visits_per_node:
                break
            self.stats.nodes_visited += 1
            self.stats.repeated_visits += counts[node.node_id] > 1
            self.stats.expected_seconds += node.expected_seconds
            self.stats.visited.append(node.node_id)
            yield node

            transitions = {
                k: v for k, v in node.normalized_transitions().items()
                if k in self._nodes and counts.get(k, 0) < self.max_visits_per_node
            }
            if not transitions:
                return
            target = self._weighted_choice(transitions)
            node = self._nodes[target]

    def _weighted_choice(self, weights: dict[str, float]) -> str:
        total = sum(weights.values())
        pick = self.rng.random() * total  # type: ignore[attr-defined]
        last = next(iter(weights))
        for key, w in weights.items():
            last = key
            pick -= w
            if pick <= 0:
                return key
        return last
