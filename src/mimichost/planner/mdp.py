"""Hierarchical task selection as a softmax MDP.

Formulation
-----------
* **State** ``s = (time, fatigue, last_app, recency, budget)`` — a compact
  summary of the persona's cognitive situation.
* **Actions** ``A(s)`` — the role-eligible workflow templates plus ``idle``.
* **Transition** — executing a workflow advances the clock by its realised
  duration; the next state is deterministic in ``s`` and the workflow.
* **Reward** — ``r(s, a) = log prior(a) + novelty(a) - effort(a) * fatigue``.
* **Policy** — ``pi(a|s) = softmax(beta * r(s, a))``.

This is a deliberate simplification of a full POMDP: the persona does not
plan over a horizon, it re-plans greedily after every workflow.  That is also
how people actually behave, and it keeps the schedule from drifting into
implausible task soup.

Interruptions are a separate, competing process: a self-interruption timer is
sampled from the persona's attention span and, when it fires, pre-empts the
current workflow with a short distractor task.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from mimichost.models import Persona, WorkflowTemplate, clamp
from mimichost.persona.circadian import CircadianEngine, DayWindow
from mimichost.planner.catalog import WORKFLOWS, templates_for_role

__all__ = ["PolicyState", "SessionScheduler"]


@dataclass
class PolicyState:
    now: datetime
    fatigue: float = 0.0
    last_app: str | None = None
    workflow_counts: dict[str, int] = field(default_factory=dict)
    minutes_since_break: float = 0.0


@dataclass(frozen=True, slots=True)
class ScheduledWorkflow:
    template: WorkflowTemplate
    started_at: datetime
    minutes_budget: float


class SessionScheduler:
    """Chooses what the persona does next."""

    #: Inverse temperature of the softmax policy.  Lower = more random.
    BETA = 1.35

    def __init__(
        self,
        persona: Persona,
        rng: object,
        circadian: CircadianEngine | None = None,
        *,
        templates: Sequence[WorkflowTemplate] | None = None,
    ) -> None:
        self.persona = persona
        self.rng = rng
        self.circadian = circadian or CircadianEngine(persona)
        if templates is not None:
            self._templates = list(templates)
            self._template_map = {t.template_id: t for t in self._templates}
        else:
            self._templates = templates_for_role(persona.role)
            self._template_map = dict(WORKFLOWS)

    # -- day plumbing ------------------------------------------------------
    def window_for(self, day: date) -> DayWindow | None:
        return self.circadian.window_for(day, self.rng)

    def should_start_lunch(self, state: PolicyState, window: DayWindow) -> bool:
        return window.lunch_start <= state.now < window.lunch_end

    def lunch_end(self, window: DayWindow) -> datetime:
        return window.lunch_end

    # -- policy ------------------------------------------------------------
    def _effort(self, template: WorkflowTemplate) -> float:
        """Rough cognitive load in ``[0, 1]`` from total expected duration."""
        total = sum(n.expected_seconds for n in template.nodes)
        # DAGs are not fully traversed; scale by a typical path length.
        typical = total / max(1, len(template.nodes)) * 2.6
        return clamp(typical / 420.0, 0.15, 1.0)

    def utilities(self, state: PolicyState) -> dict[str, float]:
        out: dict[str, float] = {}
        for t in self._templates:
            prior = math.log(max(1e-6, t.weight))
            done = state.workflow_counts.get(t.template_id, 0)
            novelty = 0.55 / (1.0 + done)
            effort_penalty = 1.15 * self._effort(t) * state.fatigue
            # Late in the day, low-effort admin work wins.
            if t.template_id in {"email_triage", "chat_sync"}:
                effort_penalty *= 0.45
            out[t.template_id] = prior + novelty - effort_penalty
        return out

    def pick_workflow(self, state: PolicyState) -> WorkflowTemplate:
        if not self._templates:
            return WORKFLOWS["email_triage"]
        utilities = self.utilities(state)
        ids = list(utilities)
        peak = max(utilities.values())
        weights = [math.exp(self.BETA * (utilities[i] - peak)) for i in ids]
        total = sum(weights)
        pick = self.rng.random() * total  # type: ignore[attr-defined]
        for tid, w in zip(ids, weights, strict=True):
            pick -= w
            if pick <= 0:
                return self._template_map[tid]
        return self._template_map[ids[-1]]

    # -- interruptions -----------------------------------------------------
    def next_distraction_at(self, now: datetime, fatigue: float) -> datetime:
        """When the persona's attention next wanders.

        The gap is exponential with the fatigue-scaled self-interruption
        hazard, clamped so that a wandering mind can fire as often as every
        two minutes but never less than every 90 minutes.
        """
        hazard = self.circadian.distraction_hazard(now) * (1.0 + 0.35 * clamp(fatigue, 0.0, 1.0))
        mean_minutes = 1.0 / max(1e-4, hazard)
        gap = self.rng.expovariate(1.0 / mean_minutes)  # type: ignore[attr-defined]
        gap = clamp(gap, 2.0, 90.0)
        return now + timedelta(minutes=gap)

    def distraction_fires(self, at: datetime, deadline: datetime) -> bool:
        """Bernoulli test when the attention timer expires."""
        window = self.circadian.window_for(at.date())
        if window is None or at >= deadline or window.in_lunch(at):
            return False
        f = self.circadian.fatigue_at(at)
        p = clamp(0.32 + 0.45 * f, 0.0, 0.85)
        return bool(self.rng.random() < p)  # type: ignore[attr-defined]

    def distraction_template(self) -> WorkflowTemplate:
        """Most micro-breaks are chat peeks; the rest are news."""
        if self.rng.random() < 0.55:  # type: ignore[attr-defined]
            return WORKFLOWS["chat_sync"]
        return WORKFLOWS["news_distraction"]

    # -- idle --------------------------------------------------------------
    def idle_gap_seconds(self, now: datetime) -> float:
        return self.circadian.sample_gap_seconds(now, self.rng, maximum=780.0)
