"""Planner: DAG traversal, policy weights and workflow integrity."""

from __future__ import annotations

import random
from datetime import datetime

from mimichost.models import AppKind, Role
from mimichost.persona.generator import PersonaFactory
from mimichost.planner.catalog import UI_MAP, WORKFLOWS, templates_for_role
from mimichost.planner.dag import DagWalker
from mimichost.planner.mdp import PolicyState, SessionScheduler


class TestCatalog:
    def test_all_workflow_edges_resolve(self) -> None:
        for template in WORKFLOWS.values():
            nodes = template.node_map()
            for node in template.nodes:
                for target in node.transitions:
                    assert target in nodes, f"{template.template_id}:{node.node_id} -> {target}"
            for entry in template.entry_nodes:
                assert entry in nodes

    def test_every_workflow_has_a_terminal_path(self) -> None:
        for template in WORKFLOWS.values():
            nodes = template.node_map()
            terminal = [n for n in nodes.values() if not n.transitions]
            assert terminal, f"{template.template_id} has no terminal node"

    def test_ui_map_covers_all_app_kinds(self) -> None:
        for kind in AppKind:
            assert kind in UI_MAP, f"missing UI regions for {kind}"
            assert UI_MAP[kind]

    def test_regions_stay_inside_the_desktop(self) -> None:
        for app, regions in UI_MAP.items():
            for name, region in regions.items():
                assert 0.0 < region.cx < 1.0, f"{app}:{name}"
                assert 0.0 < region.cy < 1.0, f"{app}:{name}"
                assert region.w > 0 and region.h > 0

    def test_role_filtering(self) -> None:
        engineering = {t.template_id for t in templates_for_role(Role.ENGINEERING)}
        assert "code_review" in engineering
        assert "contract_review" not in engineering
        finance = {t.template_id for t in templates_for_role(Role.FINANCE)}
        assert "invoice_processing" in finance


class TestDagWalker:
    def test_walks_to_termination(self) -> None:
        for tid, template in WORKFLOWS.items():
            walker = DagWalker(template, random.Random(3))
            visited = list(walker)
            assert visited, tid
            assert len(visited) <= 80

    def test_loops_are_capped(self) -> None:
        template = WORKFLOWS["email_triage"]  # has self-transitions
        walker = DagWalker(template, random.Random(1), max_visits_per_node=2)
        visited = list(walker)
        counts: dict[str, int] = {}
        for node in visited:
            counts[node.node_id] = counts.get(node.node_id, 0) + 1
        assert max(counts.values()) <= 2

    def test_deterministic(self) -> None:
        a = [n.node_id for n in DagWalker(WORKFLOWS["ticket_triage"], random.Random(8))]
        b = [n.node_id for n in DagWalker(WORKFLOWS["ticket_triage"], random.Random(8))]
        assert a == b

    def test_stats_accumulate(self) -> None:
        walker = DagWalker(WORKFLOWS["report_prep"], random.Random(5))
        list(walker)
        assert walker.stats.nodes_visited > 0
        assert walker.stats.expected_seconds > 0


class TestPolicy:
    def setup_method(self) -> None:
        self.persona = PersonaFactory(seed=21).create(
            role=Role.FINANCE, persona_id="P-POL", display_name="Policy Test"
        )
        self.scheduler = SessionScheduler(self.persona, random.Random(2))
        self.when = datetime(2026, 3, 4, 10, 0)

    def test_utilities_cover_all_role_templates(self) -> None:
        state = PolicyState(now=self.when)
        utilities = self.scheduler.utilities(state)
        expected = {t.template_id for t in templates_for_role(self.persona.role)}
        assert set(utilities) == expected

    def test_fatigue_depresses_effortful_work(self) -> None:
        rested = self.scheduler.utilities(PolicyState(now=self.when, fatigue=0.0))
        tired = self.scheduler.utilities(PolicyState(now=self.when, fatigue=0.9))
        # Administrative low-effort workflows are barely affected; heavy ones are.
        assert tired["invoice_processing"] <= rested["invoice_processing"]
        assert tired["email_triage"] > tired["invoice_processing"]

    def test_picks_only_eligible_workflows(self) -> None:
        state = PolicyState(now=self.when)
        allowed = {t.template_id for t in templates_for_role(self.persona.role)}
        for _ in range(200):
            assert self.scheduler.pick_workflow(state).template_id in allowed

    def test_distraction_timer_is_in_the_future(self) -> None:
        later = self.scheduler.next_distraction_at(self.when, 0.5)
        assert later > self.when

    def test_idle_gap_is_bounded(self) -> None:
        gap = self.scheduler.idle_gap_seconds(self.when)
        assert 0 < gap <= 900
