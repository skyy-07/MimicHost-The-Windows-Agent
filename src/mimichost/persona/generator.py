"""Persona synthesis and the inter-employee communication graph.

A persona is more than a name: it carries the motor constants (WPM, tremor,
Fitts coefficients), the schedule, and the application mix that every other
module reads from.  Values are drawn from role-conditioned distributions so a
cohort of personas is *jointly* plausible — a junior helpdesk analyst and a
principal engineer do not type or work the same hours.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import time

from mimichost.models import (
    DEFAULT_APPS,
    AppKind,
    AppProfile,
    Chronotype,
    Persona,
    Role,
    Seniority,
)

__all__ = ["PersonaFactory", "SocialGraph", "cohort"]

_FIRST_NAMES = (
    "Amara", "Priya", "Jonas", "Wei", "Fatima", "Diego", "Lena", "Kofi",
    "Sofia", "Arjun", "Marta", "Hiro", "Nadia", "Tomas", "Ishaan", "Grace",
    "Omar", "Elena", "Rahul", "Yara", "Marcus", "Anika", "Noah", "Zara",
    "Ethan", "Mei", "Lucas", "Aisha", "Viktor", "Camila",
)
_LAST_NAMES = (
    "Okafor", "Sharma", "Berg", "Zhang", "Haddad", "Alvarez", "Novak", "Mensah",
    "Iyer", "Rossi", "Kovacs", "Tanaka", "Silva", "Nielsen", "Patel", "Moreau",
    "Rahman", "Petrova", "Mehta", "Hassan", "Lindqvist", "Costa", "Weber", "Adeyemi",
)

_DEPARTMENTS: dict[Role, tuple[str, ...]] = {
    Role.FINANCE: ("Accounts Payable", "Financial Reporting", "Treasury"),
    Role.HR: ("People Operations", "Talent Acquisition", "Compensation"),
    Role.ENGINEERING: ("Platform", "Applications", "Site Reliability"),
    Role.SALES: ("Enterprise Sales", "Revenue Operations", "Partnerships"),
    Role.IT_OPERATIONS: ("Service Desk", "Infrastructure", "Identity & Access"),
    Role.LEGAL: ("Commercial Contracts", "Compliance", "Privacy"),
    Role.EXECUTIVE: ("Office of the CFO", "Office of the CTO", "Operations"),
}

#: (wpm_mean, wpm_sd) by seniority.  Older staff skew slightly slower but more
#: accurate; this is a coarse, defensible prior, not a stereotype engine.
_WPM: dict[Seniority, tuple[float, float]] = {
    Seniority.JUNIOR: (48.0, 9.0),
    Seniority.MID: (56.0, 10.0),
    Seniority.SENIOR: (61.0, 11.0),
    Seniority.PRINCIPAL: (58.0, 12.0),
}

_TYPO_RATE: dict[Seniority, float] = {
    Seniority.JUNIOR: 0.022,
    Seniority.MID: 0.017,
    Seniority.SENIOR: 0.013,
    Seniority.PRINCIPAL: 0.014,
}

#: Application mix by role.  Values multiply the profile's base weight.
_ROLE_APPS: dict[Role, dict[AppKind, float]] = {
    Role.FINANCE: {AppKind.SPREADSHEET: 2.4, AppKind.EMAIL: 1.6, AppKind.PDF_READER: 1.5,
                   AppKind.BROWSER: 1.4, AppKind.CHAT: 1.2},
    Role.HR: {AppKind.EMAIL: 2.0, AppKind.BROWSER: 2.0, AppKind.CHAT: 1.6,
              AppKind.WORD_PROCESSOR: 1.4},
    Role.ENGINEERING: {AppKind.BROWSER: 2.2, AppKind.TERMINAL: 2.0, AppKind.CHAT: 1.8,
                       AppKind.EMAIL: 1.0},
    Role.SALES: {AppKind.EMAIL: 2.2, AppKind.CHAT: 1.8, AppKind.BROWSER: 1.6,
                 AppKind.SPREADSHEET: 1.4, AppKind.WORD_PROCESSOR: 0.9},
    Role.IT_OPERATIONS: {AppKind.TERMINAL: 2.6, AppKind.BROWSER: 1.6, AppKind.CHAT: 1.4,
                         AppKind.EMAIL: 1.4},
    Role.LEGAL: {AppKind.WORD_PROCESSOR: 2.6, AppKind.PDF_READER: 2.0, AppKind.EMAIL: 1.8,
                 AppKind.BROWSER: 1.0},
    Role.EXECUTIVE: {AppKind.EMAIL: 2.2, AppKind.CHAT: 1.8, AppKind.BROWSER: 1.4,
                     AppKind.SPREADSHEET: 1.2},
}

#: Working hours by seniority: principals start earlier and finish later.
_HOURS: dict[Seniority, tuple[tuple[int, int], tuple[int, int]]] = {
    Seniority.JUNIOR: ((8, 50), (17, 20)),
    Seniority.MID: ((8, 40), (17, 40)),
    Seniority.SENIOR: ((8, 15), (18, 10)),
    Seniority.PRINCIPAL: ((7, 55), (18, 45)),
}


@dataclass
class SocialGraph:
    """Weighted communication graph between personas.

    Edge weight = expected messages per day.  Homophily is applied at
    generation time (same department, then same role), which reproduces the
    cluster structure seen in real mail/chat corpora.
    """

    nodes: list[str] = field(default_factory=list)
    display: dict[str, str] = field(default_factory=dict)
    edges: dict[tuple[str, str], float] = field(default_factory=dict)

    def add(self, persona: Persona) -> None:
        self.nodes.append(persona.persona_id)
        self.display[persona.persona_id] = persona.display_name

    def link(self, a: str, b: str, weight: float) -> None:
        if a == b or weight <= 0:
            return
        key = (a, b) if a < b else (b, a)
        self.edges[key] = self.edges.get(key, 0.0) + weight

    def neighbours(self, node: str, rng: random.Random) -> str:
        """Pick a contact, weighted by edge strength (self if isolated)."""
        candidates = [
            (other, w) for (a, b), w in self.edges.items()
            if node in (a, b) for other in ((b,) if a == node else (a,))
        ]
        if not candidates:
            return node
        total = sum(w for _, w in candidates)
        pick = rng.random() * total
        for other, w in candidates:
            pick -= w
            if pick <= 0:
                return other
        return candidates[-1][0]

    def as_dict(self) -> dict[str, list[tuple[str, float]]]:
        out: dict[str, list[tuple[str, float]]] = {n: [] for n in self.nodes}
        for (a, b), w in sorted(self.edges.items(), key=lambda kv: -kv[1]):
            out[a].append((b, round(w, 2)))
            out[b].append((a, round(w, 2)))
        return out


class PersonaFactory:
    """Deterministic persona generator.

    The same seed always yields the same cohort, which keeps demo runs and
    regression fixtures stable.
    """

    def __init__(self, seed: int = 20260101) -> None:
        self.seed = seed
        self._rng = random.Random(seed)

    def create(
        self,
        *,
        persona_id: str | None = None,
        role: Role | None = None,
        seniority: Seniority | None = None,
        display_name: str | None = None,
    ) -> Persona:
        rng = self._rng
        role = role or rng.choice(list(Role))
        seniority = seniority or rng.choices(
            [Seniority.JUNIOR, Seniority.MID, Seniority.SENIOR, Seniority.PRINCIPAL],
            weights=[0.22, 0.44, 0.26, 0.08],
        )[0]
        pid = persona_id or f"P-{rng.randrange(10_000, 99_999)}"
        name = display_name or f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}"

        wpm_mu, wpm_sd = _WPM[seniority]
        if role is Role.ENGINEERING:
            wpm_mu += 4.0
        if role is Role.LEGAL:
            wpm_mu -= 3.0
        wpm = max(28.0, min(95.0, rng.gauss(wpm_mu, wpm_sd)))

        start_h, end_h = _HOURS[seniority]
        # Chronotype skews the self-selected schedule.
        chrono = rng.choices(
            [Chronotype.LARK, Chronotype.INTERMEDIATE, Chronotype.OWL],
            weights=[0.24, 0.52, 0.24],
        )[0]
        shift_min = {Chronotype.LARK: -45, Chronotype.INTERMEDIATE: 0, Chronotype.OWL: 50}[chrono]
        start = _shift_time(start_h, shift_min + int(rng.gauss(0, 18)))
        end = _shift_time(end_h, int(shift_min * 0.6 + rng.gauss(0, 22)))
        lunch = _shift_time((12, 30), int(rng.gauss(0, 25)))

        apps = self._apps_for(role)

        return Persona(
            persona_id=pid,
            display_name=name,
            role=role,
            seniority=seniority,
            department=rng.choice(_DEPARTMENTS[role]),
            chronotype=chrono,
            work_start=start,
            work_end=end,
            lunch_start=lunch,
            lunch_minutes=max(20, min(85, int(rng.gauss(42, 7)))),
            absence_probability=round(rng.uniform(0.01, 0.08), 3),
            baseline_wpm=round(wpm, 1),
            digraph_sigma=round(rng.uniform(0.20, 0.32), 3),
            typo_rate=_TYPO_RATE[seniority] * rng.uniform(0.75, 1.3),
            typo_detection_rate=round(rng.uniform(0.74, 0.92), 3),
            fitts_a_ms=round(max(45.0, min(250.0, rng.gauss(118, 16))), 1),
            fitts_b_ms=round(max(70.0, min(250.0, rng.gauss(132, 18))), 1),
            tremor_amplitude=round(rng.uniform(0.35, 1.0), 3),
            tremor_frequency_hz=round(rng.uniform(8.2, 11.2), 2),
            overshoot_rate=round(rng.uniform(0.08, 0.26), 3),
            fatigue_per_hour=round(rng.uniform(0.035, 0.075), 3),
            distraction_rate_per_hour=round(rng.uniform(1.2, 4.2), 2),
            attention_span_minutes=round(rng.uniform(14, 38), 1),
            apps=apps,
        )

    def _apps_for(self, role: Role) -> tuple[AppProfile, ...]:
        multipliers = _ROLE_APPS[role]
        out = []
        for app in DEFAULT_APPS:
            m = multipliers.get(app.kind, 0.6)
            out.append(app.model_copy(update={"weight": round(app.weight * m, 3)}))
        return tuple(out)

    def cohort(self, n: int = 8) -> list[Persona]:
        """Generate a departmentally coherent cohort plus its social graph."""
        rng = self._rng
        roles = rng.choices(
            [Role.FINANCE, Role.HR, Role.ENGINEERING, Role.SALES, Role.IT_OPERATIONS, Role.LEGAL],
            weights=[0.24, 0.12, 0.24, 0.18, 0.14, 0.08],
            k=n,
        )
        people = [self.create(role=r) for r in roles]
        # Force at least one of each of the common roles for a richer demo.
        if n >= 4 and not any(p.role is Role.IT_OPERATIONS for p in people):
            people[0] = self.create(role=Role.IT_OPERATIONS)
        graph = build_social_graph(people, seed=self.seed)
        neighbours = graph.as_dict()
        return [
            p.model_copy(
                update={"social_contacts": tuple(c for c, _ in neighbours.get(p.persona_id, []))}
            )
            for p in people
        ]


def build_social_graph(people: list[Persona], seed: int = 0) -> SocialGraph:
    rng = random.Random(seed ^ 0x5EED)
    g = SocialGraph()
    for p in people:
        g.add(p)
    by_dept: dict[str, list[Persona]] = {}
    for p in people:
        by_dept.setdefault(p.department, []).append(p)

    for i, a in enumerate(people):
        for b in people[i + 1 :]:
            base = rng.uniform(0.2, 1.6)
            if a.department == b.department:
                base *= 3.4
            if a.role == b.role:
                base *= 1.7
            # Reports-to skew: seniors talk to seniors and to their juniors.
            if a.seniority is not b.seniority:
                base *= 0.8
            if rng.random() < 0.22:
                base *= 0.15  # some pairs barely interact
            g.link(a.persona_id, b.persona_id, base)
    return g


def _shift_time(hm: tuple[int, int], minutes: int) -> time:
    total = hm[0] * 60 + hm[1] + minutes
    total = max(0, min(23 * 60 + 59, total))
    return time(total // 60, total % 60)


def cohort(n: int = 8, seed: int = 20260101) -> list[Persona]:
    """Module-level convenience wrapper."""
    return PersonaFactory(seed).cohort(n)
