"""Workflow content generation.

The planner never types lorem ipsum.  Documents carry plausible business
identifiers, amounts, ticket text and mail bodies drawn from templates keyed
by role, so the resulting keystroke stream has realistic token lengths,
punctuation and capitalisation — all of which feed the typing model.

``ContentProvider.render()`` performs single-pass ``{placeholder}``
substitution; unknown placeholders are left intact rather than raising, which
keeps new workflow templates cheap to add.
"""

from __future__ import annotations

import random
import re
from datetime import date, timedelta

from mimichost.models import Persona

__all__ = ["ContentProvider"]

_SLOT = re.compile(r"\{([a-z_]+)\}")

_VENDORS = (
    "Northwind Logistics", "Brightline Components", "Helix Industrial",
    "Cobalt Office Supply", "Meridian Freight", "Atlas Packaging",
    "Silverleaf Consulting", "Kestrel Analytics",
)

_EMAIL_BODIES = (
    "Hi {first},\n\nI've posted the invoice against {order_number}. The amount "
    "matches the purchase order and the ledger is updated.\n\nLet me know if "
    "anything looks off before the close.\n\nThanks,\n{name}\n",
    "Morning,\n\nQuick update on {order_number}: the goods receipt came through "
    "this morning, so I've cleared the line and released it for payment.\n\n"
    "Best,\n{name}\n",
    "Hello,\n\nCould you double-check the unit price on {order_number}? It is a "
    "little above the quote we agreed in March. I have held the posting until "
    "we confirm.\n\nRegards,\n{name}\n",
)

_REPLIES = (
    "Thanks, got it — I'll take a look this afternoon.",
    "Confirmed, the figures match on my side.",
    "Makes sense. Let's pick it up in the stand-up tomorrow.",
    "Acknowledged. I've updated the tracker accordingly.",
    "Good catch, I'll re-run the numbers and ping you.",
)

_TICKET_COMMENTS = (
    "User reports intermittent failures since the last update. Reproduced on the "
    "staging host; collecting logs before escalating to the platform team.",
    "Checked the service account — password expiry is the likely cause. "
    "Rotation is scheduled for tonight's maintenance window.",
    "Cleared the local cache and re-registered the client. Monitoring for 24h "
    "before closing the ticket.",
    "Issue appears to be isolated to the branch office VPN pool. Raising with "
    "network operations.",
)

_TICKET_NOTES = (
    "Resolved: stale DNS entry on the client. Flushed cache and confirmed "
    "connectivity.",
    "Escalated to Tier 2 with event logs attached. Awaiting vendor response.",
    "Workaround applied; permanent fix tracked under CHG-{change}.",
)

_CODE_COMMENTS = (
    "Looks good overall. One nit: the retry loop should back off exponentially "
    "instead of sleeping a fixed interval.",
    "Can we add a regression test for the empty-input case before merging?",
    "Nice simplification. I'd rename `handle` to `dispatch` for clarity, but "
    "that's non-blocking.",
    "The error path swallows the original exception — worth preserving it with "
    "`raise ... from exc`.",
)

_CHAT_REPLIES = (
    "sure, give me 10",
    "yep — deploying now",
    "can you send the link?",
    "I'll take that one",
    "on a call, back in 15",
    "thanks!",
    "makes sense 👍",
)

_LEGAL_NOTES = (
    "Liability cap is inconsistent with our standard position; propose 12 months "
    "of fees instead of unlimited.",
    "Termination for convenience needs 60 days' notice, not 30.",
    "Data processing addendum is missing the sub-processor list — request it "
    "before signature.",
)

_SCHEDULING = (
    "Hi {first},\n\nThanks for applying. Would you be free for a 30 minute "
    "introductory call this week? I have Thursday 14:00 or Friday 10:30 open.\n\n"
    "Best,\n{name}\n",
    "Hello {first},\n\nWe'd like to move you to the next stage. Could you share "
    "a couple of slots that work for you over the next few days?\n\nKind regards,\n"
    "{name}\n",
)


class ContentProvider:
    """Deterministic, persona-aware content generator."""

    def __init__(self, persona: Persona, rng: random.Random, today: date | None = None) -> None:
        self.persona = persona
        self.rng = rng
        self.today = today or date.today()
        first, _, last = persona.display_name.partition(" ")
        self._first = first
        self._last = last or first
        self._email = f"{first.lower()}.{self._last.lower()}@corp.example"

    # -- primitives --------------------------------------------------------
    def order_number(self) -> str:
        return f"PO-{self.today.year}-{self.rng.randrange(10000, 99999)}"

    def ticket_id(self) -> str:
        return f"INC{self.rng.randrange(100000, 999999)}"

    def amount(self) -> str:
        return f"{self.rng.uniform(140.0, 24800.0):,.2f}"

    def vendor(self) -> str:
        return self.rng.choice(_VENDORS)

    def contact_email(self) -> str:
        if self.persona.social_contacts:
            cid = self.rng.choice(self.persona.social_contacts)
            return f"{cid.lower()}@corp.example"
        return f"colleague{self.rng.randrange(1, 99)}@corp.example"

    def report_row(self) -> str:
        return (
            f"{self.rng.uniform(80_000, 420_000):.0f}\t"
            f"{self.rng.uniform(75_000, 415_000):.0f}\t"
            f"{self.rng.uniform(-4.5, 9.5):.1f}%\t"
        )

    # -- narrative content -------------------------------------------------
    def email_body(self) -> str:
        return self.rng.choice(_EMAIL_BODIES).format(
            first=self._first, name=self._first, order_number=self.order_number()
        )

    def email_reply(self) -> str:
        return self.rng.choice(_REPLIES)

    def ticket_comment(self) -> str:
        return self.rng.choice(_TICKET_COMMENTS)

    def ticket_note(self) -> str:
        return self.rng.choice(_TICKET_NOTES).format(change=self.rng.randrange(1000, 9999))

    def code_comment(self) -> str:
        return self.rng.choice(_CODE_COMMENTS)

    def chat_reply(self) -> str:
        return self.rng.choice(_CHAT_REPLIES)

    def legal_note(self) -> str:
        return self.rng.choice(_LEGAL_NOTES)

    def scheduling_note(self) -> str:
        return self.rng.choice(_SCHEDULING).format(first=self._first, name=self._first)

    def report_commentary(self) -> str:
        delta = self.rng.uniform(-6.0, 11.0)
        direction = "ahead of" if delta >= 0 else "behind"
        return (
            f"Revenue for the period finished {abs(delta):.1f}% {direction} plan, "
            f"driven mainly by the {self.vendor()} renewal and a stronger than "
            "expected close in the mid-market segment. Operating costs were flat "
            "against forecast; no material variances to report."
        )

    # -- rendering ---------------------------------------------------------
    def variables(self) -> dict[str, str]:
        return {
            "order_number": self.order_number(),
            "amount": self.amount(),
            "vendor": self.vendor(),
            "contact_email": self.contact_email(),
            "email_body": self.email_body(),
            "email_reply": self.email_reply(),
            "ticket_comment": self.ticket_comment(),
            "ticket_note": self.ticket_note(),
            "code_comment": self.code_comment(),
            "chat_reply": self.chat_reply(),
            "legal_note": self.legal_note(),
            "scheduling_note": self.scheduling_note(),
            "report_commentary": self.report_commentary(),
            "report_row": self.report_row(),
            "name": self._first,
            "first": self._first,
        }

    def render(self, template: str) -> str:
        """Single-pass substitution so templates may contain literal braces."""
        values = self.variables()
        return _SLOT.sub(lambda m: values.get(m.group(1), m.group(0)), template)

    # -- calibration corpus ------------------------------------------------
    def realistic_corpus(self, words: int = 400) -> str:
        """A typing sample whose bigram statistics resemble the persona's work."""
        pool: list[str] = []
        pool += self.email_body().split()
        pool += self.ticket_comment().split()
        pool += self.report_commentary().split()
        pool += self.code_comment().split()
        out: list[str] = []
        while len(out) < words:
            batch = list(pool)
            self.rng.shuffle(batch)
            out.extend(batch)
        return " ".join(out[:words]) + "."


def business_days(start: date, count: int) -> list[date]:
    out: list[date] = []
    d = start
    while len(out) < count:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out
