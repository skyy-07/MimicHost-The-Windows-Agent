"""Screen-region map and the workflow library.

Two things live here:

* ``UI_MAP`` — normalised rectangles for the widgets a persona interacts with,
  per application class.  The kinematics engine samples a point inside a
  region rather than aiming at a pixel, which is what produces realistic
  target-to-target variation.
* ``WORKFLOWS`` — the directed acyclic task graphs.  Each node bundles the
  actions a person performs plus the expected duration, and nodes are joined
  by weighted transitions so the same template produces different sessions.

Coordinates are fractions of the virtual desktop: ``(cx, cy, w, h)``.
"""

from __future__ import annotations

from dataclasses import dataclass

from mimichost.models import ActionKind, ActionSpec, AppKind, Role, TaskNode, WorkflowTemplate

__all__ = ["UI_MAP", "WORKFLOWS", "Region", "act", "templates_for_role"]


@dataclass(frozen=True, slots=True)
class Region:
    """A clickable rectangle in normalised desktop coordinates."""

    cx: float
    cy: float
    w: float = 0.03
    h: float = 0.02
    label: str = ""

    def point(self, rng: object, desktop: tuple[int, int] = (1920, 1080)) -> tuple[float, float]:
        """Sample a plausible click point.

        Humans aim at the visual centre of a control but land with a small
        bias; a Gaussian with sigma = one third of the half-width reproduces
        the resulting distribution without ever missing the control.
        """
        sx = max(0.4, self.w * desktop[0] / 6.0)
        sy = max(0.4, self.h * desktop[1] / 6.0)
        x = (self.cx + rng.gauss(0.0, sx / desktop[0])) * desktop[0]  # type: ignore[attr-defined]
        y = (self.cy + rng.gauss(0.0, sy / desktop[1])) * desktop[1]  # type: ignore[attr-defined]
        half_w = self.w * desktop[0] / 2.0
        half_h = self.h * desktop[1] / 2.0
        x = max(self.cx * desktop[0] - half_w, min(self.cx * desktop[0] + half_w, x))
        y = max(self.cy * desktop[1] - half_h, min(self.cy * desktop[1] + half_h, y))
        return (x, y)

    def width_px(self, desktop: tuple[int, int] = (1920, 1080)) -> float:
        return max(6.0, self.w * desktop[0])


UI_MAP: dict[AppKind, dict[str, Region]] = {
    AppKind.BROWSER: {
        "address_bar": Region(0.46, 0.052, 0.52, 0.018, "address bar"),
        "tab_strip": Region(0.30, 0.018, 0.20, 0.014, "tab strip"),
        "page_body": Region(0.50, 0.52, 0.72, 0.62, "page body"),
        "search_box": Region(0.50, 0.175, 0.36, 0.042, "search field"),
        "first_result": Region(0.47, 0.315, 0.62, 0.035, "first result"),
        "primary_button": Region(0.62, 0.78, 0.14, 0.035, "primary button"),
        "sidebar_link": Region(0.12, 0.42, 0.16, 0.028, "sidebar link"),
    },
    AppKind.SPREADSHEET: {
        "cell_grid": Region(0.34, 0.46, 0.52, 0.62, "cell grid"),
        "first_cell": Region(0.115, 0.235, 0.035, 0.016, "cell A1"),
        "formula_bar": Region(0.34, 0.152, 0.55, 0.018, "formula bar"),
        "save_button": Region(0.045, 0.055, 0.018, 0.014, "save"),
        "sheet_tab": Region(0.22, 0.955, 0.10, 0.018, "sheet tab"),
    },
    AppKind.WORD_PROCESSOR: {
        "document": Region(0.50, 0.52, 0.56, 0.74, "document body"),
        "ribbon": Region(0.40, 0.075, 0.55, 0.05, "ribbon"),
        "save_button": Region(0.045, 0.055, 0.018, 0.014, "save"),
        "comment_anchor": Region(0.72, 0.44, 0.03, 0.02, "comment anchor"),
    },
    AppKind.PDF_READER: {
        "document": Region(0.50, 0.52, 0.52, 0.80, "pdf page"),
        "zoom_in": Region(0.075, 0.93, 0.02, 0.02, "zoom in"),
        "sidebar": Region(0.10, 0.50, 0.12, 0.60, "bookmarks"),
    },
    AppKind.EMAIL: {
        "compose_button": Region(0.075, 0.115, 0.055, 0.022, "compose"),
        "to_field": Region(0.55, 0.20, 0.48, 0.024, "To field"),
        "subject_field": Region(0.55, 0.255, 0.48, 0.024, "Subject field"),
        "body_field": Region(0.55, 0.50, 0.48, 0.30, "message body"),
        "send_button": Region(0.885, 0.935, 0.045, 0.028, "Send"),
        "message_list": Region(0.20, 0.48, 0.28, 0.55, "message list"),
        "reading_pane": Region(0.63, 0.48, 0.40, 0.55, "reading pane"),
    },
    AppKind.CHAT: {
        "channel_list": Region(0.10, 0.45, 0.16, 0.60, "channel list"),
        "composer": Region(0.60, 0.925, 0.52, 0.035, "message composer"),
        "send_button": Region(0.885, 0.925, 0.030, 0.028, "send"),
        "thread": Region(0.60, 0.55, 0.50, 0.55, "message thread"),
    },
    AppKind.TERMINAL: {
        "pane": Region(0.50, 0.55, 0.80, 0.78, "terminal pane"),
        "tab": Region(0.30, 0.06, 0.14, 0.02, "terminal tab"),
    },
    AppKind.FILE_MANAGER: {
        "content": Region(0.50, 0.55, 0.80, 0.72, "file list"),
        "address": Region(0.50, 0.075, 0.70, 0.02, "path bar"),
        "search": Region(0.80, 0.075, 0.18, 0.02, "search"),
    },
    AppKind.ERP: {
        "search": Region(0.45, 0.16, 0.34, 0.03, "ERP search"),
        "result_row": Region(0.45, 0.32, 0.60, 0.03, "result row"),
        "detail_panel": Region(0.72, 0.55, 0.34, 0.55, "detail panel"),
        "approve": Region(0.60, 0.86, 0.12, 0.03, "approve"),
    },
}


def act(kind: ActionKind, label: str = "", **params: object) -> ActionSpec:
    return ActionSpec(kind=kind, label=label, params=dict(params))


# --------------------------------------------------------------------------- #
# Workflow library
# --------------------------------------------------------------------------- #

def _node(
    node_id: str,
    label: str,
    actions: tuple[ActionSpec, ...],
    expected_seconds: float,
    app: AppKind | None,
    transitions: dict[str, float],
) -> TaskNode:
    return TaskNode(
        node_id=node_id,
        label=label,
        actions=actions,
        expected_seconds=expected_seconds,
        app=app,
        transitions=transitions,
    )


INVOICE_PROCESSING = WorkflowTemplate(
    template_id="invoice_processing",
    name="Process supplier invoice",
    entry_nodes=("open_pdf",),
    weight=1.0,
    roles=(Role.FINANCE, Role.LEGAL),
    nodes=(
        _node("open_pdf", "Open the invoice PDF",
              (act(ActionKind.LAUNCH_APP, "open invoice", app="pdf_reader", document="invoice"),
               act(ActionKind.READ, "scan header", tokens=180)),
              52, AppKind.PDF_READER, {"scan_lines": 1.0}),
        _node("scan_lines", "Read line items",
              (act(ActionKind.SCROLL, "scroll down", notches=-5),
               act(ActionKind.READ, "read line items", tokens=300)),
              64, AppKind.PDF_READER, {"open_erp": 0.88, "scan_lines": 0.12}),
        _node("open_erp", "Open the ERP portal",
              (act(ActionKind.LAUNCH_APP, "open ERP", app="browser", document="erp"),
               act(ActionKind.READ, "wait for portal", tokens=90)),
              41, AppKind.BROWSER, {"search_order": 1.0}),
        _node("search_order", "Look up the purchase order",
              (act(ActionKind.CLICK, "focus search", region="search_box"),
               act(ActionKind.TYPE_TEXT, "type PO number", text="{order_number}"),
               act(ActionKind.PRESS_KEY, "submit", key="enter"),
               act(ActionKind.READ, "read result", tokens=160)),
              58, AppKind.BROWSER, {"open_ledger": 1.0}),
        _node("open_ledger", "Open the ledger workbook",
              (act(ActionKind.LAUNCH_APP, "open Excel", app="spreadsheet", document="ledger"),
               act(ActionKind.READ, "orient in sheet", tokens=110)),
              38, AppKind.SPREADSHEET, {"enter_rows": 1.0}),
        _node("enter_rows", "Post the invoice to the ledger",
              (act(ActionKind.CLICK, "select first empty cell", region="first_cell"),
               act(ActionKind.TYPE_TEXT, "enter reference", text="{order_number}\t"),
               act(ActionKind.TYPE_TEXT, "enter amount", text="{amount}\t"),
               act(ActionKind.TYPE_TEXT, "enter vendor", text="{vendor}\t"),
               act(ActionKind.PRESS_KEY, "commit row", key="enter")),
              49, AppKind.SPREADSHEET, {"save_sheet": 1.0}),
        _node("save_sheet", "Save the workbook",
              (act(ActionKind.HOTKEY, "save", keys=["ctrl", "s"]),
               act(ActionKind.WAIT, "wait for save", seconds=1.4)),
              9, AppKind.SPREADSHEET, {"reply_email": 1.0}),
        _node("reply_email", "Send the confirmation",
              (act(ActionKind.LAUNCH_APP, "open Outlook", app="email", document="inbox"),
               act(ActionKind.CLICK, "compose", region="compose_button"),
               act(ActionKind.CLICK, "recipient field", region="to_field"),
               act(ActionKind.TYPE_TEXT, "recipient", text="{contact_email}"),
               act(ActionKind.PRESS_KEY, "confirm recipient", key="enter"),
               act(ActionKind.CLICK, "subject", region="subject_field"),
               act(ActionKind.TYPE_TEXT, "subject", text="Invoice {order_number} posted"),
               act(ActionKind.CLICK, "body", region="body_field"),
               act(ActionKind.TYPE_TEXT, "body", text="{email_body}"),
               act(ActionKind.CLICK, "send", region="send_button")),
              96, AppKind.EMAIL, {}),
    ),
)

TICKET_TRIAGE = WorkflowTemplate(
    template_id="ticket_triage",
    name="Triage the service desk queue",
    entry_nodes=("open_queue",),
    weight=1.15,
    roles=(Role.IT_OPERATIONS, Role.ENGINEERING),
    nodes=(
        _node("open_queue", "Open the ticket queue",
              (act(ActionKind.LAUNCH_APP, "open queue", app="browser", document="queue"),
               act(ActionKind.READ, "scan the queue", tokens=200)),
              46, AppKind.BROWSER, {"pick_ticket": 1.0}),
        _node("pick_ticket", "Open the oldest unassigned ticket",
              (act(ActionKind.CLICK, "open ticket", region="first_result"),
               act(ActionKind.READ, "read the report", tokens=300)),
              55, AppKind.BROWSER, {"reproduce": 0.55, "comment_only": 0.45}),
        _node("reproduce", "Reproduce in the shell",
              (act(ActionKind.FOCUS_WINDOW, "switch to terminal", app="terminal"),
               act(ActionKind.TYPE_TEXT, "run diagnostic",
                   text="Get-EventLog -LogName System -Newest 15 | Format-Table -AutoSize\n"),
               act(ActionKind.READ, "read output", tokens=240),
               act(ActionKind.TYPE_TEXT, "check service",
                   text="Get-Service Spooler | Select-Object Status,StartType\n"),
               act(ActionKind.READ, "confirm service state", tokens=80)),
              88, AppKind.TERMINAL, {"write_comment": 1.0}),
        _node("comment_only", "Note the ticket for the next shift",
              (act(ActionKind.CLICK, "focus comment", region="search_box"),
               act(ActionKind.TYPE_TEXT, "comment", text="{ticket_comment}")),
              34, AppKind.BROWSER, {"write_comment": 1.0}),
        _node("write_comment", "Update the ticket",
              (act(ActionKind.CLICK, "comment box", region="primary_button"),
               act(ActionKind.TYPE_TEXT, "resolution note", text="{ticket_note}"),
               act(ActionKind.CLICK, "submit", region="primary_button")),
              62, AppKind.BROWSER, {"close_tab": 1.0}),
        _node("close_tab", "Close the tab",
              (act(ActionKind.HOTKEY, "close tab", keys=["ctrl", "w"]),),
              3, AppKind.BROWSER, {}),
    ),
)

REPORT_PREP = WorkflowTemplate(
    template_id="report_prep",
    name="Prepare the monthly report",
    entry_nodes=("open_workbook",),
    weight=0.95,
    roles=(Role.FINANCE, Role.SALES, Role.EXECUTIVE),
    nodes=(
        _node("open_workbook", "Open the reporting workbook",
              (act(ActionKind.LAUNCH_APP, "open workbook", app="spreadsheet", document="report"),
               act(ActionKind.READ, "check tabs", tokens=120)),
              44, AppKind.SPREADSHEET, {"update_cells": 1.0}),
        _node("update_cells", "Update the figures",
              (act(ActionKind.CLICK, "select range", region="cell_grid"),
               act(ActionKind.TYPE_TEXT, "enter actuals", text="{report_row}"),
               act(ActionKind.PRESS_KEY, "next cell", key="tab"),
               act(ActionKind.HOTKEY, "recalculate", keys=["ctrl", "alt", "F9"]),
               act(ActionKind.READ, "review variance", tokens=180)),
              112, AppKind.SPREADSHEET, {"annotate": 0.7, "save_report": 0.3}),
        _node("annotate", "Write the commentary",
              (act(ActionKind.LAUNCH_APP, "open Word", app="word_processor", document="commentary"),
               act(ActionKind.TYPE_TEXT, "summary", text="{report_commentary}"),
               act(ActionKind.HOTKEY, "save", keys=["ctrl", "s"])),
              134, AppKind.WORD_PROCESSOR, {"save_report": 1.0}),
        _node("save_report", "Save and close",
              (act(ActionKind.HOTKEY, "save", keys=["ctrl", "s"]),
               act(ActionKind.WAIT, "wait", seconds=1.1)),
              8, AppKind.SPREADSHEET, {}),
    ),
)

EMAIL_TRIAGE = WorkflowTemplate(
    template_id="email_triage",
    name="Work the inbox",
    entry_nodes=("open_inbox",),
    weight=1.6,
    roles=(),
    nodes=(
        _node("open_inbox", "Open the inbox",
              (act(ActionKind.LAUNCH_APP, "open Outlook", app="email", document="inbox"),
               act(ActionKind.READ, "scan subjects", tokens=150)),
              28, AppKind.EMAIL, {"read_message": 0.85, "wrap_up": 0.15}),
        _node("read_message", "Read a message",
              (act(ActionKind.CLICK, "open message", region="message_list"),
               act(ActionKind.READ, "read body", tokens=220)),
              41, AppKind.EMAIL, {"reply": 0.52, "archive": 0.33, "open_inbox": 0.15}),
        _node("reply", "Reply briefly",
              (act(ActionKind.CLICK, "reply", region="send_button"),
               act(ActionKind.TYPE_TEXT, "reply body", text="{email_reply}"),
               act(ActionKind.HOTKEY, "send", keys=["ctrl", "enter"])),
              57, AppKind.EMAIL, {"open_inbox": 0.85, "read_message": 0.15}),
        _node("archive", "Archive the thread",
              (act(ActionKind.PRESS_KEY, "archive", key="backspace"),),
              4, AppKind.EMAIL, {"open_inbox": 0.9, "wrap_up": 0.1}),
        _node("wrap_up", "Close the mail client",
              (act(ActionKind.HOTKEY, "minimise mail", keys=["alt", "F4"]),),
              3, AppKind.EMAIL, {}),
    ),
)

CODE_REVIEW = WorkflowTemplate(
    template_id="code_review",
    name="Review a pull request",
    entry_nodes=("open_pr",),
    weight=1.2,
    roles=(Role.ENGINEERING,),
    nodes=(
        _node("open_pr", "Open the pull request",
              (act(ActionKind.LAUNCH_APP, "open browser", app="browser", document="pull_request"),
               act(ActionKind.READ, "read description", tokens=260)),
              47, AppKind.BROWSER, {"scan_diff": 1.0}),
        _node("scan_diff", "Scan the diff",
              (act(ActionKind.SCROLL, "scroll diff", notches=-7),
               act(ActionKind.READ, "read hunk", tokens=300),
               act(ActionKind.SCROLL, "scroll further", notches=-4)),
              93, AppKind.BROWSER, {"run_tests": 0.6, "leave_comment": 0.4}),
        _node("run_tests", "Run the test suite",
              (act(ActionKind.FOCUS_WINDOW, "switch to terminal", app="terminal"),
               act(ActionKind.TYPE_TEXT, "run tests", text="pytest -q tests/ 2>&1 | tail -n 20\n"),
               act(ActionKind.READ, "read results", tokens=220)),
              76, AppKind.TERMINAL, {"leave_comment": 1.0}),
        _node("leave_comment", "Leave the review",
              (act(ActionKind.FOCUS_WINDOW, "back to browser", app="browser"),
               act(ActionKind.CLICK, "comment box", region="primary_button"),
               act(ActionKind.TYPE_TEXT, "review note", text="{code_comment}"),
               act(ActionKind.CLICK, "approve", region="primary_button")),
              81, AppKind.BROWSER, {}),
    ),
)

CHAT_SYNC = WorkflowTemplate(
    template_id="chat_sync",
    name="Catch up on chat",
    entry_nodes=("open_chat",),
    weight=2.0,
    roles=(),
    nodes=(
        _node("open_chat", "Open the chat client",
              (act(ActionKind.LAUNCH_APP, "open Teams", app="chat", document="teams"),
               act(ActionKind.READ, "read channels", tokens=120)),
              19, AppKind.CHAT, {"read_thread": 0.72, "reply_thread": 0.18, "close_chat": 0.10}),
        _node("read_thread", "Read the active thread",
              (act(ActionKind.CLICK, "open thread", region="thread"),
               act(ActionKind.SCROLL, "scroll thread", notches=-3),
               act(ActionKind.READ, "read messages", tokens=180)),
              33, AppKind.CHAT, {"reply_thread": 0.65, "open_chat": 0.28, "close_chat": 0.07}),
        _node("reply_thread", "Send a short reply",
              (act(ActionKind.CLICK, "composer", region="composer"),
               act(ActionKind.TYPE_TEXT, "reply", text="{chat_reply}"),
               act(ActionKind.PRESS_KEY, "send", key="enter")),
              27, AppKind.CHAT, {"open_chat": 0.66, "read_thread": 0.26, "close_chat": 0.08}),
        _node("close_chat", "Dismiss the chat window",
              (act(ActionKind.HOTKEY, "minimise chat", keys=["alt", "F4"]),),
              2, AppKind.CHAT, {}),
    ),
)

CONTRACT_REVIEW = WorkflowTemplate(
    template_id="contract_review",
    name="Review a supplier contract",
    entry_nodes=("open_contract",),
    weight=0.8,
    roles=(Role.LEGAL, Role.FINANCE),
    nodes=(
        _node("open_contract", "Open the contract",
              (act(ActionKind.LAUNCH_APP, "open Word", app="word_processor", document="contract"),
               act(ActionKind.READ, "read the recitals", tokens=380)),
              78, AppKind.WORD_PROCESSOR, {"scroll_clause": 1.0}),
        _node("scroll_clause", "Check the liability clause",
              (act(ActionKind.SCROLL, "scroll", notches=-6),
               act(ActionKind.READ, "read clause", tokens=220)),
              66, AppKind.WORD_PROCESSOR, {"leave_note": 0.7, "open_contract": 0.3}),
        _node("leave_note", "Add a comment for legal counsel",
              (act(ActionKind.CLICK, "anchor", region="comment_anchor"),
               act(ActionKind.TYPE_TEXT, "comment", text="{legal_note}"),
               act(ActionKind.HOTKEY, "save", keys=["ctrl", "s"])),
              58, AppKind.WORD_PROCESSOR, {}),
    ),
)

RECRUITER_SCREEN = WorkflowTemplate(
    template_id="recruiter_screen",
    name="Screen a candidate",
    entry_nodes=("open_ats",),
    weight=0.7,
    roles=(Role.HR,),
    nodes=(
        _node("open_ats", "Open the applicant tracker",
              (act(ActionKind.LAUNCH_APP, "open ATS", app="browser", document="ats"),
               act(ActionKind.READ, "scan pipeline", tokens=220)),
              39, AppKind.BROWSER, {"open_profile": 1.0}),
        _node("open_profile", "Read the candidate profile",
              (act(ActionKind.CLICK, "open candidate", region="first_result"),
               act(ActionKind.READ, "read CV", tokens=380),
               act(ActionKind.SCROLL, "scroll", notches=-4)),
              88, AppKind.BROWSER, {"schedule": 0.6, "open_ats": 0.4}),
        _node("schedule", "Send the scheduling note",
              (act(ActionKind.FOCUS_WINDOW, "switch to mail", app="email"),
               act(ActionKind.CLICK, "compose", region="compose_button"),
               act(ActionKind.CLICK, "to", region="to_field"),
               act(ActionKind.TYPE_TEXT, "candidate", text="{contact_email}"),
               act(ActionKind.PRESS_KEY, "confirm", key="enter"),
               act(ActionKind.CLICK, "body", region="body_field"),
               act(ActionKind.TYPE_TEXT, "note", text="{scheduling_note}"),
               act(ActionKind.CLICK, "send", region="send_button")),
              74, AppKind.EMAIL, {}),
    ),
)

NEWS_DISTRACTION = WorkflowTemplate(
    template_id="news_distraction",
    name="Quick news check",
    entry_nodes=("open_news",),
    weight=1.0,
    roles=(),
    nodes=(
        _node("open_news", "Glance at the news",
              (act(ActionKind.FOCUS_WINDOW, "switch to browser", app="browser"),
               act(ActionKind.HOTKEY, "new tab", keys=["ctrl", "t"]),
               act(ActionKind.TYPE_TEXT, "news site", text="news.example.com\n"),
               act(ActionKind.READ, "headlines", tokens=200),
               act(ActionKind.SCROLL, "scroll headlines", notches=-4),
               act(ActionKind.READ, "more headlines", tokens=150)),
              36, AppKind.BROWSER, {}),
    ),
)

WORKFLOWS: dict[str, WorkflowTemplate] = {
    t.template_id: t
    for t in (
        INVOICE_PROCESSING,
        TICKET_TRIAGE,
        REPORT_PREP,
        EMAIL_TRIAGE,
        CODE_REVIEW,
        CHAT_SYNC,
        CONTRACT_REVIEW,
        RECRUITER_SCREEN,
        NEWS_DISTRACTION,
    )
}


def templates_for_role(role: Role) -> list[WorkflowTemplate]:
    """Templates a persona may pick, role-filtered (empty ``roles`` = any)."""
    return [
        t for t in WORKFLOWS.values()
        if t.template_id != "news_distraction" and (not t.roles or role in t.roles)
    ]
