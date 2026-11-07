# Workflow authoring

A workflow is a directed acyclic task graph. Nodes bundle the actions a person
performs and the expected duration; weighted transitions make the same template
produce different sessions.

## 1. Shape of a template

```python
from mimichost.models import ActionKind, AppKind, Role, WorkflowTemplate
from mimichost.planner.catalog import act, _node

EXAMPLE = WorkflowTemplate(
    template_id="example",
    name="Do the example task",
    entry_nodes=("open_app",),
    weight=1.0,                 # prior for the softmax policy
    roles=(Role.FINANCE,),      # empty tuple = any role
    nodes=(
        _node(
            "open_app",
            "Open the tool",
            (
                act(ActionKind.LAUNCH_APP, "open tool", app="browser", document="erp"),
                act(ActionKind.READ, "orient", tokens=120),
            ),
            expected_seconds=30,
            app=AppKind.BROWSER,
            transitions={"do_work": 1.0},
        ),
        _node(
            "do_work",
            "Perform the task",
            (
                act(ActionKind.CLICK, "focus field", region="search_box"),
                act(ActionKind.TYPE_TEXT, "enter value", text="{order_number}"),
                act(ActionKind.PRESS_KEY, "submit", key="enter"),
            ),
            expected_seconds=45,
            app=AppKind.BROWSER,
            transitions={},          # terminal node
        ),
    ),
)
```

Then register it:

```python
WORKFLOWS = {t.template_id: t for t in (..., EXAMPLE)}
```

## 2. Invariants checked by tests

`tests/test_planner.py` enforces:

1. Every transition target exists in the same template.
2. Every entry node exists.
3. Every template has at least one terminal node (empty `transitions`).
4. Every `AppKind` has a `UI_MAP` entry.
5. Every UI region lies strictly inside the desktop (`0 < cx, cy < 1`).

Add a test if your workflow has a domain-specific invariant (for example, “a
refund workflow must always include an approval step”).

## 3. Action kinds

| Kind | Parameters | Effect |
| --- | --- | --- |
| `LAUNCH_APP` | `app`, `document` | Emits an `app_launch` input and a timeline event. |
| `FOCUS_WINDOW` | `app` | Emits `app_switch`. |
| `MOVE_POINTER` | `region` | Generates a pointer trajectory to the region. |
| `CLICK` / `DOUBLE_CLICK` | `region` | Move, then button down/up. |
| `SCROLL` | `notches` | Wheel bursts. |
| `TYPE_TEXT` | `text` | Generates keystrokes, typos and repairs. |
| `PRESS_KEY` | `key` | Single key down/up. |
| `HOTKEY` | `keys` | Chord (e.g. `["ctrl", "s"]`). |
| `READ` | `tokens` | Dwell proportional to reading time at the persona's speed. |
| `WAIT` | `seconds` | Idle pause. |

`text` values may contain placeholders from `planner/content.py`:
`{order_number}`, `{amount}`, `{vendor}`, `{contact_email}`, `{email_body}`,
`{email_reply}`, `{ticket_comment}`, `{ticket_note}`, `{report_row}`,
`{report_commentary}`, `{code_comment}`, `{chat_reply}`, `{legal_note}`,
`{scheduling_note}`. The `ContentProvider` fills them deterministically per
persona and day.

## 4. Regions

`UI_MAP` maps an `AppKind` to named `Region(cx, cy, w, h, label)` rectangles in
normalised desktop coordinates. The pointer model samples a point inside the
region with a small Gaussian bias, so repeated clicks on the same button are not
pixel-identical.

When adding a new application class:

1. Add the enum member to `models.AppKind`.
2. Add at least one region to `UI_MAP`.
3. Reference those region names from your actions.
4. Run `pytest tests/test_planner.py`.

## 5. Duration semantics

`expected_seconds` is a planning prior used by the policy and the telemetry
projection. The *actual* duration of a node is the wall time consumed by its
generated pointer and keyboard events. Do not try to make the two agree by
tuning `expected_seconds`; tune the action content (text length, number of
clicks, reading tokens) and let the motor models produce the duration.

## 6. Interruptions

Distraction workflows are separate templates (`news_distraction`, and
`chat_sync` can serve either role). The policy may pre-empt the current
workflow when the attention timer fires. Distraction templates are excluded from
the role-filtered normal task list by `templates_for_role`.

## 7. Current library

| Template | Entry | Terminal(s) | Typical role |
| --- | --- | --- | --- |
| `invoice_processing` | `open_pdf` | `reply_email` | Finance, Legal |
| `ticket_triage` | `open_queue` | `close_tab` | IT Operations, Engineering |
| `report_prep` | `open_workbook` | `save_report` | Finance, Sales, Executive |
| `email_triage` | `open_inbox` | `wrap_up` | any |
| `code_review` | `open_pr` | `leave_comment` | Engineering |
| `chat_sync` | `open_chat` | `close_chat` | any |
| `contract_review` | `open_contract` | `leave_note` | Legal, Finance |
| `recruiter_screen` | `open_ats` | `schedule` | HR |
| `news_distraction` | `open_news` | `open_news` | any (distraction) |

## 8. Safety

Do not add actions that launch shells with destructive commands, touch security
products, read credential stores, or contact external hosts. Workflows are
supposed to look like office work, not like an intrusion. If a workflow needs a
new primitive, add it to `ActionKind`, implement it in the runner and in every
backend, and document the safety implication in
[RESPONSIBLE_USE.md](RESPONSIBLE_USE.md).
