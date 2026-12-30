"""CLI validation and learning-loop tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from mimichost.cli import _load_persona, app
from mimichost.learning import load_learning_state
from mimichost.mining import TraceEventKind, load_session_trace, save_session_trace

FIXTURE = Path(__file__).parent / "fixtures" / "invoice_session.json"
EXAMPLE_WORKFLOW = Path(__file__).parent.parent / "examples" / "office" / "invoice_workflow.json"
EXAMPLE_CSV = Path(__file__).parent.parent / "examples" / "office" / "invoices.csv"


def test_load_persona_rejects_unknown_id() -> None:
    with pytest.raises(typer.BadParameter, match="unknown persona"):
        _load_persona("DOES-NOT-EXIST", 20260101)


def test_simulate_emits_authorised_trace_with_moves_and_targets_and_auto_ingests(
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    plan_path = tmp_path / "plan.json"
    session_path = tmp_path / "sim.session.json"
    workspace = tmp_path / "learning"

    result = runner.invoke(
        app,
        [
            "simulate",
            "--hours",
            "0.25",
            "--out",
            str(plan_path),
            "--session-trace",
            str(session_path),
            "--learning-workspace",
            str(workspace),
        ],
    )
    assert result.exit_code == 0, result.output
    assert session_path.is_file()

    trace = load_session_trace(session_path)
    assert trace.authorised is True
    assert any(ev.kind is TraceEventKind.MOUSE_MOVE for ev in trace.events)
    assert any(
        ev.kind is TraceEventKind.TARGET_OBSERVED and ev.target is not None
        for ev in trace.events
    )
    assert trace.events[-1].t_ms > 0.0

    state = load_learning_state(workspace)
    assert state.cycle == 1
    assert state.history[0].total_traces == 1


def test_run_job_emits_grounded_trace_and_auto_ingests(tmp_path: Path) -> None:
    runner = CliRunner()
    report_path = tmp_path / "report.json"
    session_path = tmp_path / "office.session.json"
    workspace = tmp_path / "learning"

    result = runner.invoke(
        app,
        [
            "run-job",
            "--workflow",
            str(EXAMPLE_WORKFLOW),
            "--jobs",
            str(EXAMPLE_CSV),
            "--speed",
            "0",
            "--out",
            str(report_path),
            "--session-trace",
            str(session_path),
            "--learning-workspace",
            str(workspace),
        ],
    )
    assert result.exit_code == 0, result.output
    assert session_path.is_file()

    trace = load_session_trace(session_path)
    assert trace.authorised is True
    assert any(ev.kind is TraceEventKind.TASK_BOUNDARY for ev in trace.events)
    assert any(
        ev.kind is TraceEventKind.TARGET_OBSERVED
        and ev.target is not None
        and ev.target.source == "uia"
        for ev in trace.events
    )

    state = load_learning_state(workspace)
    assert state.cycle == 1
    assert state.history[0].total_traces == 1


def test_learn_watch_mode_ingests_new_traces_and_ignores_legacy_jsonl(
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    workspace = tmp_path / "learning"

    base = load_session_trace(FIXTURE)
    for idx in range(2):
        save_session_trace(
            base.model_copy(update={"session_id": f"watch-{idx}"}),
            inbox / f"watch-{idx}.session.json",
        )
    # Legacy actuation op log must be ignored by watch mode.
    (inbox / "replay.trace.jsonl").write_text(
        json.dumps({"op": "move", "x": 0.5, "y": 0.5}) + "\n",
        encoding="utf-8",
    )

    result = runner.invoke(
        app,
        [
            "learn",
            "--watch",
            str(inbox),
            "--poll-seconds",
            "0",
            "--max-cycles",
            "1",
            "--workspace",
            str(workspace),
            "--min-validation-score",
            "0.1",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Self-learning cycle 1" in result.output

    state = load_learning_state(workspace)
    assert state.cycle == 1
    assert state.history[0].total_traces == 2


def test_learn_requires_trace_or_watch() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["learn"])
    assert result.exit_code != 0
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "specify at least one --trace or a --watch directory" in plain
