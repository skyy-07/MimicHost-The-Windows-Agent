"""Tests for the validation-gated self-learning workflow loop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mimichost.cli import app
from mimichost.learning import (
    LearningConfig,
    SelfLearningLoop,
    evaluate_bundle,
    load_learning_state,
)
from mimichost.mining import (
    ApprovalRecord,
    ApprovalRequiredError,
    ArtifactValidationError,
    MiningConfig,
    SessionTrace,
    SessionTraceEvent,
    TraceEventKind,
    load_approved_templates,
    load_mined_bundle,
    load_session_trace,
    mine_session,
    save_mined_artifacts,
    save_session_trace,
    update_artifact_approval,
)

FIXTURE = Path(__file__).parent / "fixtures" / "invoice_session.json"


def _fixture_copies(count: int) -> list[SessionTrace]:
    base = load_session_trace(FIXTURE)
    return [
        base.model_copy(update={"session_id": f"learn-session-{idx:03d}"}) for idx in range(count)
    ]


def _fast_config(**overrides: object) -> LearningConfig:
    defaults: dict[str, object] = {
        "idle_gap_ms_grid": (30_000.0,),
        "cluster_similarity_grid": (0.5,),
        "split_on_app_grid": (False,),
        "min_workflow_support_grid": (2,),
        "max_candidates": 4,
    }
    defaults.update(overrides)
    return LearningConfig(**defaults)  # type: ignore[arg-type]


class TestSelfLearningLoop:
    def test_first_cycle_promotes_draft_and_redacts_trace_library(self, tmp_path: Path) -> None:
        workspace = tmp_path / "learning"
        loop = SelfLearningLoop(workspace, config=_fast_config())
        record = loop.run_cycle(_fixture_copies(4))

        assert record.outcome == "promoted"
        assert record.approval_required is True
        assert record.total_traces == 4
        assert record.new_trace_ids
        assert record.train_sessions and record.validation_sessions
        assert record.candidate_evaluation is not None
        assert record.candidate_evaluation.score >= 0.35
        assert record.candidate_path is not None
        assert record.current_path == "current"

        current = workspace / "current"
        bundle = load_mined_bundle(current)
        assert bundle.approval.status == "draft"
        assert bundle.ui_map.approval.status == "draft"
        assert all(wf.approval.status == "draft" for wf in bundle.workflows)
        with pytest.raises(ApprovalRequiredError):
            load_approved_templates(current)

        # Stored learning traces redact literal typed content and character keys.
        stored_text = "\n".join(
            path.read_text(encoding="utf-8")
            for path in sorted((workspace / "traces").glob("*.json"))
        )
        assert "PO-2026-1041" not in stored_text
        assert "{input_text}" in stored_text
        stored_traces = [
            load_session_trace(path) for path in sorted((workspace / "traces").glob("*.json"))
        ]
        assert all(trace.authorised for trace in stored_traces)

        state = load_learning_state(workspace)
        assert state.cycle == 1
        assert len(state.history) == 1
        assert state.current_digest == record.candidate_digest
        assert (workspace / "history" / "cycle-0001.json").is_file()

    def test_repeated_cycle_keeps_champion_without_new_data(self, tmp_path: Path) -> None:
        workspace = tmp_path / "learning"
        traces = _fixture_copies(4)
        loop = SelfLearningLoop(workspace, config=_fast_config())
        first = loop.run_cycle(traces)
        assert first.outcome == "promoted"

        second = loop.run_cycle(traces)
        assert second.outcome == "kept_champion"
        assert second.new_trace_ids == ()
        assert second.total_traces == 4
        assert second.approval_required is False
        assert second.candidate_digest == first.candidate_digest
        assert second.champion_evaluation is not None
        assert second.candidate_evaluation is not None
        assert second.candidate_evaluation.score == second.champion_evaluation.score

        state = load_learning_state(workspace)
        assert state.cycle == 2
        assert state.current_digest == first.candidate_digest
        assert [item.cycle for item in state.history] == [1, 2]
        assert (workspace / "candidates" / "cycle-0002" / "manifest.json").is_file()

    def test_bootstraps_over_cycles_until_validation_split_exists(self, tmp_path: Path) -> None:
        workspace = tmp_path / "learning"
        loop = SelfLearningLoop(workspace, config=_fast_config(min_sessions=2))
        traces = _fixture_copies(2)

        first = loop.run_cycle([traces[0]])
        assert first.outcome == "insufficient_data"
        assert first.total_traces == 1
        assert first.approval_required is False
        assert not (workspace / "current" / "manifest.json").exists()
        assert "need at least 2" in first.notes

        second = loop.run_cycle([traces[1]])
        assert second.outcome == "promoted"
        assert second.total_traces == 2
        assert second.new_trace_ids == ("learn-session-001",)
        assert (workspace / "current" / "manifest.json").is_file()

    def test_unauthorised_trace_refused_without_partial_ingest(self, tmp_path: Path) -> None:
        workspace = tmp_path / "learning"
        loop = SelfLearningLoop(workspace, config=_fast_config())
        traces = _fixture_copies(2)
        bad = traces[1].model_copy(update={"authorised": False})

        with pytest.raises(PermissionError, match="unauthorised"):
            loop.run_cycle([traces[0], bad])

        assert not (workspace / "traces").exists()
        assert not (workspace / "state.json").exists()

    def test_improved_candidate_resets_approval_and_archives_previous(self, tmp_path: Path) -> None:
        base_trace = load_session_trace(FIXTURE)
        full_bundle = mine_session(base_trace)
        original_wf = full_bundle.workflows[0]
        entry_id = original_wf.template.entry_nodes[0]
        entry_node = next(node for node in original_wf.template.nodes if node.node_id == entry_id)
        weak_template = original_wf.template.model_copy(
            update={
                "name": "Weak seeded workflow",
                "nodes": (entry_node.model_copy(update={"transitions": {}}),),
            }
        )
        weak_wf = original_wf.model_copy(update={"template": weak_template, "confidence": 0.05})
        weak_bundle = full_bundle.model_copy(
            update={
                "workflows": (weak_wf,),
                "approval": ApprovalRecord(status="approved", reviewer="alice"),
                "ui_map": full_bundle.ui_map.model_copy(
                    update={"approval": ApprovalRecord(status="approved", reviewer="alice")}
                ),
            }
        )
        baseline_dir = tmp_path / "baseline"
        save_mined_artifacts(weak_bundle, baseline_dir)
        update_artifact_approval(baseline_dir, status="approved", reviewer="alice")

        workspace = tmp_path / "learning"
        loop = SelfLearningLoop(
            workspace,
            config=_fast_config(),
            baseline_bundle=baseline_dir,
        )
        assert load_mined_bundle(workspace / "current").approval.is_approved

        record = loop.run_cycle(_fixture_copies(4))
        assert record.outcome == "promoted"
        assert record.approval_required is True
        assert record.champion_evaluation is not None
        assert record.candidate_evaluation is not None
        assert record.candidate_evaluation.score > record.champion_evaluation.score
        assert "not inherited" in record.notes
        assert record.archived_previous is not None

        current = load_mined_bundle(workspace / "current")
        assert current.approval.status == "draft"
        assert all(not wf.approval.is_approved for wf in current.workflows)
        assert not current.ui_map.approval.is_approved
        with pytest.raises(ApprovalRequiredError):
            load_approved_templates(workspace / "current")

        # The previous approved bundle is preserved intact in the archive.
        archived = workspace / record.archived_previous
        assert load_mined_bundle(archived).approval.is_approved
        assert load_approved_templates(archived).templates


class TestLearningHelpers:
    def test_redact_session_trace_coalesces_character_keystrokes(self) -> None:
        events = (
            SessionTraceEvent(
                t_ms=0.0,
                kind=TraceEventKind.PRESS_KEY,
                app=None,
                key="P",
                duration_ms=50.0,
            ),
            SessionTraceEvent(
                t_ms=100.0,
                kind=TraceEventKind.PRESS_KEY,
                app=None,
                key="O",
                duration_ms=50.0,
            ),
            SessionTraceEvent(
                t_ms=200.0,
                kind=TraceEventKind.PRESS_KEY,
                app=None,
                key="enter",
                duration_ms=50.0,
            ),
            SessionTraceEvent(
                t_ms=300.0,
                kind=TraceEventKind.TYPE_TEXT,
                app=None,
                text="secret-value",
                duration_ms=100.0,
            ),
        )
        from mimichost.mining import redact_session_trace

        trace = SessionTrace(session_id="redact-1", authorised=True, events=events)
        redacted = redact_session_trace(trace)
        assert redacted is not trace
        assert redacted.events[0].kind is TraceEventKind.TYPE_TEXT
        assert redacted.events[0].text == "{input_text}"
        assert redacted.events[0].duration_ms == pytest.approx(150.0)
        assert redacted.events[1].kind is TraceEventKind.PRESS_KEY
        assert redacted.events[1].key == "enter"
        assert redacted.events[2].kind is TraceEventKind.TYPE_TEXT
        assert redacted.events[2].text == "{input_text}"
        assert all("secret-value" not in event.model_dump_json() for event in redacted.events)

    def test_validate_bundle_metric_penalises_empty_or_unmatched_models(self) -> None:
        trace = load_session_trace(FIXTURE)
        bundle = mine_session(trace)
        empty_bundle = bundle.model_copy(update={"workflows": ()})
        metrics = evaluate_bundle(empty_bundle, [])
        assert metrics.validation_instances == 0
        assert metrics.score == 0.0

        from mimichost.mining import extract_task_sequences

        sequences = extract_task_sequences([trace], MiningConfig())
        assert sequences
        full = evaluate_bundle(bundle, sequences)
        assert full.validation_instances == len(sequences)
        assert full.score > 0.0
        assert full.sequence_coverage > 0.0

    def test_invalid_baseline_bundle_is_rejected(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad"
        bad.mkdir()
        (bad / "manifest.json").write_text("{not json", encoding="utf-8")
        with pytest.raises(ArtifactValidationError):
            SelfLearningLoop(tmp_path / "learning", baseline_bundle=bad)

    def test_install_bundle_is_atomic_on_write_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import mimichost.learning.loop as loop_mod

        base_trace = load_session_trace(FIXTURE)
        original = mine_session(base_trace)
        dest = tmp_path / "current"
        loop_mod._install_bundle(original, dest)
        original_manifest = (dest / "manifest.json").read_text(encoding="utf-8")

        def _fail_save(_bundle: object, staging: Path) -> Path:
            (staging / "partial.tmp").write_text("partial", encoding="utf-8")
            raise OSError("disk full")

        monkeypatch.setattr(loop_mod, "save_mined_artifacts", _fail_save)
        with pytest.raises(OSError, match="disk full"):
            loop_mod._install_bundle(original, dest)

        assert (dest / "manifest.json").read_text(encoding="utf-8") == original_manifest
        assert not (dest / "partial.tmp").exists()
        assert not list(tmp_path.glob(".current.tmp-*"))

    def test_store_and_split_group_by_session_id(self, tmp_path: Path) -> None:
        from mimichost.learning.loop import _split_traces, _store_new_traces

        base = load_session_trace(FIXTURE)
        copy_a = base.model_copy(update={"session_id": "dup-session", "source": "export-1"})
        copy_b = base.model_copy(update={"session_id": "dup-session", "source": "export-2"})
        other = base.model_copy(update={"session_id": "other-session"})
        cfg = _fast_config(min_sessions=2)

        workspace = tmp_path / "ws"
        added = _store_new_traces(workspace, [copy_a, copy_b], cfg)
        assert added == ("dup-session",)
        assert len(list((workspace / "traces").glob("*.json"))) == 1

        # Two re-exported copies of the same session do not meet min_sessions=2.
        assert _split_traces([copy_a, copy_b], cfg) is None

        split = _split_traces([copy_a, copy_b, other], cfg)
        assert split is not None
        train, val = split
        train_sids = {t.session_id for t in train}
        val_sids = {t.session_id for t in val}
        assert train_sids.isdisjoint(val_sids)


class TestLearningCli:
    def test_cli_learn_then_review_and_run(self, tmp_path: Path) -> None:
        runner = CliRunner()
        workspace = tmp_path / "learning"
        trace_paths = []
        for trace in _fixture_copies(4):
            path = tmp_path / f"{trace.session_id}.json"
            save_session_trace(trace, path)
            trace_paths.append(path)

        args = ["learn", "--workspace", str(workspace), "--min-validation-score", "0.1"]
        for path in trace_paths:
            args.extend(["--trace", str(path)])
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        assert "Self-learning cycle 1" in result.output
        assert "promoted" in result.output
        assert "review-mined" in result.output

        current = workspace / "current"
        assert load_mined_bundle(current).approval.status == "draft"
        state = json.loads((workspace / "state.json").read_text(encoding="utf-8"))
        assert state["cycle"] == 1
        assert state["current_digest"]

        plan_path = tmp_path / "mined_plan.json"
        refused = runner.invoke(
            app,
            ["run-mined", "--artifacts", str(current), "--out", str(plan_path)],
        )
        assert refused.exit_code == 2
        assert not plan_path.exists()

        approved = runner.invoke(
            app,
            [
                "review-mined",
                "--path",
                str(current),
                "--approve",
                "--reviewer",
                "qa",
            ],
        )
        assert approved.exit_code == 0, approved.output
        ran = runner.invoke(
            app,
            [
                "run-mined",
                "--artifacts",
                str(current),
                "--hours",
                "0.05",
                "--out",
                str(plan_path),
            ],
        )
        assert ran.exit_code == 0, ran.output
        assert plan_path.exists()

    def test_cli_learn_rejects_unauthorised_trace(self, tmp_path: Path) -> None:
        runner = CliRunner()
        bad = _fixture_copies(1)[0].model_copy(update={"authorised": False})
        bad_path = tmp_path / "bad.json"
        save_session_trace(bad, bad_path)
        result = runner.invoke(
            app,
            [
                "learn",
                "--workspace",
                str(tmp_path / "learning"),
                "--trace",
                str(bad_path),
            ],
        )
        assert result.exit_code == 2
        assert "unauthorised" in result.output
