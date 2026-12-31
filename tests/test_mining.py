"""Tests for session trace capture, deterministic workflow mining, approval gates, and replay."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from mimichost.actuation import DryRunBackend, RecordingBackend, SafetyPolicy, replay_plan
from mimichost.cli import app
from mimichost.mining import (
    ApprovalRequiredError,
    ArtifactValidationError,
    MiningConfig,
    SessionTrace,
    SessionTraceEvent,
    TargetIdentity,
    TraceEventKind,
    load_approved_templates,
    load_mined_bundle,
    load_session_trace,
    mine_session,
    save_mined_artifacts,
    save_session_trace,
    update_artifact_approval,
)
from mimichost.models import AppKind, InputKind
from mimichost.perception import GroundingResolver, TargetSpec
from mimichost.persona.generator import PersonaFactory
from mimichost.planner.loader import load_mined_catalog
from mimichost.runner import SimulationConfig, SimulationRunner

FIXTURE = Path(__file__).parent / "fixtures" / "invoice_session.json"
WEDNESDAY = date(2026, 3, 4)


class _MockUiaBackend(DryRunBackend):
    def execute(self, op: str, **args: Any) -> dict[str, Any]:
        if op == "active_window":
            return {"window": {"process": "chrome.exe", "title": "ERP Portal", "focused": True}}
        if op == "ui_find":
            return {
                "elements": [
                    {
                        "name": "Order Search",
                        "automationId": "search_box",
                        "controlType": "Edit",
                        "left": 700,
                        "top": 180,
                        "width": 320,
                        "height": 36,
                        "center_x": 860,
                        "center_y": 198,
                        "enabled": True,
                        "offscreen": False,
                    }
                ]
            }
        return super().execute(op, **args)


class TestSessionTraceCapture:
    def test_trace_json_and_jsonl_roundtrip(self, tmp_path: Path) -> None:
        trace = load_session_trace(FIXTURE)
        assert trace.authorised is True
        assert trace.session_id == "sess-invoice-001"
        assert len(trace.events) > 20

        jsonl_path = tmp_path / "trace.jsonl"
        save_session_trace(trace, jsonl_path)
        reloaded = load_session_trace(jsonl_path)
        assert reloaded == trace

    def test_recording_backend_emits_session_trace_and_keeps_legacy_log(
        self, tmp_path: Path
    ) -> None:
        legacy_log = tmp_path / "legacy.jsonl"
        session_log = tmp_path / "session.jsonl"
        clock = {"ms": 0.0}

        def advance(ms: float) -> None:
            clock["ms"] += ms

        with RecordingBackend(
            _MockUiaBackend(),
            legacy_log,
            session_trace=session_log,
            session_id="rec-001",
            authorised=True,
            persona_id="P-TEST",
            clock_fn=lambda: clock["ms"],
        ) as recording:
            recording.launch(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
            advance(400.0)
            recording.active_window()
            advance(300.0)
            resolver = GroundingResolver(on_resolved=recording.record_perception)
            hit = resolver.resolve(recording, TargetSpec(name="Order Search", automation_id="search_box"))
            assert hit is not None
            advance(100.0)
            recording.button("left", True, hit.normalised_center[0], hit.normalised_center[1])
            advance(85.0)
            recording.button("left", False, hit.normalised_center[0], hit.normalised_center[1])
            advance(200.0)
            recording.text("PO-2026-9999")
            advance(150.0)
            recording.wheel(-3)

        # Legacy format untouched.
        legacy_lines = [json.loads(line) for line in legacy_log.read_text().splitlines() if line.strip()]
        assert legacy_lines[0]["op"] == "launch"
        assert all("op" in item for item in legacy_lines)

        # Structured session trace contains window, UIA identity, click timing, text, scroll.
        trace = load_session_trace(session_log)
        assert trace.authorised is True
        assert trace.session_id == "rec-001"
        kinds = [e.kind for e in trace.events]
        assert TraceEventKind.APP_LAUNCH in kinds
        assert TraceEventKind.WINDOW_CHANGE in kinds
        assert TraceEventKind.TARGET_OBSERVED in kinds
        assert TraceEventKind.CLICK in kinds
        assert TraceEventKind.TYPE_TEXT in kinds
        assert TraceEventKind.SCROLL in kinds
        click_ev = next(e for e in trace.events if e.kind is TraceEventKind.CLICK)
        assert click_ev.duration_ms == pytest.approx(85.0)
        obs_ev = next(e for e in trace.events if e.kind is TraceEventKind.TARGET_OBSERVED)
        assert obs_ev.target is not None
        assert obs_ev.target.automation_id == "search_box"
        assert obs_ev.target.source == "uia"

    def test_unauthorised_trace_is_rejected_by_default(self) -> None:
        trace = load_session_trace(FIXTURE).model_copy(update={"authorised": False})
        with pytest.raises(PermissionError, match="unauthorised"):
            mine_session(trace)


class TestWorkflowMining:
    def test_deterministic_extraction_of_multi_app_workflow_and_loop(self) -> None:
        trace = load_session_trace(FIXTURE)
        cfg = MiningConfig(
            idle_gap_ms=30_000.0,
            min_workflow_support=2,
            min_node_support=2,
            min_edge_support=1,
            min_region_support=2,
            min_sequence_length=2,
        )
        bundle_a = mine_session(trace, config=cfg)
        bundle_b = mine_session(trace, config=cfg)

        # Strictly deterministic output.
        assert bundle_a.model_dump_json() == bundle_b.model_dump_json()

        # Defaults to unapproved draft.
        assert bundle_a.approval.status == "draft"
        assert bundle_a.ui_map.approval.status == "draft"
        assert len(bundle_a.workflows) == 1

        wf = bundle_a.workflows[0]
        assert wf.approval.status == "draft"
        assert wf.support == 2
        assert 0.0 < wf.confidence <= 1.0

        # Multi-app sequence captured with loop inside browser nodes.
        node_ids = {n.node_id for n in wf.template.nodes}
        assert "pdf_reader:step" in node_ids
        assert "browser:search_box" in node_ids
        assert "browser:result_row" in node_ids
        assert "spreadsheet:cell_a1" in node_ids
        # Detected loop between browser result_row and search_box.
        assert wf.detected_loops
        assert any("search_box" in loop and "result_row" in loop for loop in wf.detected_loops)

        # One-off noise node/segment/region filtered out.
        assert "browser:promo_banner" not in node_ids
        assert "chat" not in bundle_a.ui_map.apps
        assert "promo_banner" not in bundle_a.ui_map.apps.get("browser", {})

        # UI regions preserve semantic UIA/OCR labels and stay inside desktop bounds.
        search_target = bundle_a.ui_map.apps["browser"]["search_box"]
        assert search_target.source == "uia"
        assert search_target.automation_id == "search_box"
        assert 0.0 < search_target.cx < 1.0 and 0.0 < search_target.cy < 1.0
        result_target = bundle_a.ui_map.apps["browser"]["result_row"]
        assert result_target.source == "ocr"
        assert result_target.label == "Result Row"

    def test_support_threshold_controls_noise_filtering(self) -> None:
        trace = load_session_trace(FIXTURE)
        # Strict threshold filters out the 2-occurrence workflow completely.
        strict_bundle = mine_session(trace, config=MiningConfig(min_workflow_support=3))
        assert len(strict_bundle.workflows) == 0

        # Lower node & region support keeps the one-off vision promo banner.
        loose_bundle = mine_session(
            trace,
            config=MiningConfig(
                min_workflow_support=2,
                min_node_support=1,
                min_region_support=1,
            ),
        )
        assert len(loose_bundle.workflows) == 1
        node_ids = {n.node_id for n in loose_bundle.workflows[0].template.nodes}
        assert "browser:promo_banner" in node_ids
        assert "promo_banner" in loose_bundle.ui_map.apps.get("browser", {})

    def test_repeated_sequence_splitting_without_idle_gaps(self) -> None:
        events: list[SessionTraceEvent] = []
        t = 0.0
        for idx in range(2):
            events.append(
                SessionTraceEvent(t_ms=t, kind=TraceEventKind.APP_LAUNCH, app=AppKind.PDF_READER, duration_ms=500)
            )
            t += 1000.0
            events.append(
                SessionTraceEvent(t_ms=t, kind=TraceEventKind.SCROLL, app=AppKind.PDF_READER, wheel_delta=-4)
            )
            t += 1000.0
            events.append(
                SessionTraceEvent(t_ms=t, kind=TraceEventKind.APP_SWITCH, app=AppKind.BROWSER, duration_ms=400)
            )
            t += 800.0
            events.append(
                SessionTraceEvent(
                    t_ms=t,
                    kind=TraceEventKind.CLICK,
                    app=AppKind.BROWSER,
                    x=0.45,
                    y=0.20,
                    button="left",
                    target=TargetIdentity(source="uia", automation_id="query_input", name="Query"),
                )
            )
            t += 600.0
            events.append(
                SessionTraceEvent(t_ms=t, kind=TraceEventKind.TYPE_TEXT, app=AppKind.BROWSER, text=f"REQ-{idx}")
            )
            t += 1200.0
        trace = SessionTrace(session_id="continuous-01", authorised=True, events=tuple(events))
        bundle = mine_session(trace, config=MiningConfig(idle_gap_ms=60_000.0, min_workflow_support=2))
        assert len(bundle.workflows) == 1
        assert bundle.workflows[0].support == 2

    def test_redact_text_option(self) -> None:
        trace = load_session_trace(FIXTURE)
        bundle = mine_session(trace, config=MiningConfig(redact_text=True))
        assert bundle.workflows
        typed_texts = [
            a.params.get("text")
            for n in bundle.workflows[0].template.nodes
            for a in n.actions
            if a.kind.value == "type_text"
        ]
        assert typed_texts
        assert all(t == "{input_text}" for t in typed_texts)


class TestApprovalGateAndReplay:
    def test_unapproved_template_refused_then_replayed_after_approval(
        self, tmp_path: Path
    ) -> None:
        trace = load_session_trace(FIXTURE)
        bundle = mine_session(trace)
        out_dir = tmp_path / "mined"
        save_mined_artifacts(bundle, out_dir)

        # Unapproved bundle cannot be loaded.
        with pytest.raises(ApprovalRequiredError, match="not approved"):
            load_approved_templates(out_dir)
        with pytest.raises(ApprovalRequiredError, match="not approved"):
            load_mined_catalog(out_dir)

        # Rejected workflow also refused.
        update_artifact_approval(out_dir, status="rejected", reviewer="alice", notes="needs edit")
        with pytest.raises(ApprovalRequiredError, match="rejected"):
            load_mined_catalog(out_dir)

        # Approve bundle and verify full SimulationRunner + replay_plan execution.
        update_artifact_approval(
            out_dir,
            status="approved",
            reviewer="alice",
            reviewed_at="2026-12-29T12:00:00+00:00",
            notes="verified DAG and UI regions",
        )
        catalog = load_mined_catalog(out_dir)
        assert len(catalog.templates) == 1
        mined_id = catalog.templates[0].template_id

        persona = PersonaFactory(seed=42).create(persona_id="P-MINED", display_name="Mined Tester")
        cfg = SimulationConfig(include_distractions=False)
        plan_a = SimulationRunner(
            persona,
            seed=101,
            config=cfg,
            templates=catalog.templates,
            ui_map=catalog.ui_map,
        ).run(day=WEDNESDAY, duration_s=600)
        plan_b = SimulationRunner(
            persona,
            seed=101,
            config=cfg,
            templates=catalog.templates,
            ui_map=catalog.ui_map,
        ).run(day=WEDNESDAY, duration_s=600)

        assert plan_a.workflow_ids
        assert set(plan_a.workflow_ids) == {mined_id}
        assert len(plan_a.inputs) > 20
        assert [e.model_dump() for e in plan_a.inputs[:200]] == [
            e.model_dump() for e in plan_b.inputs[:200]
        ]

        # Replay deterministically via DryRunBackend with safe allow-list.
        backend = DryRunBackend()
        policy = SafetyPolicy(
            allowed_executables=frozenset(
                {
                    r"C:\Program Files\Adobe\Acrobat DC\Acrobat\Acrobat.exe",
                    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                    r"C:\Program Files\Microsoft Office\root\Office16\EXCEL.EXE",
                }
            ),
            allow_launch=True,
        )
        stats = replay_plan(plan_a, backend, persona=persona, speed=0.0, policy=policy)
        assert stats.commands > 0
        assert stats.errors == []
        assert any(e.kind is InputKind.KEY_DOWN for e in plan_a.inputs)

    def test_tampered_approved_artifact_fails_validation(self, tmp_path: Path) -> None:
        trace = load_session_trace(FIXTURE)
        bundle = mine_session(trace)
        out_dir = tmp_path / "mined"
        save_mined_artifacts(bundle, out_dir)
        update_artifact_approval(out_dir, status="approved", reviewer="bob")

        # Inject a dangling edge into the source-of-truth workflow file.
        tid = bundle.workflows[0].template.template_id
        wf_path = out_dir / "workflows" / f"{tid}.json"
        data = json.loads(wf_path.read_text(encoding="utf-8"))
        data["template"]["nodes"][0]["transitions"]["does_not_exist"] = 1.0
        wf_path.write_text(json.dumps(data), encoding="utf-8")

        with pytest.raises(ArtifactValidationError, match="dangling edge"):
            load_mined_catalog(out_dir)

    def test_manual_edits_preserved_through_approve_and_load(self, tmp_path: Path) -> None:
        trace = load_session_trace(FIXTURE)
        bundle = mine_session(trace)
        out_dir = tmp_path / "mined"
        save_mined_artifacts(bundle, out_dir)

        tid = bundle.workflows[0].template.template_id
        wf_path = out_dir / "workflows" / f"{tid}.json"
        ui_map_path = out_dir / "ui_map.json"

        # Manually edit workflow name and a UI region coordinate/label.
        wf_data = json.loads(wf_path.read_text(encoding="utf-8"))
        wf_data["template"]["name"] = "Reviewed Invoice Posting"
        wf_path.write_text(json.dumps(wf_data, indent=2), encoding="utf-8")

        ui_data = json.loads(ui_map_path.read_text(encoding="utf-8"))
        ui_data["apps"]["browser"]["search_box"]["cx"] = 0.42
        ui_data["apps"]["browser"]["search_box"]["label"] = "PO Search Field"
        ui_map_path.write_text(json.dumps(ui_data, indent=2), encoding="utf-8")

        # Reconciled load sees manual edits before approval.
        reconciled = load_mined_bundle(out_dir)
        assert reconciled.workflows[0].template.name == "Reviewed Invoice Posting"
        assert reconciled.ui_map.apps["browser"]["search_box"].cx == pytest.approx(0.42)
        assert reconciled.ui_map.apps["browser"]["search_box"].label == "PO Search Field"

        # Approving the bundle preserves edits and syncs manifest.json.
        update_artifact_approval(out_dir, status="approved", reviewer="alice")
        manifest_data = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest_data["workflows"][0]["template"]["name"] == "Reviewed Invoice Posting"
        assert manifest_data["ui_map"]["apps"]["browser"]["search_box"]["cx"] == pytest.approx(0.42)

        catalog = load_mined_catalog(out_dir)
        assert catalog.templates[0].name == "Reviewed Invoice Posting"
        assert catalog.ui_map[AppKind.BROWSER]["search_box"].cx == pytest.approx(0.42)
        assert catalog.ui_map[AppKind.BROWSER]["search_box"].label == "PO Search Field"

    def test_mismatched_manifest_and_workflow_files_fail_validation(self, tmp_path: Path) -> None:
        trace = load_session_trace(FIXTURE)
        bundle = mine_session(trace)
        out_dir = tmp_path / "mined"
        save_mined_artifacts(bundle, out_dir)

        tid = bundle.workflows[0].template.template_id
        extra_path = out_dir / "workflows" / "extra_workflow.json"
        wf_data = json.loads((out_dir / "workflows" / f"{tid}.json").read_text(encoding="utf-8"))
        wf_data["template"]["template_id"] = "extra_workflow"
        extra_path.write_text(json.dumps(wf_data), encoding="utf-8")

        with pytest.raises(ArtifactValidationError, match="do not match"):
            load_mined_bundle(out_dir)

        # Filename stem mismatch also fails.
        extra_path.unlink()
        wf_path = out_dir / "workflows" / f"{tid}.json"
        bad_stem_data = json.loads(wf_path.read_text(encoding="utf-8"))
        bad_stem_data["template"]["template_id"] = "renamed_id"
        wf_path.write_text(json.dumps(bad_stem_data), encoding="utf-8")

        with pytest.raises(ArtifactValidationError, match="does not match template_id"):
            load_mined_bundle(out_dir)

    def test_template_approval_does_not_approve_ui_map(self, tmp_path: Path) -> None:
        trace = load_session_trace(FIXTURE)
        bundle = mine_session(trace)
        out_dir = tmp_path / "mined"
        save_mined_artifacts(bundle, out_dir)

        tid = bundle.workflows[0].template.template_id
        updated = update_artifact_approval(
            out_dir, status="approved", reviewer="alice", template_id=tid
        )
        assert updated.workflows[0].approval.is_approved  # type: ignore[union-attr]
        assert updated.ui_map.approval.status == "draft"  # type: ignore[union-attr]
        assert updated.approval.status == "draft"

        # Loading still fails until ui_map.json is explicitly approved.
        with pytest.raises(ApprovalRequiredError, match="UI map is not approved"):
            load_mined_catalog(out_dir)

        # Direct ui_map.json approval completes the bundle.
        update_artifact_approval(out_dir / "ui_map.json", status="approved", reviewer="alice")
        reconciled = load_mined_bundle(out_dir)
        assert reconciled.ui_map.approval.is_approved
        assert reconciled.approval.is_approved
        catalog = load_mined_catalog(out_dir)
        assert catalog.templates[0].template_id == tid


class TestMiningCli:
    def test_cli_mine_review_and_run_flow(self, tmp_path: Path) -> None:
        runner = CliRunner()
        out_dir = tmp_path / "artifacts"
        plan_path = tmp_path / "plan.json"

        res_mine = runner.invoke(
            app,
            ["mine", "--trace", str(FIXTURE), "--out-dir", str(out_dir)],
        )
        assert res_mine.exit_code == 0, res_mine.output
        assert (out_dir / "manifest.json").exists()
        assert (out_dir / "ui_map.json").exists()
        bundle = load_mined_bundle(out_dir)
        assert bundle.approval.status == "draft"

        # run-mined must refuse draft artifacts.
        res_refused = runner.invoke(
            app,
            ["run-mined", "--artifacts", str(out_dir), "--out", str(plan_path)],
        )
        assert res_refused.exit_code == 2
        assert not plan_path.exists()

        # review-mined inspects and approves.
        res_inspect = runner.invoke(app, ["review-mined", "--path", str(out_dir)])
        assert res_inspect.exit_code == 0, res_inspect.output
        assert "draft" in res_inspect.output

        res_approve = runner.invoke(
            app,
            [
                "review-mined",
                "--path",
                str(out_dir),
                "--approve",
                "--reviewer",
                "qa-lead",
                "--note",
                "LGTM",
            ],
        )
        assert res_approve.exit_code == 0, res_approve.output
        assert "approved" in res_approve.output

        # Now run-mined succeeds in dry-run mode.
        res_run = runner.invoke(
            app,
            [
                "run-mined",
                "--artifacts",
                str(out_dir),
                "--hours",
                "0.1",
                "--out",
                str(plan_path),
            ],
        )
        assert res_run.exit_code == 0, res_run.output
        assert plan_path.exists()

        # Refuses live mode without --arm even when artifacts are approved.
        res_live = runner.invoke(
            app,
            ["run-mined", "--artifacts", str(out_dir), "--live", "--out", str(plan_path)],
        )
        assert res_live.exit_code == 2

    def test_cli_per_file_workflow_and_ui_map_approval_flow(self, tmp_path: Path) -> None:
        runner = CliRunner()
        out_dir = tmp_path / "artifacts"
        plan_path = tmp_path / "plan.json"

        assert runner.invoke(app, ["mine", "--trace", str(FIXTURE), "--out-dir", str(out_dir)]).exit_code == 0
        bundle = load_mined_bundle(out_dir)
        tid = bundle.workflows[0].template.template_id
        wf_path = out_dir / "workflows" / f"{tid}.json"
        ui_map_path = out_dir / "ui_map.json"

        # Inspect ui_map.json directly.
        res_ui_inspect = runner.invoke(app, ["review-mined", "--path", str(ui_map_path)])
        assert res_ui_inspect.exit_code == 0, res_ui_inspect.output
        assert "UI map artifact" in res_ui_inspect.output
        assert "Next step:" in res_ui_inspect.output

        # Approve only the workflow file; manifest reconciles, ui_map stays draft.
        res_wf = runner.invoke(
            app,
            ["review-mined", "--path", str(wf_path), "--approve", "--reviewer", "qa"],
        )
        assert res_wf.exit_code == 0, res_wf.output
        assert "ui_map.json (draft)" in res_wf.output
        assert f"review-mined --path {ui_map_path} --approve" in "".join(res_wf.output.splitlines())
        manifest_after_wf = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest_after_wf["workflows"][0]["approval"]["status"] == "approved"
        assert manifest_after_wf["ui_map"]["approval"]["status"] == "draft"
        assert manifest_after_wf["approval"]["status"] == "draft"

        # run-mined refuses until ui_map.json is approved.
        res_blocked = runner.invoke(
            app, ["run-mined", "--artifacts", str(out_dir), "--out", str(plan_path)]
        )
        assert res_blocked.exit_code == 2

        # Approve ui_map.json directly; bundle becomes fully approved and runnable.
        res_ui_approve = runner.invoke(
            app,
            ["review-mined", "--path", str(ui_map_path), "--approve", "--reviewer", "qa"],
        )
        assert res_ui_approve.exit_code == 0, res_ui_approve.output
        assert f"run-mined --artifacts {out_dir}" in "".join(res_ui_approve.output.splitlines())
        manifest_after_ui = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest_after_ui["ui_map"]["approval"]["status"] == "approved"
        assert manifest_after_ui["approval"]["status"] == "approved"

        res_run = runner.invoke(
            app,
            ["run-mined", "--artifacts", str(out_dir), "--hours", "0.05", "--out", str(plan_path)],
        )
        assert res_run.exit_code == 0, res_run.output
        assert plan_path.exists()

        # Rejecting ui_map.json flips bundle status away from approved.
        res_ui_reject = runner.invoke(
            app,
            ["review-mined", "--path", str(ui_map_path), "--reject", "--reviewer", "qa"],
        )
        assert res_ui_reject.exit_code == 0, res_ui_reject.output
        assert "rejected" in res_ui_reject.output
        manifest_after_rej = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        assert manifest_after_rej["ui_map"]["approval"]["status"] == "rejected"
        assert manifest_after_rej["approval"]["status"] == "rejected"

        # --template is rejected on ui_map.json.
        res_bad_flag = runner.invoke(
            app,
            ["review-mined", "--path", str(ui_map_path), "--template", tid, "--approve"],
        )
        assert res_bad_flag.exit_code == 2
