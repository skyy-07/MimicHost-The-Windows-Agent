"""Tests for structured office job execution."""

from __future__ import annotations

import json
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mimichost.actuation import ActuationBackend, AgentError, DryRunBackend, SafetyPolicy
from mimichost.cli import app
from mimichost.office import (
    JobInputError,
    JobRecord,
    OfficeStep,
    OfficeTaskRunner,
    OfficeWorkflow,
    PaceConfig,
    PopupPolicy,
    RetryPolicy,
    TemplateRenderError,
    job_batch_from_records,
    load_jobs,
    load_workflow,
    render_template,
)
from mimichost.perception import (
    GroundedTarget,
    GroundingResolver,
    OcrEngine,
    OcrResult,
    ScreenshotFrame,
    ScreenStateVerifier,
    TargetSpec,
    TransitionExpectation,
    TransitionResult,
    VisionEndpointClient,
    VisionEndpointConfig,
)

# --------------------------------------------------------------------------- #
# test doubles
# --------------------------------------------------------------------------- #


def _png(size: tuple[int, int] = (16, 16)) -> bytes:
    width, height = size
    row = b"\x00" + b"\x10\x20\x30" * width
    raw = row * height

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


class _FakeOcrEngine(OcrEngine):
    name = "fake"

    def __init__(self, texts: list[str] | None = None) -> None:
        self.texts = list(texts or [])

    def recognize(self, png_bytes: bytes) -> OcrResult:
        if self.texts:
            return OcrResult(text=self.texts.pop(0), words=(), lines=())
        return OcrResult(text="Ready", words=(), lines=())


class _FakeResolver(GroundingResolver):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[TargetSpec] = []

    def resolve(
        self,
        backend: object,
        target: TargetSpec,
        *,
        screen: dict[str, int] | None = None,
    ) -> GroundedTarget | None:
        self.calls.append(target)
        screen_info = dict(screen or self.default_screen)
        elem = {
            "name": target.name or target.label or "target",
            "left": 100.0,
            "top": 100.0,
            "right": 300.0,
            "bottom": 140.0,
            "width": 200.0,
            "height": 40.0,
            "enabled": True,
            "offscreen": False,
        }
        norm = (
            (elem["left"] + elem["right"]) / 2.0 / screen_info["width"],
            (elem["top"] + elem["bottom"]) / 2.0 / screen_info["height"],
        )
        return GroundedTarget(
            source="uia",
            element=elem,
            screen=screen_info,
            normalised_center=norm,
            width_px=200.0,
            height_px=40.0,
            matched_text=str(elem["name"]),
        )


class _FakeVerifier(ScreenStateVerifier):
    def __init__(self, results: list[TransitionResult] | None = None) -> None:
        super().__init__()
        self.results = list(results or [])
        self.calls = 0

    def capture_frame(
        self,
        backend: ActuationBackend,
        *,
        region: tuple[int, int, int, int] | None = None,
    ) -> ScreenshotFrame:
        return ScreenshotFrame(png_bytes=_png(), width=16, height=16)

    def verify_transition(
        self,
        backend: ActuationBackend,
        expectation: TransitionExpectation | None = None,
        *,
        before_frame: ScreenshotFrame | None = None,
        before_ocr: OcrResult | None = None,
        region: tuple[int, int, int, int] | None = None,
    ) -> TransitionResult:
        self.calls += 1
        if self.results:
            return self.results.pop(0)
        return TransitionResult(ok=True, status="ok")


class _MockBackend(DryRunBackend):
    """Dry-run backend that reports a focused window and supports fault injection."""

    def __init__(
        self,
        window: str = "notepad.exe",
        *,
        focus_failures: int = 0,
        active_failures: int = 0,
    ) -> None:
        super().__init__()
        self.window = window
        self.focus_failures = focus_failures
        self.active_failures = active_failures
        self.focus_calls = 0
        self.operations: list[str] = []

    def execute(self, op: str, **args: Any) -> dict[str, Any]:
        self.operations.append(op)
        if op == "active_window":
            if self.active_failures > 0:
                self.active_failures -= 1
                return {"window": {"process": "other.exe", "title": "Other"}}
            return {
                "window": {
                    "process": self.window,
                    "title": self.window,
                    "focused": True,
                }
            }
        if op == "focus":
            self.focus_calls += 1
            if self.focus_failures > 0:
                self.focus_failures -= 1
                return {"focused": False}
        if op == "windows":
            return {
                "windows": [
                    {
                        "process": self.window,
                        "title": self.window,
                        "focused": True,
                        "width": 1920,
                        "height": 1080,
                    }
                ]
            }
        return super().execute(op, **args)


def _csv(tmp_path: Path, name: str = "jobs.csv", body: str | None = None) -> Path:
    path = tmp_path / name
    path.write_text(
        body
        or "id,customer,amount\nINV-1,Acme,120.50\nINV-2,Globex,75\n",
        encoding="utf-8",
    )
    return path


def _workflow_payload() -> dict[str, Any]:
    return {
        "id": "invoice-run",
        "name": "Approve invoices",
        "window": "notepad.exe",
        "apps": {"notepad": "notepad.exe"},
        "steps": [
            {
                "id": "open",
                "kind": "launch",
                "app": "notepad",
                "arguments": "",
                "match": "notepad.exe",
                "expect": {"expect_text": ["Notepad"], "timeout_s": 0.0},
            },
            {
                "id": "customer",
                "kind": "type_text",
                "text": "Approve {customer} for {amount}",
            },
            {
                "id": "save",
                "kind": "hotkey",
                "keys": ["ctrl", "s"],
            },
            {
                "id": "click-approve",
                "kind": "click",
                "target": {"name": "Approve", "label": "Approve"},
            },
            {
                "id": "done",
                "kind": "verify",
                "expect": {"expect_text": ["Approved {id}"], "timeout_s": 0.0},
            },
        ],
    }


# --------------------------------------------------------------------------- #
# jobs
# --------------------------------------------------------------------------- #


def test_render_template_and_missing_fields() -> None:
    fields = {"customer": "Acme", "amount": "12.50"}
    assert render_template("Approve {customer} {{amount}}", fields) == "Approve Acme 12.50"
    with pytest.raises(TemplateRenderError, match="missing job field"):
        render_template("Hello {missing}", fields)
    assert render_template("Hello {missing}", fields, strict=False) == "Hello {missing}"


def test_load_csv_tsv_and_duplicate_ids(tmp_path: Path) -> None:
    path = _csv(tmp_path)
    batch = load_jobs(path)
    assert batch.fmt == "csv"
    assert batch.columns == ("id", "customer", "amount")
    assert [r.record_id for r in batch] == ["INV-1", "INV-2"]
    assert batch.records[0]["customer"] == "Acme"

    dup = _csv(
        tmp_path,
        "dup.csv",
        "id,name\nA,one\nA,two\n,name\n",
    )
    batch_dup = load_jobs(dup)
    assert [r.record_id for r in batch_dup] == ["A", "A-2", "row-3"]
    assert batch_dup.records[1].get("name") == "two"

    tsv = _csv(tmp_path, "jobs.tsv", "id\tname\n1\tAlice\n")
    assert load_jobs(tsv).records[0]["name"] == "Alice"

    limited = load_jobs(path, limit=1)
    assert len(limited) == 1


def test_load_json_jsonl_and_errors(tmp_path: Path) -> None:
    payload = {"jobs": [{"id": "T-1", "title": "Reset password", "priority": 2}]}
    path = tmp_path / "tickets.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    batch = load_jobs(path)
    assert batch.fmt == "json"
    assert batch.records[0].record_id == "T-1"
    assert batch.records[0]["priority"] == "2"

    jsonl = tmp_path / "tickets.jsonl"
    jsonl.write_text('{"id":"A","tags":["x","y"]}\n\n{"title":"no id"}\n', encoding="utf-8")
    batch_jsonl = load_jobs(jsonl)
    assert [r.record_id for r in batch_jsonl] == ["A", "job-2"]
    assert batch_jsonl.records[0]["tags"] == '["x", "y"]'

    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(JobInputError, match="invalid JSON"):
        load_jobs(bad)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(JobInputError, match="JSON object"):
        load_jobs(bad_json)

    with pytest.raises(JobInputError, match="does not exist"):
        load_jobs(tmp_path / "missing.csv")
    unsupported = tmp_path / "jobs.xml"
    unsupported.write_text("<jobs/>", encoding="utf-8")
    with pytest.raises(JobInputError, match="unsupported"):
        load_jobs(unsupported)
    with pytest.raises(ValueError, match="limit"):
        load_jobs(path, limit=-1)


def _write_xlsx(path: Path) -> None:
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel_ns = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    files = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            "</Types>"
        ),
        "_rels/.rels": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            "</Relationships>"
        ),
        "xl/workbook.xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><workbook {ns} {rel_ns}>'
            '<sheets><sheet name="Tickets" sheetId="1" r:id="rId1"/>'
            '<sheet name="Other" sheetId="2" r:id="rId2"/></sheets></workbook>'
        ),
        "xl/_rels/workbook.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="worksheet" Target="worksheets/sheet1.xml"/>'
            '<Relationship Id="rId2" Type="worksheet" Target="worksheets/sheet2.xml"/>'
            "</Relationships>"
        ),
        "xl/sharedStrings.xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><sst {ns}>'
            "<si><t>id</t></si><si><t>subject</t></si><si><t>done</t></si>"
            "<si><t>T-1</t></si><si><t>Reset password</t></si>"
            "</sst>"
        ),
        "xl/worksheets/sheet1.xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><worksheet {ns}><sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c>'
            '<c r="C1" t="s"><v>2</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>3</v></c><c r="B2" t="s"><v>4</v></c>'
            '<c r="C2" t="b"><v>1</v></c></row>'
            '<row r="3"><c r="A3" t="inlineStr"><is><t>T-2</t></is></c>'
            '<c r="B3"><v>42</v></c></row>'
            "</sheetData></worksheet>"
        ),
        "xl/worksheets/sheet2.xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><worksheet {ns}><sheetData>'
            '<row r="1"><c r="A1" t="inlineStr"><is><t>other</t></is></c></row>'
            "</sheetData></worksheet>"
        ),
    }
    with zipfile.ZipFile(path, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)


def test_load_xlsx(tmp_path: Path) -> None:
    path = tmp_path / "tickets.xlsx"
    _write_xlsx(path)
    batch = load_jobs(path)
    assert batch.fmt == "xlsx"
    assert batch.columns == ("id", "subject", "done")
    assert [r.record_id for r in batch] == ["T-1", "T-2"]
    assert batch.records[0]["done"] == "true"
    assert batch.records[1]["subject"] == "42"

    other = load_jobs(path, sheet="Other")
    assert other.columns == ("other",)

    with pytest.raises(JobInputError, match="worksheet"):
        load_jobs(path, sheet="Missing")

    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"not a zip")
    with pytest.raises(JobInputError, match="cannot read xlsx"):
        load_jobs(bad)


def test_load_eml_file_and_directory(tmp_path: Path) -> None:
    mail = (
        "From: user@example.com\n"
        "To: help@example.com\n"
        "Subject: Printer offline\n"
        "Date: Mon, 1 Jan 2026 09:00:00 +0000\n"
        "Content-Type: text/plain; charset=utf-8\n\n"
        "My printer is offline.\n"
    )
    single = tmp_path / "ticket.eml"
    single.write_text(mail, encoding="utf-8")
    loaded = load_jobs(single)
    assert loaded.fmt == "eml"
    record = loaded.records[0]
    assert record.record_id == "ticket"
    assert record["subject"] == "Printer offline"
    assert "printer is offline" in record["body"]
    assert record["from"] == "user@example.com"

    folder = tmp_path / "inbox"
    folder.mkdir()
    (folder / "a.eml").write_text(mail, encoding="utf-8")
    (folder / "b.eml").write_text(mail.replace("Printer", "Scanner"), encoding="utf-8")
    (folder / "ignore.txt").write_text("ignored", encoding="utf-8")
    batch = load_jobs(folder)
    assert batch.fmt == "eml_dir"
    assert [r.record_id for r in batch] == ["a", "b"]

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(JobInputError, match=r"no \.eml"):
        load_jobs(empty)


# --------------------------------------------------------------------------- #
# workflow
# --------------------------------------------------------------------------- #


def test_workflow_validation_and_rendering(tmp_path: Path) -> None:
    payload = _workflow_payload()
    path = tmp_path / "workflow.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    wf = load_workflow(path)
    assert wf.id == "invoice-run"
    record = JobRecord(record_id="INV-1", fields={"id": "INV-1", "customer": "Acme", "amount": "10"})
    rendered = wf.steps[1].render(record)
    assert rendered.text == "Approve Acme for 10"

    with pytest.raises(TemplateRenderError):
        wf.steps[1].render(JobRecord(record_id="x", fields={}))

    with pytest.raises(ValidationError, match="duplicate step id"):
        OfficeWorkflow.model_validate(
            {
                "id": "dup",
                "steps": [
                    {"id": "a", "kind": "wait", "seconds": 0},
                    {"id": "a", "kind": "wait", "seconds": 0},
                ],
            }
        )
    with pytest.raises(ValidationError, match="requires 'target'"):
        OfficeStep.model_validate({"id": "click", "kind": "click"})
    with pytest.raises(ValidationError, match="requires 'text'"):
        OfficeStep.model_validate({"id": "type", "kind": "type_text"})
    with pytest.raises(ValidationError, match="requires 'expect'"):
        OfficeStep.model_validate({"id": "v", "kind": "verify"})
    with pytest.raises(ValidationError, match="requires 'match'"):
        OfficeStep.model_validate({"id": "f", "kind": "focus"})
    with pytest.raises(ValueError, match="invalid workflow JSON"):
        bad = tmp_path / "bad.json"
        bad.write_text("{", encoding="utf-8")
        load_workflow(bad)


# --------------------------------------------------------------------------- #
# runner end-to-end
# --------------------------------------------------------------------------- #


def test_runner_dry_run_end_to_end(tmp_path: Path) -> None:
    workflow = OfficeWorkflow.model_validate(_workflow_payload())
    backend = _MockBackend()
    resolver = _FakeResolver()
    verifier = _FakeVerifier()
    policy = SafetyPolicy(
        allowed_executables=frozenset({"notepad.exe"}),
        allow_launch=True,
    )
    runner = OfficeTaskRunner(
        backend,
        workflow,
        resolver=resolver,
        state_verifier=verifier,
        policy=policy,
        speed=0,
    )
    report = runner.run(_csv(tmp_path))
    assert report.dry_run is True
    assert report.total_records == 2
    assert report.processed == 2
    assert report.succeeded == 2
    assert report.failed == 0
    assert [j.record_id for j in report.jobs] == ["INV-1", "INV-2"]
    first = report.jobs[0]
    assert all(step.status == "ok" for step in first.steps)
    assert [step.kind for step in first.steps] == ["launch", "type_text", "hotkey", "click", "verify"]
    type_step = first.steps[1]
    assert type_step.output["mode"] == "text"
    assert type_step.output["chars"] == len("Approve Acme for 120.50")
    # Launch happened twice (one per record), text carried rendered job fields.
    launch_ops = [entry for entry in backend.log if entry["op"] == "launch"]
    assert len(launch_ops) == 2
    assert launch_ops[0]["executable"] == "notepad.exe"
    text_ops = [entry for entry in backend.log if entry["op"] == "text"]
    assert text_ops[0]["text"] == "Approve Acme for 120.50"
    assert text_ops[1]["text"] == "Approve Globex for 75"
    assert resolver.calls[0].label == "Approve"
    assert report.model_dump_json()  # serialisable for CLI/CI artefacts


def test_runner_retries_focus_loss_and_loading(tmp_path: Path) -> None:
    workflow = OfficeWorkflow.model_validate(
        {
            "id": "retry",
            "window": "notepad.exe",
            "steps": [
                {
                    "id": "type",
                    "kind": "type_text",
                    "text": "hello {name}",
                    "expect": {"timeout_s": 0.0},
                    "max_attempts": 3,
                }
            ],
        }
    )
    backend = _MockBackend(focus_failures=1, active_failures=1)
    verifier = _FakeVerifier(
        [
            TransitionResult(ok=False, status="loading_timeout", message="still loading"),
            TransitionResult(ok=True, status="ok"),
        ]
    )
    runner = OfficeTaskRunner(
        backend,
        workflow,
        resolver=_FakeResolver(),
        state_verifier=verifier,
        policy=SafetyPolicy(),
        retry=RetryPolicy(max_attempts=3, backoff_s=0.0, retry_action_on_verification_failure=True),
        speed=0,
    )
    record = JobRecord(record_id="1", fields={"name": "Ada"})
    result = runner.execute_job(record)
    assert result.status == "ok"
    assert result.steps[0].attempts == 2
    assert result.steps[0].transition_status == "ok"


def test_runner_recovery_dismisses_safe_popup_only() -> None:
    workflow = OfficeWorkflow.model_validate(
        {
            "id": "popup",
            "steps": [
                {
                    "id": "click",
                    "kind": "click",
                    "target": {"name": "Save"},
                    "expect": {"timeout_s": 0.0},
                }
            ],
        }
    )

    from mimichost.perception import ScreenFinding

    dialog = TransitionResult(
        ok=False,
        status="unexpected_dialog",
        findings=(ScreenFinding(kind="dialog", label="Update available", text="Click OK to continue"),),
        message="dialog",
    )
    backend = _MockBackend()
    verifier = _FakeVerifier([dialog, TransitionResult(ok=True, status="ok")])
    runner = OfficeTaskRunner(
        backend,
        workflow,
        resolver=_FakeResolver(),
        state_verifier=verifier,
        policy=SafetyPolicy(),
        popup=PopupPolicy(safe_buttons=("OK",), settle_s=0.0),
        speed=0,
    )
    result = runner.execute_job(JobRecord(record_id="1"))
    assert result.status == "ok"
    assert result.steps[0].popups_dismissed == 1
    assert any(entry["op"] == "ui_invoke" and entry.get("name") == "OK" for entry in backend.log)

    risky = TransitionResult(
        ok=False,
        status="unexpected_dialog",
        findings=(ScreenFinding(kind="dialog", label="Confirm delete", text="Delete all records?"),),
        message="dialog",
    )
    risky_backend = _MockBackend()
    risky_runner = OfficeTaskRunner(
        risky_backend,
        workflow,
        resolver=_FakeResolver(),
        state_verifier=_FakeVerifier([risky]),
        policy=SafetyPolicy(),
        popup=PopupPolicy(safe_buttons=("OK",), settle_s=0.0),
        speed=0,
    )
    risky_result = risky_runner.execute_job(JobRecord(record_id="1"))
    assert risky_result.status == "failed"
    assert "blocked_dialog" in risky_result.error
    assert not any(entry["op"] == "ui_invoke" for entry in risky_backend.log)
    # Action was not repeated after the dialog blocked progression.
    assert sum(1 for entry in risky_backend.log if entry["op"] == "button") == 2


def test_runner_does_not_repeat_action_after_verification_failure() -> None:
    workflow = OfficeWorkflow.model_validate(
        {
            "id": "verify-fail",
            "steps": [
                {
                    "id": "click",
                    "kind": "click",
                    "target": {"name": "Submit"},
                    "expect": {"expect_text": ["Done"], "timeout_s": 0.0},
                }
            ],
        }
    )
    backend = _MockBackend()
    verifier = _FakeVerifier(
        [TransitionResult(ok=False, status="expected_text_missing", message="Done not found")]
    )
    runner = OfficeTaskRunner(
        backend,
        workflow,
        resolver=_FakeResolver(),
        state_verifier=verifier,
        policy=SafetyPolicy(),
        retry=RetryPolicy(max_attempts=3, backoff_s=0.0),
        speed=0,
    )
    result = runner.execute_job(JobRecord(record_id="1"))
    assert result.status == "failed"
    assert result.steps[0].attempts == 1
    assert "verification_failed" in result.steps[0].error
    assert sum(1 for entry in backend.log if entry["op"] == "button") == 2

    retry_backend = _MockBackend()
    retry_runner = OfficeTaskRunner(
        retry_backend,
        workflow,
        resolver=_FakeResolver(),
        state_verifier=_FakeVerifier(
            [
                TransitionResult(ok=False, status="expected_text_missing", message="missing"),
                TransitionResult(ok=True, status="ok"),
            ]
        ),
        policy=SafetyPolicy(),
        retry=RetryPolicy(
            max_attempts=2,
            backoff_s=0.0,
            retry_action_on_verification_failure=True,
        ),
        speed=0,
    )
    retried = retry_runner.execute_job(JobRecord(record_id="1"))
    assert retried.status == "ok"
    assert retried.steps[0].attempts == 2
    assert sum(1 for entry in retry_backend.log if entry["op"] == "button") == 4


def test_runner_template_policy_and_kill_switch(tmp_path: Path) -> None:
    workflow = OfficeWorkflow.model_validate(
        {
            "id": "policy",
            "apps": {"notepad": "notepad.exe"},
            "steps": [
                {"id": "open", "kind": "launch", "app": "notepad"},
                {"id": "type", "kind": "type_text", "text": "{missing}"},
            ],
        }
    )
    # Default policy denies launches.
    blocked = OfficeTaskRunner(
        _MockBackend(),
        workflow,
        resolver=_FakeResolver(),
        state_verifier=_FakeVerifier(),
        speed=0,
    )
    result = blocked.execute_job(JobRecord(record_id="1"))
    assert result.status == "failed"
    assert "policy_denied" in result.steps[0].error

    # Launch allowed but missing template field is reported without dispatch.
    backend = _MockBackend()
    allowed = OfficeTaskRunner(
        backend,
        workflow,
        resolver=_FakeResolver(),
        state_verifier=_FakeVerifier(),
        policy=SafetyPolicy(allowed_executables=frozenset({"notepad.exe"}), allow_launch=True),
        speed=0,
    )
    result_missing = allowed.execute_job(JobRecord(record_id="1"))
    assert result_missing.status == "failed"
    assert result_missing.steps[0].status == "ok"
    assert result_missing.steps[1].attempts == 0
    assert "template_error" in result_missing.steps[1].error

    # Kill switch aborts before any new job starts.
    kill = tmp_path / "STOP"
    kill.write_text("stop", encoding="utf-8")
    aborted_backend = _MockBackend()
    aborted = OfficeTaskRunner(
        aborted_backend,
        workflow,
        resolver=_FakeResolver(),
        state_verifier=_FakeVerifier(),
        policy=SafetyPolicy(
            allowed_executables=frozenset({"notepad.exe"}),
            allow_launch=True,
            kill_switch=kill,
        ),
        speed=0,
    )
    aborted_result = aborted.execute_job(JobRecord(record_id="1"))
    assert aborted_result.status == "aborted"
    assert aborted_backend.log == []


def test_runner_pacing_and_actions_without_verifier() -> None:
    workflow = OfficeWorkflow.model_validate(
        {
            "id": "actions",
            "apps": {"notepad": "notepad.exe"},
            "steps": [
                {"id": "open", "kind": "launch", "app": "notepad"},
                {
                    "id": "focus",
                    "kind": "focus",
                    "match": "notepad.exe",
                },
                {"id": "wait", "kind": "wait", "seconds": 0.01},
                {
                    "id": "window",
                    "kind": "wait_window",
                    "match": "notepad.exe",
                    "timeout_s": 0.0,
                },
                {
                    "id": "element",
                    "kind": "wait_element",
                    "target": {"name": "Document"},
                    "timeout_s": 0.0,
                },
                {
                    "id": "set",
                    "kind": "set_text",
                    "target": {"name": "Body"},
                    "text": "hello",
                },
                {
                    "id": "click",
                    "kind": "click",
                    "target": {"name": "Body"},
                },
                {
                    "id": "invoke",
                    "kind": "invoke",
                    "target": {"name": "Format"},
                },
                {
                    "id": "scroll",
                    "kind": "scroll",
                    "target": {"name": "Body"},
                    "notches": -1,
                },
                {"id": "key", "kind": "press_key", "key": "\n"},
            ],
        }
    )
    backend = _MockBackend()

    class _ElementBackend(_MockBackend):
        def wait_for_element(self, **kwargs: Any) -> dict[str, Any] | None:
            return {"name": kwargs.get("name") or "x", "enabled": True}

    backend = _ElementBackend()
    runner = OfficeTaskRunner(
        backend,
        workflow,
        resolver=_FakeResolver(),
        state_verifier=None,
        policy=SafetyPolicy(allowed_executables=frozenset({"notepad.exe"}), allow_launch=True),
        pace=PaceConfig(enabled=True, fatigue_pacing=True),
        speed=0,
    )
    result = runner.execute_job(JobRecord(record_id="1"))
    assert result.status == "ok", result
    ops = [entry["op"] for entry in backend.log]
    assert "launch" in ops
    assert "focus" in ops
    assert "ui_set_text" in ops
    assert "ui_invoke" in ops
    assert "wheel" in ops
    assert "key" in ops
    set_step = next(s for s in result.steps if s.step_id == "set")
    assert set_step.output["set"] is True
    # Paced typing emits individual key down/up events.
    key_step = next(s for s in result.steps if s.step_id == "key")
    assert key_step.status == "ok"


def test_runner_perception_failure_is_contained() -> None:
    class _BrokenResolver(GroundingResolver):
        def resolve(self, backend: object, target: TargetSpec, *, screen: object = None) -> None:
            raise TimeoutError("capture hung")

    workflow = OfficeWorkflow.model_validate(
        {
            "id": "perception",
            "steps": [
                {
                    "id": "click",
                    "kind": "click",
                    "target": {"name": "Approve"},
                    "max_attempts": 2,
                    "timeout_s": 0.0,
                }
            ],
        }
    )
    runner = OfficeTaskRunner(
        _MockBackend(),
        workflow,
        resolver=_BrokenResolver(),
        state_verifier=_FakeVerifier(),
        retry=RetryPolicy(max_attempts=2, backoff_s=0.0),
        speed=0,
    )
    result = runner.execute_job(JobRecord(record_id="1"))
    assert result.status == "failed"
    assert result.steps[0].attempts == 2
    assert "perception_error" in result.steps[0].error


def test_resolver_contains_backend_perception_errors() -> None:
    class _BrokenBackend(DryRunBackend):
        def execute(self, op: str, **args: Any) -> dict[str, Any]:
            if op in {"ui_find", "screenshot"}:
                raise OSError("desktop unavailable")
            return super().execute(op, **args)

    class _BrokenOcr(OcrEngine):
        name = "broken"

        def recognize(self, png_bytes: bytes) -> OcrResult:
            raise RuntimeError("ocr crashed")

    class _BrokenVision(VisionEndpointClient):
        def __init__(self) -> None:
            super().__init__(VisionEndpointConfig(url="http://127.0.0.1:9/x"))

        def locate(self, png_bytes: bytes, description: str, **kwargs: Any) -> None:
            raise TimeoutError("vision down")

    backend = _BrokenBackend()
    resolver = GroundingResolver(ocr_engine=_BrokenOcr(), vision_client=_BrokenVision())
    assert resolver.resolve(backend, TargetSpec(name="Go", label="Go")) is None
    assert resolver.wait_for_target(
        backend, TargetSpec(name="Go", label="Go"), timeout_s=0.0
    ) is None
    controller = OfficeTaskRunner(
        backend,
        OfficeWorkflow.model_validate(
            {"id": "x", "steps": [{"id": "w", "kind": "wait", "seconds": 0}]}
        ),
        resolver=resolver,
        speed=0,
    )._controller
    result = controller.click_target(backend, TargetSpec(name="Go"))
    assert result.ok is False
    assert "target could not be resolved" in result.error


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def test_cli_run_job_dry_run_and_interlock(tmp_path: Path) -> None:
    workflow_path = tmp_path / "workflow.json"
    workflow_path.write_text(json.dumps(_workflow_payload()), encoding="utf-8")
    jobs_path = _csv(tmp_path)
    report_path = tmp_path / "report.json"

    cli = CliRunner()
    refused = cli.invoke(
        app,
        [
            "run-job",
            "--workflow",
            str(workflow_path),
            "--jobs",
            str(jobs_path),
            "--live",
        ],
    )
    assert refused.exit_code == 2
    assert "Refusing to drive a live host" in refused.output

    ok = cli.invoke(
        app,
        [
            "run-job",
            "--workflow",
            str(workflow_path),
            "--jobs",
            str(jobs_path),
            "--speed",
            "0",
            "--limit",
            "1",
            "--out",
            str(report_path),
        ],
    )
    assert ok.exit_code == 0, ok.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["dry_run"] is True
    assert report["processed"] == 1
    assert report["succeeded"] == 1

    fail_jobs = _csv(tmp_path, "missing.csv", "id\nX\n")
    failed = cli.invoke(
        app,
        [
            "run-job",
            "--workflow",
            str(workflow_path),
            "--jobs",
            str(fail_jobs),
            "--speed",
            "0",
        ],
    )
    assert failed.exit_code == 1


def test_job_batch_from_records_helper() -> None:
    batch = job_batch_from_records([{"id": "A", "n": 1}, {"n": 2}], source="inline")
    assert batch.fmt == "memory"
    assert [r.record_id for r in batch] == ["A", "job-2"]
    assert batch.columns == ("id", "n")
    with pytest.raises(JobInputError, match="mapping"):
        job_batch_from_records([["not", "mapping"]])  # type: ignore[list-item]


def test_dismiss_popup_uses_full_ocr_text_hwnd_and_exact_match() -> None:
    from mimichost.perception import BoundingBox, OcrLine, ScreenFinding

    workflow = OfficeWorkflow.model_validate(
        {
            "id": "popup-hardening",
            "steps": [{"id": "w", "kind": "wait", "seconds": 0.0}],
        }
    )

    class _HandleBackend(_MockBackend):
        def __init__(self, handle: int) -> None:
            super().__init__()
            self.handle = handle

        def execute(self, op: str, **args: Any) -> dict[str, Any]:
            if op == "active_window":
                return {
                    "window": {
                        "handle": self.handle,
                        "process": self.window,
                        "title": "Prompt",
                        "focused": True,
                    }
                }
            return super().execute(op, **args)

    # Dangerous text in ocr_result blocks dismissal even if finding.text only has button pair.
    danger_result = TransitionResult(
        ok=False,
        status="unexpected_dialog",
        findings=(ScreenFinding(kind="dialog", label="dialog buttons (ok/cancel)", text="ok / cancel"),),
        ocr_result=OcrResult(
            lines=(
                OcrLine(
                    text="Delete all invoices permanently?",
                    bbox=BoundingBox(0, 0, 200, 20),
                ),
                OcrLine(
                    text="OK Cancel",
                    bbox=BoundingBox(0, 30, 120, 20),
                ),
            ),
        ),
        message="dialog",
    )
    danger_backend = _HandleBackend(handle=1234)
    danger_runner = OfficeTaskRunner(
        danger_backend,
        workflow,
        resolver=_FakeResolver(),
        state_verifier=_FakeVerifier([danger_result]),
        popup=PopupPolicy(safe_buttons=("OK",), settle_s=0.0),
        speed=0,
    )
    assert danger_runner._dismiss_popup(danger_backend, danger_result, 0.0) is False
    assert not any(entry["op"] == "ui_invoke" for entry in danger_backend.log)

    # Safe dialog scopes ui_invoke by active window handle and sets exact_name=True.
    safe_result = TransitionResult(
        ok=False,
        status="unexpected_dialog",
        findings=(ScreenFinding(kind="dialog", label="Update available", text="Click OK to continue"),),
        message="dialog",
    )
    safe_backend = _HandleBackend(handle=9876)
    safe_runner = OfficeTaskRunner(
        safe_backend,
        workflow,
        resolver=_FakeResolver(),
        state_verifier=_FakeVerifier([safe_result]),
        popup=PopupPolicy(safe_buttons=("OK",), settle_s=0.0),
        speed=0,
    )
    assert safe_runner._dismiss_popup(safe_backend, safe_result, 0.0) is True
    invokes = [entry for entry in safe_backend.log if entry["op"] == "ui_invoke"]
    assert len(invokes) == 1
    assert invokes[0]["hwnd"] == 9876
    assert invokes[0]["exact_name"] is True

    # Fallback OCR/resolver must not click substring control like "Book" for "OK".
    class _NoInvokeBackend(_HandleBackend):
        def execute(self, op: str, **args: Any) -> dict[str, Any]:
            if op == "ui_invoke":
                return {"invoked": False, "method": "none"}
            return super().execute(op, **args)

    class _SubstringResolver(_FakeResolver):
        def resolve(self, backend: object, target: TargetSpec, *, screen: dict[str, int] | None = None) -> GroundedTarget | None:
            hit = super().resolve(backend, target, screen=screen)
            assert hit is not None
            return GroundedTarget(
                source="uia",
                element=hit.element,
                screen=hit.screen,
                normalised_center=hit.normalised_center,
                width_px=hit.width_px,
                height_px=hit.height_px,
                matched_text="Book",
            )

    sub_backend = _NoInvokeBackend(handle=5555)
    sub_runner = OfficeTaskRunner(
        sub_backend,
        workflow,
        resolver=_SubstringResolver(),
        state_verifier=_FakeVerifier([safe_result]),
        popup=PopupPolicy(safe_buttons=("OK",), settle_s=0.0),
        speed=0,
    )
    assert sub_runner._dismiss_popup(sub_backend, safe_result, 0.0) is False
    assert not any(entry["op"] == "button" for entry in sub_backend.log)


def test_office_hotkey_and_emit_key_events_release_held_keys_on_abort(tmp_path: Path) -> None:
    from mimichost.kinematics import KeyEvent

    class _FailSecondKeyBackend(_MockBackend):
        def execute(self, op: str, **args: Any) -> dict[str, Any]:
            if op == "key" and args.get("key") == "s" and args.get("down") is True:
                raise AgentError("key rejected")
            return super().execute(op, **args)

    wf = OfficeWorkflow.model_validate(
        {"id": "hk", "steps": [{"id": "s1", "kind": "hotkey", "keys": ["ctrl", "shift", "s"]}]}
    )
    backend = _FailSecondKeyBackend()
    runner = OfficeTaskRunner(backend, wf, speed=0)
    res = runner.execute_job(JobRecord(record_id="1"))
    assert res.status == "failed"
    key_ops = [(e["key"], e["down"]) for e in backend.log if e["op"] == "key"]
    assert key_ops == [
        ("ctrl", True),
        ("shift", True),
        ("shift", False),
        ("ctrl", False),
    ]

    # Kill-switch during _emit_key_events releases held modifier key.
    flag = tmp_path / "STOP"

    class _KillOnFirstKeyBackend(_MockBackend):
        def execute(self, op: str, **args: Any) -> dict[str, Any]:
            result = super().execute(op, **args)
            if op == "key" and args.get("key") == "ctrl" and args.get("down") is True:
                flag.write_text("stop")
            return result

    kill_backend = _KillOnFirstKeyBackend()
    kill_runner = OfficeTaskRunner(
        kill_backend,
        wf,
        policy=SafetyPolicy(kill_switch=flag),
        pace=PaceConfig(enabled=True),
        speed=0,
    )
    events = [
        KeyEvent(t_ms=0.0, key="ctrl", is_down=True),
        KeyEvent(t_ms=10.0, key="a", is_down=True),
        KeyEvent(t_ms=20.0, key="a", is_down=False),
        KeyEvent(t_ms=30.0, key="ctrl", is_down=False),
    ]
    with pytest.raises(KeyboardInterrupt):
        kill_runner._emit_key_events(kill_backend, events)
    assert [(e["key"], e["down"]) for e in kill_backend.log if e["op"] == "key"] == [
        ("ctrl", True),
        ("ctrl", False),
    ]


def test_load_xlsx_enforces_decompression_limits_and_streams_limit(tmp_path: Path) -> None:
    from mimichost.office.jobs import _load_xlsx

    path = tmp_path / "tickets.xlsx"
    _write_xlsx(path)

    # Declared per-entry cap rejects oversized worksheet before full parsing.
    with pytest.raises(JobInputError, match="exceeds"):
        _load_xlsx(path, sheet=None, limit=None, max_entry_bytes=64, max_total_bytes=1024)

    # Cumulative cap across entries rejects archive even when each entry fits.
    with pytest.raises(JobInputError, match="cumulative"):
        _load_xlsx(path, sheet=None, limit=None, max_entry_bytes=4096, max_total_bytes=300)

    # Streaming with limit=1 stops before trailing malformed XML row is parsed.
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel_ns = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    stream_path = tmp_path / "stream.xlsx"
    with zipfile.ZipFile(stream_path, "w") as zf:
        zf.writestr(
            "xl/workbook.xml",
            f'<?xml version="1.0"?><workbook {ns} {rel_ns}><sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            f'<?xml version="1.0"?><worksheet {ns}><sheetData>'
            '<row r="1"><c r="A1" t="inlineStr"><is><t>id</t></is></c></row>'
            '<row r="2"><c r="A2" t="inlineStr"><is><t>R-1</t></is></c></row>'
            '<row r="3"><c r="A3" t="inlineStr"><is><t>' + ("X" * 40000) + '</t></is></row>'
            '<broken-xml-never-reached',
        )
    # limit=1 stops after header + R-1 without parsing trailing malformed XML.
    one = load_jobs(stream_path, limit=1)
    assert [r.record_id for r in one] == ["R-1"]
    zero = load_jobs(stream_path, limit=0)
    assert zero.columns == ("id",)
    assert len(zero) == 0

    # Actual decompressed cap catches an entry whose declared size passes check_declared.
    spoof_path = tmp_path / "spoof.xlsx"
    with zipfile.ZipFile(spoof_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "xl/workbook.xml",
            f'<?xml version="1.0"?><workbook {ns} {rel_ns}><sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        payload = (
            f'<?xml version="1.0"?><worksheet {ns}><sheetData>'
            '<row r="1"><c r="A1" t="inlineStr"><is><t>id</t></is></c></row>'
            '<row r="2"><c r="A2" t="inlineStr"><is><t>' + ("A" * 5000) + "</t></is></c></row>"
            "</sheetData></worksheet>"
        ).encode("utf-8")
        zf.writestr("xl/worksheets/sheet1.xml", payload)

    import unittest.mock

    from mimichost.office.jobs import _XlsxByteBudget

    with (
        unittest.mock.patch.object(_XlsxByteBudget, "check_declared", return_value=None),
        pytest.raises(JobInputError, match="per-entry decompression limit"),
    ):
        _load_xlsx(spoof_path, sheet=None, limit=None, max_entry_bytes=1024, max_total_bytes=4096)


