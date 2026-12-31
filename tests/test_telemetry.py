"""Telemetry ingestion, storage and scoring."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from mimichost.models import Channel, TelemetryEvent
from mimichost.persona.generator import PersonaFactory
from mimichost.telemetry import (
    parse_csv,
    parse_jsonl,
    plan_to_telemetry,
    score_plans,
    score_telemetry,
    verdict,
)
from mimichost.telemetry.normalize import normalise_record

duckdb = pytest.importorskip("duckdb")


def _sysmon_record(**overrides):
    record = {
        "EventID": 1,
        "Channel": "Microsoft-Windows-Sysmon/Operational",
        "UtcTime": "2026-03-04T10:15:30.1234567Z",
        "Computer": "WS-0001",
        "User": "CORP\\alice",
        "Image": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "ParentImage": r"C:\Windows\explorer.exe",
        "CommandLine": r'"chrome.exe" --profile-directory=Default',
        "ProcessId": "0x1A2B",
        "ParentProcessId": "4712",
    }
    record.update(overrides)
    return record


class TestNormalisation:
    def test_sysmon_process_creation(self) -> None:
        ev = normalise_record(_sysmon_record())
        assert ev.channel is Channel.SYSMON
        assert ev.event_id == 1
        assert ev.process_name == "chrome.exe"
        assert ev.parent_name == "explorer.exe"
        assert ev.process_id == 0x1A2B
        assert ev.host == "WS-0001"

    def test_security_channel(self) -> None:
        ev = normalise_record(
            {
                "EventID": 4688,
                "Channel": "Security",
                "TimeCreated": "2026-03-04 10:15:30",
                "NewProcessName": r"C:\Windows\System32\notepad.exe",
                "ParentProcessName": r"C:\Windows\explorer.exe",
            }
        )
        assert ev.channel is Channel.SECURITY
        assert ev.process_name == "notepad.exe"

    def test_hex_process_id(self) -> None:
        ev = normalise_record(_sysmon_record(ProcessId="0x0ABC"))
        assert ev.process_id == 0x0ABC

    def test_missing_fields_are_tolerated(self) -> None:
        ev = normalise_record({"EventID": "3"})
        assert ev.event_id == 3
        assert ev.image == ""

    def test_time_parsing_variants(self) -> None:
        assert normalise_record({"UtcTime": "2026-03-04T10:00:00Z"}).ts.year == 2026
        assert normalise_record({"UtcTime": "2026-03-04 10:00:00"}).ts.hour == 10

    def test_parse_time_seven_digit_iso_fractional_seconds(self) -> None:
        from mimichost.telemetry.normalize import _parse_time

        parsed_utc = _parse_time("2026-03-04T10:15:30.1234567Z")
        assert parsed_utc == datetime(2026, 3, 4, 10, 15, 30, 123456, tzinfo=timezone.utc)
        assert parsed_utc.tzinfo is timezone.utc

        parsed_naive = _parse_time("2026-03-04T10:15:30.1234567")
        assert parsed_naive == datetime(2026, 3, 4, 10, 15, 30, 123456, tzinfo=timezone.utc)
        assert parsed_naive.tzinfo is timezone.utc

        parsed_offset = _parse_time("2026-03-04T10:15:30.123456789+05:30")
        assert parsed_offset == datetime(
            2026, 3, 4, 10, 15, 30, 123456, tzinfo=timezone(timedelta(hours=5, minutes=30))
        )

        with pytest.raises(ValueError, match="unparseable timestamp"):
            _parse_time("2026-03-04T10:15:30.1234567bad")

    @pytest.mark.parametrize("bad_ts", ["not-a-timestamp", "", True, float("inf"), float("nan"), 1e30])
    def test_unparseable_timestamp_raises(self, bad_ts: object) -> None:
        from mimichost.telemetry.normalize import _parse_time

        with pytest.raises(ValueError, match="unparseable timestamp"):
            _parse_time(bad_ts)

    def test_sysmon_events_without_parent_pid_do_not_copy_process_id(self) -> None:
        for event_id in (3, 11, 13):
            ev = normalise_record(
                {
                    "EventID": event_id,
                    "Channel": "Microsoft-Windows-Sysmon/Operational",
                    "UtcTime": "2026-03-04T10:15:30Z",
                    "ProcessId": "4242",
                }
            )
            assert ev.process_id == 4242
            assert ev.parent_process_id is None

    def test_security_4688_maps_creator_process_id_to_parent(self) -> None:
        ev = normalise_record(
            {
                "EventID": 4688,
                "Channel": "Security",
                "TimeCreated": "2026-03-04 10:15:30",
                "NewProcessId": "0x200",
                "ProcessId": "0x100",
                "NewProcessName": r"C:\Windows\System32\notepad.exe",
                "ParentProcessName": r"C:\Windows\explorer.exe",
            }
        )
        assert ev.process_id == 0x200
        assert ev.parent_process_id == 0x100


class TestReaders:
    def test_jsonl_roundtrip(self, tmp_path: Path) -> None:
        path = tmp_path / "events.jsonl"
        rows = [_sysmon_record(ProcessId=str(i)) for i in range(5)]
        path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        events = parse_jsonl(path)
        assert len(events) == 5
        assert events == sorted(events, key=lambda e: e.ts)

    def test_csv_payload_is_flattened(self, tmp_path: Path) -> None:
        path = tmp_path / "events.csv"
        path.write_text(
            "TimeCreated,Channel,EventId,Computer,Payload\n"
            '2026-03-04 10:00:00,Security,4688,WS-01,"NewProcessName: C:\\Windows\\notepad.exe; ParentProcessName: C:\\Windows\\explorer.exe"\n',
            encoding="utf-8",
        )
        events = parse_csv(path)
        assert len(events) == 1
        assert events[0].process_name == "notepad.exe"

    def test_malformed_jsonl_lines_are_skipped(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.jsonl"
        path.write_text('{"EventID": 1}\nnot json\n{"EventID": 2}\n', encoding="utf-8")
        assert len(parse_jsonl(path)) == 2


class TestStore:
    def test_insert_and_summary(self) -> None:
        from mimichost.telemetry.store import TelemetryStore

        events = [
            TelemetryEvent(
                ts=datetime(2026, 3, 4, 10, i, tzinfo=timezone.utc),
                channel=Channel.SYSMON,
                event_id=1,
                image=r"C:\Windows\explorer.exe",
            )
            for i in range(10)
        ]
        with TelemetryStore(":memory:") as store:
            assert store.insert(events) == 10
            assert store.count() == 10
            summary = store.summary()
            assert summary[0][2] == 10
            gaps = store.inter_event_seconds(channel=Channel.SYSMON, event_ids=[1])
            assert len(gaps) == 9
            assert all(g == pytest.approx(60.0) for g in gaps)

    def test_empty_insert(self) -> None:
        from mimichost.telemetry.store import TelemetryStore

        with TelemetryStore(":memory:") as store:
            assert store.insert([]) == 0
            assert store.count() == 0


class TestScoring:
    def test_plan_projection_produces_process_events(self) -> None:
        from mimichost.runner import SimulationRunner

        persona = PersonaFactory(seed=3).create(persona_id="P-T", display_name="Tele Test")
        plan = SimulationRunner(persona, seed=1).run(day=date(2026, 3, 4), duration_s=1800)
        events = plan_to_telemetry(plan, persona)
        assert events
        assert all(e.channel is Channel.SYSMON for e in events)
        assert any(e.event_id == 1 for e in events)
        assert all(e.parent_name == "explorer.exe" for e in events if e.event_id == 1)
        assert events == sorted(events, key=lambda e: e.ts)

    def test_two_runs_score_high(self) -> None:
        from mimichost.runner import SimulationRunner

        persona = PersonaFactory(seed=3).create(persona_id="P-T", display_name="Tele Test")
        a = SimulationRunner(persona, seed=1).run(day=date(2026, 3, 4), duration_s=3600)
        b = SimulationRunner(persona, seed=2).run(day=date(2026, 3, 4), duration_s=3600)
        report = score_plans(a, b)
        assert report.comparisons
        assert report.turing_score > 60
        assert verdict(report.turing_score)

    def test_telemetry_scoring(self) -> None:
        from mimichost.runner import SimulationRunner

        persona = PersonaFactory(seed=3).create(persona_id="P-T", display_name="Tele Test")
        a = SimulationRunner(persona, seed=1).run(day=date(2026, 3, 4), duration_s=7200)
        b = SimulationRunner(persona, seed=2).run(day=date(2026, 3, 4), duration_s=7200)
        report = score_telemetry(plan_to_telemetry(a, persona), plan_to_telemetry(b, persona),
                                 run_id="x", baseline_source="test")
        assert report.turing_score >= 0

    def test_report_serialises(self) -> None:
        from mimichost.runner import SimulationRunner

        persona = PersonaFactory(seed=3).create(persona_id="P-T", display_name="Tele Test")
        a = SimulationRunner(persona, seed=1).run(day=date(2026, 3, 4), duration_s=1800)
        report = score_plans(a, a)
        payload = json.loads(report.model_dump_json())
        assert payload["turing_score"] == pytest.approx(100.0, abs=5)
