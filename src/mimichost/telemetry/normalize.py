"""Normalise heterogeneous Windows event-log records onto ``TelemetryEvent``.

Three ingestion paths are supported:

* ``python-evtx`` for raw ``.evtx`` files (Windows or Linux with the package);
* EvtxECmd-style CSV exports, which is the practical path on an analyst
  workstation because it flattens the XML for you;
* newline-delimited JSON, which is what the collector agent emits.

Field names differ between Sysmon, Security and PowerShell channels, so the
mapping happens here and nowhere else.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from mimichost.models import Channel, TelemetryEvent

__all__ = [
    "SysmonFields",
    "collect_from_jsonl",
    "normalise_record",
    "parse_csv",
    "parse_evtx",
    "parse_jsonl",
]

_TIME_KEYS = ("TimeCreated", "UtcTime", "@timestamp", "timestamp", "time", "EventTime")
# Python 3.10 strptime("%f") and fromisoformat() accept at most 6 fractional digits;
# Windows/Sysmon timestamps emit 7 (100ns ticks).
_ISO_FRACTION_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}\.\d{6})\d+((?:Z|[+-]\d{2}:?\d{2})?)$"
)


class SysmonFields:
    IMAGE = "Image"
    PARENT_IMAGE = "ParentImage"
    COMMAND_LINE = "CommandLine"
    PARENT_COMMAND_LINE = "ParentCommandLine"
    PROCESS_ID = "ProcessId"
    PARENT_PROCESS_ID = "ParentProcessId"
    USER = "User"
    TARGET_FILENAME = "TargetFilename"
    TARGET_OBJECT = "TargetObject"
    DEST_IP = "DestinationIp"
    DEST_HOST = "DestinationHostname"
    DEST_PORT = "DestinationPort"


#: Event IDs that carry a process-creation record, by channel.
_PROCESS_EVENTS = {
    Channel.SYSMON: {1, 5},
    Channel.SECURITY: {4688},
    Channel.POWERSHELL: {4103, 4104},
}

_NETWORK_EVENTS = {Channel.SYSMON: {3, 22}}
_FILE_EVENTS = {Channel.SYSMON: {11}}
_REGISTRY_EVENTS = {Channel.SYSMON: {12, 13, 14}}


def _first(record: dict[str, Any], keys: Iterable[str], default: Any = "") -> Any:
    for k in keys:
        if k in record and record[k] not in (None, ""):
            return record[k]
    return default


def _parse_time(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, bool):
        raise ValueError(f"unparseable timestamp: {value!r}")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f"unparseable timestamp: {value!r}")
        try:
            # Heuristic: Windows FILETIME (100ns since 1601) vs Unix epoch.
            if value > 1e17:
                return datetime(1601, 1, 1, tzinfo=timezone.utc) + timedelta(
                    microseconds=value / 10
                )
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError) as exc:
            raise ValueError(f"unparseable timestamp: {value!r}") from exc
    if value is None:
        raise ValueError("unparseable timestamp: None")
    text = str(value).strip()
    if not text:
        raise ValueError(f"unparseable timestamp: {value!r}")
    text = _ISO_FRACTION_RE.sub(r"\1\2", text)
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%m/%d/%Y %H:%M:%S.%f",
        "%m/%d/%Y %H:%M:%S",
    ):
        try:
            dt = datetime.strptime(text.replace("Z", "+0000"), fmt)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise ValueError(f"unparseable timestamp: {value!r}") from exc


def _channel_of(record: dict[str, Any]) -> Channel:
    raw = str(_first(record, ("Channel", "channel", "Source", "Provider"), "sysmon")).lower()
    if "sysmon" in raw:
        return Channel.SYSMON
    if "security" in raw:
        return Channel.SECURITY
    if "powershell" in raw:
        return Channel.POWERSHELL
    if "shell" in raw or "explorer" in raw:
        return Channel.SHELL
    return Channel.SYSMON


def _channel_field_map(channel: Channel, event_id: int) -> dict[str, tuple[str, ...]]:
    """Return channel- and event-scoped field precedence lists."""
    if channel is Channel.SYSMON:
        return {
            "image": (SysmonFields.IMAGE, "image"),
            "parent_image": (SysmonFields.PARENT_IMAGE, "parent_image"),
            "user": (SysmonFields.USER, "user"),
            "process_id": (SysmonFields.PROCESS_ID,),
            "parent_process_id": (SysmonFields.PARENT_PROCESS_ID,),
        }
    if channel is Channel.SECURITY:
        if event_id == 4688:
            # In Security Event 4688, ProcessId is the creator (parent) PID and
            # NewProcessId is the newly created process PID.
            return {
                "image": ("NewProcessName", "ProcessName", "image"),
                "parent_image": ("ParentProcessName", "parent_image"),
                "user": ("SubjectUserName", SysmonFields.USER, "user"),
                "process_id": ("NewProcessId",),
                "parent_process_id": (SysmonFields.PARENT_PROCESS_ID, SysmonFields.PROCESS_ID),
            }
        return {
            "image": ("NewProcessName", "ProcessName", "image"),
            "parent_image": ("ParentProcessName", "parent_image"),
            "user": ("SubjectUserName", SysmonFields.USER, "user"),
            "process_id": ("NewProcessId", SysmonFields.PROCESS_ID),
            "parent_process_id": (SysmonFields.PARENT_PROCESS_ID,),
        }
    return {
        "image": (SysmonFields.IMAGE, "NewProcessName", "ProcessName", "image"),
        "parent_image": (SysmonFields.PARENT_IMAGE, "ParentProcessName", "parent_image"),
        "user": (SysmonFields.USER, "SubjectUserName", "user"),
        "process_id": (SysmonFields.PROCESS_ID, "NewProcessId"),
        "parent_process_id": (SysmonFields.PARENT_PROCESS_ID,),
    }


def normalise_record(record: dict[str, Any], channel: Channel | None = None) -> TelemetryEvent:
    """Map one raw record onto the canonical model."""
    channel = channel or _channel_of(record)
    try:
        event_id = int(_first(record, ("EventID", "EventId", "event_id", "Id"), 0))
    except (TypeError, ValueError):
        event_id = 0

    fields = _channel_field_map(channel, event_id)
    image = str(_first(record, fields["image"]))
    parent = str(_first(record, fields["parent_image"]))
    target = str(
        _first(
            record,
            (
                SysmonFields.TARGET_FILENAME,
                SysmonFields.TARGET_OBJECT,
                SysmonFields.DEST_HOST,
                SysmonFields.DEST_IP,
                "TargetUserName",
                "target",
            ),
        )
    )
    return TelemetryEvent(
        ts=_parse_time(_first(record, _TIME_KEYS, 0)),
        channel=channel,
        event_id=event_id,
        host=str(_first(record, ("Computer", "host", "Hostname"))),
        user=str(_first(record, fields["user"])),
        image=image,
        parent_image=parent,
        command_line=str(_first(record, (SysmonFields.COMMAND_LINE, "command_line"))),
        process_id=_maybe_int(_first(record, fields["process_id"])),
        parent_process_id=_maybe_int(_first(record, fields["parent_process_id"])),
        target=target,
        raw={k: _stringify(v) for k, v in record.items()},
    )


def _maybe_int(value: Any) -> int | None:
    try:
        return int(str(value), 16) if str(value).lower().startswith("0x") else int(value)
    except (TypeError, ValueError):
        return None


def _stringify(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #


def parse_jsonl(path: str | Path) -> list[TelemetryEvent]:
    out: list[TelemetryEvent] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and "Event" in rec and isinstance(rec["Event"], dict):
                rec = {**rec["Event"], **rec.get("EventData", {})}
            out.append(normalise_record(rec))
    out.sort(key=lambda e: e.ts)
    return out


def parse_csv(path: str | Path) -> list[TelemetryEvent]:
    """Read an EvtxECmd-style flat CSV export."""
    out: list[TelemetryEvent] = []
    with Path(path).open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            # EvtxECmd puts the interesting payload in a big JSON-ish column.
            payload = row.get("Payload") or row.get("PayloadData1") or ""
            merged: dict[str, Any] = dict(row)
            for extra in (payload, row.get("PayloadData2", ""), row.get("PayloadData3", "")):
                if isinstance(extra, str) and ":" in extra:
                    for part in re.split(r"[;\n]", extra):
                        if ":" in part:
                            k, _, v = part.partition(":")
                            merged.setdefault(k.strip(), v.strip())
            out.append(normalise_record(merged))
    out.sort(key=lambda e: e.ts)
    return out


def parse_evtx(path: str | Path) -> list[TelemetryEvent]:
    """Parse a raw ``.evtx`` file via ``python-evtx``."""
    try:
        from Evtx.Evtx import Evtx
        from Evtx.Views import evtx_file_xml_view
    except ImportError as exc:  # pragma: no cover - platform dependent
        raise RuntimeError(
            "python-evtx is required for raw .evtx parsing; "
            "install mimichost[windows] or export to CSV with EvtxECmd."
        ) from exc

    from xml.etree import ElementTree as ET

    ns = "{http://schemas.microsoft.com/win/2004/08/events/event}"
    out: list[TelemetryEvent] = []
    with Evtx(str(path)) as log:
        for xml, _ in evtx_file_xml_view(log):
            root = ET.fromstring(xml)
            system = root.find(f"{ns}System")
            event_data = root.find(f"{ns}EventData")
            rec: dict[str, Any] = {}
            if system is not None:
                rec["EventID"] = _text(system.find(f"{ns}EventID"))
                rec["Channel"] = _text(system.find(f"{ns}Channel"))
                rec["Computer"] = _text(system.find(f"{ns}Computer"))
                time_el = system.find(f"{ns}TimeCreated")
                if time_el is not None:
                    rec["UtcTime"] = time_el.attrib.get("SystemTime", "")
                provider = system.find(f"{ns}Provider")
                if provider is not None:
                    rec["Provider"] = provider.attrib.get("Name", "")
            if event_data is not None:
                for item in event_data:
                    rec[item.attrib.get("Name", "")] = _text(item)
            out.append(normalise_record(rec))
    out.sort(key=lambda e: e.ts)
    return out


def _text(el: Any) -> str:
    return "" if el is None or el.text is None else el.text


def collect_from_jsonl(path: str | Path) -> list[TelemetryEvent]:
    return parse_jsonl(path)
