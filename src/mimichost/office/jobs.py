"""Structured job inputs for closed-loop office execution.

Office work arrives as rows, not as synthetic prose.  This module normalises
CSV/TSV exports, JSON/JSONL ticket queues, Excel workbooks (``.xlsx`` read with
the standard library), and directories of ``.eml`` messages into
:class:`JobRecord` objects whose fields feed workflow templates.
"""

from __future__ import annotations

import csv
import email
import json
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "JobBatch",
    "JobInputError",
    "JobRecord",
    "TemplateRenderError",
    "job_batch_from_records",
    "load_jobs",
    "render_template",
]

_PLACEHOLDER_RE = re.compile(
    r"\{\{\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*\}\}|\{([A-Za-z_][A-Za-z0-9_.-]*)\}"
)


class JobInputError(ValueError):
    """Raised when a job input file cannot be parsed."""


class TemplateRenderError(ValueError):
    """Raised when a template references a field missing from the record."""


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def render_template(template: str, fields: Mapping[str, str], *, strict: bool = True) -> str:
    """Single-pass ``{field}`` / ``{{field}}`` substitution from job fields."""

    def replace(match: re.Match[str]) -> str:
        key = match.group(1) or match.group(2)
        if key in fields:
            return fields[key]
        if strict:
            raise TemplateRenderError(f"missing job field {key!r} in template")
        return match.group(0)

    return _PLACEHOLDER_RE.sub(replace, template)


@dataclass(frozen=True, slots=True)
class JobRecord:
    """One office work item with string fields keyed by column name."""

    record_id: str
    fields: Mapping[str, str] = field(default_factory=dict)
    source: str = ""

    def get(self, key: str, default: str = "") -> str:
        return self.fields.get(key, default)

    def __getitem__(self, key: str) -> str:
        return self.fields[key]

    def render(self, template: str, *, strict: bool = True) -> str:
        return render_template(template, self.fields, strict=strict)

    def to_dict(self) -> dict[str, str]:
        return dict(self.fields)


@dataclass(frozen=True, slots=True)
class JobBatch:
    """Parsed job records plus provenance metadata."""

    records: tuple[JobRecord, ...]
    source: str = ""
    fmt: str = "memory"
    columns: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.records)

    def __iter__(self) -> Iterable[JobRecord]:
        return iter(self.records)


def _dedupe_id(raw: str, index: int, seen: dict[str, int], prefix: str) -> str:
    base = raw.strip() or f"{prefix}-{index}"
    count = seen.get(base, 0) + 1
    seen[base] = count
    return base if count == 1 else f"{base}-{count}"


def _record_from_mapping(
    mapping: Mapping[str, Any],
    *,
    index: int,
    source: str,
    seen: dict[str, int],
    prefix: str,
) -> JobRecord:
    fields = {str(k): _stringify(v) for k, v in mapping.items()}
    explicit = fields.get("id") or fields.get("job_id") or fields.get("record_id")
    record_id = _dedupe_id(explicit or "", index, seen, prefix)
    return JobRecord(record_id=record_id, fields=fields, source=source)


def _load_delimited(path: Path, delimiter: str, limit: int | None) -> JobBatch:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            if reader.fieldnames is None:
                raise JobInputError(f"{path}: missing header row")
            columns = tuple(str(c) for c in reader.fieldnames)
            records: list[JobRecord] = []
            seen: dict[str, int] = {}
            for row in reader:
                if row is None or all((v or "").strip() == "" for v in row.values()):
                    continue
                if limit is not None and len(records) >= limit:
                    break
                mapping = {str(k): (v if v is not None else "") for k, v in row.items() if k is not None}
                records.append(
                    _record_from_mapping(
                        mapping,
                        index=len(records) + 1,
                        source=str(path),
                        seen=seen,
                        prefix="row",
                    )
                )
    except OSError as exc:
        raise JobInputError(f"cannot read {path}: {exc}") from exc
    return JobBatch(records=tuple(records), source=str(path), fmt=path.suffix.lower().lstrip("."), columns=columns)


def _load_json(path: Path, *, jsonl: bool, limit: int | None) -> JobBatch:
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise JobInputError(f"cannot read {path}: {exc}") from exc

    items: list[Any]
    if jsonl:
        items = []
        for line_no, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise JobInputError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    else:
        try:
            payload = json.loads(raw) if raw.strip() else []
        except json.JSONDecodeError as exc:
            raise JobInputError(f"{path}: invalid JSON: {exc}") from exc
        if isinstance(payload, dict):
            for key in ("jobs", "records", "items"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
            else:
                payload = [payload]
        if not isinstance(payload, list):
            raise JobInputError(f"{path}: expected a JSON list or object")
        items = payload

    records: list[JobRecord] = []
    seen: dict[str, int] = {}
    columns: list[str] = []
    for item in items:
        if limit is not None and len(records) >= limit:
            break
        if not isinstance(item, Mapping):
            raise JobInputError(f"{path}: each job must be a JSON object")
        for key in item:
            if str(key) not in columns:
                columns.append(str(key))
        records.append(
            _record_from_mapping(
                item,
                index=len(records) + 1,
                source=str(path),
                seen=seen,
                prefix="job",
            )
        )
    fmt = "jsonl" if jsonl else "json"
    return JobBatch(records=tuple(records), source=str(path), fmt=fmt, columns=tuple(columns))


_XLSX_MAX_ENTRY_BYTES = 16 * 1024 * 1024
_XLSX_MAX_TOTAL_BYTES = 64 * 1024 * 1024
_XLSX_CHUNK_BYTES = 64 * 1024


@dataclass(slots=True)
class _XlsxByteBudget:
    max_entry_bytes: int = _XLSX_MAX_ENTRY_BYTES
    max_total_bytes: int = _XLSX_MAX_TOTAL_BYTES
    total_bytes: int = 0

    def check_declared(self, name: str, declared_size: int) -> None:
        if declared_size < 0 or declared_size > self.max_entry_bytes:
            raise JobInputError(
                f"xlsx entry {name!r} declared size {declared_size} exceeds "
                f"limit {self.max_entry_bytes} bytes"
            )
        if self.total_bytes + declared_size > self.max_total_bytes:
            raise JobInputError(
                f"xlsx archive decompressed size exceeds cumulative limit "
                f"{self.max_total_bytes} bytes at {name!r}"
            )

    def consume(self, name: str, entry_bytes: int, chunk_len: int) -> None:
        self.total_bytes += chunk_len
        if entry_bytes > self.max_entry_bytes:
            raise JobInputError(
                f"xlsx entry {name!r} exceeds per-entry decompression limit "
                f"of {self.max_entry_bytes} bytes"
            )
        if self.total_bytes > self.max_total_bytes:
            raise JobInputError(
                f"xlsx archive exceeds cumulative decompression limit "
                f"of {self.max_total_bytes} bytes at {name!r}"
            )


class _BoundedZipStream:
    """File-like wrapper enforcing per-entry and cumulative byte limits."""

    def __init__(self, zf: zipfile.ZipFile, name: str, budget: _XlsxByteBudget) -> None:
        self._name = name
        self._budget = budget
        self._entry_bytes = 0
        info = zf.getinfo(name)
        budget.check_declared(name, info.file_size)
        self._stream = zf.open(info, "r")

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunks: list[bytes] = []
            while True:
                chunk = self._stream.read(_XLSX_CHUNK_BYTES)
                if not chunk:
                    break
                self._entry_bytes += len(chunk)
                self._budget.consume(self._name, self._entry_bytes, len(chunk))
                chunks.append(chunk)
            return b"".join(chunks)
        chunk = self._stream.read(size)
        if chunk:
            self._entry_bytes += len(chunk)
            self._budget.consume(self._name, self._entry_bytes, len(chunk))
        return chunk

    def close(self) -> None:
        self._stream.close()

    def __enter__(self) -> _BoundedZipStream:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _read_xlsx_entry(zf: zipfile.ZipFile, name: str, budget: _XlsxByteBudget) -> bytes:
    with _BoundedZipStream(zf, name, budget) as stream:
        return stream.read()


def _localname(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _column_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha()).upper()
    if not letters:
        return 0
    index = 0
    for ch in letters:
        index = index * 26 + (ord(ch) - ord("A") + 1)
    return index - 1


def _xml_text(element: ET.Element) -> str:
    return "".join(node.text or "" for node in element.iter() if _localname(node.tag) == "t")


def _xlsx_shared_strings(
    zf: zipfile.ZipFile,
    budget: _XlsxByteBudget | None = None,
) -> list[str]:
    active_budget = budget if budget is not None else _XlsxByteBudget()
    try:
        stream = _BoundedZipStream(zf, "xl/sharedStrings.xml", active_budget)
    except KeyError:
        return []
    strings: list[str] = []
    root: ET.Element | None = None
    try:
        with stream:
            for event, elem in ET.iterparse(stream, events=("start", "end")):
                if root is None and event == "start":
                    root = elem
                elif event == "end" and _localname(elem.tag) == "si":
                    strings.append(_xml_text(elem))
                    elem.clear()
                    if root is not None:
                        root.clear()
    except (ET.ParseError, zlib.error, zipfile.BadZipFile) as exc:
        raise JobInputError(f"invalid xlsx shared strings: {exc}") from exc
    return strings


def _xlsx_sheet_path(
    zf: zipfile.ZipFile,
    sheet: str | None,
    budget: _XlsxByteBudget | None = None,
) -> str:
    active_budget = budget if budget is not None else _XlsxByteBudget()
    names = set(zf.namelist())
    try:
        workbook = ET.fromstring(_read_xlsx_entry(zf, "xl/workbook.xml", active_budget))
        rels = ET.fromstring(_read_xlsx_entry(zf, "xl/_rels/workbook.xml.rels", active_budget))
    except (KeyError, ET.ParseError, zlib.error, zipfile.BadZipFile) as exc:
        raise JobInputError(f"invalid xlsx workbook: {exc}") from exc

    rel_targets: dict[str, str] = {}
    for rel in rels:
        if _localname(rel.tag) == "Relationship":
            rel_id = rel.attrib.get("Id", "")
            target = rel.attrib.get("Target", "")
            if rel_id and target:
                if target.startswith("/"):
                    rel_targets[rel_id] = target.lstrip("/")
                else:
                    rel_targets[rel_id] = posixpath.normpath(posixpath.join("xl", target))

    sheets = [node for node in workbook.iter() if _localname(node.tag) == "sheet"]
    if not sheets:
        raise JobInputError("xlsx workbook has no worksheets")
    chosen = sheets[0]
    if sheet is not None:
        for candidate in sheets:
            if candidate.attrib.get("name") == sheet:
                chosen = candidate
                break
        else:
            raise JobInputError(f"worksheet {sheet!r} not found in xlsx workbook")

    rel_id = ""
    for key, value in chosen.attrib.items():
        if _localname(key) == "id":
            rel_id = value
            break
    target = rel_targets.get(rel_id, "xl/worksheets/sheet1.xml")
    if target not in names and target.lstrip("/") not in names:
        # Fall back to the first worksheet part for non-standard writers.
        fallback = sorted(n for n in names if n.startswith("xl/worksheets/") and n.endswith(".xml"))
        if not fallback:
            raise JobInputError("xlsx workbook has no worksheet XML part")
        target = fallback[0]
    return target.lstrip("/")


def _parse_xlsx_row(row: ET.Element, shared: list[str]) -> list[str]:
    values: dict[int, str] = {}
    max_col = -1
    auto_col = 0
    for cell in (node for node in row if _localname(node.tag) == "c"):
        ref = cell.attrib.get("r", "")
        col = _column_index(ref) if ref else auto_col
        auto_col = col + 1
        max_col = max(max_col, col)
        cell_type = cell.attrib.get("t", "")
        value = ""
        if cell_type == "inlineStr":
            for child in cell:
                if _localname(child.tag) == "is":
                    value = _xml_text(child)
                    break
        else:
            for child in cell:
                if _localname(child.tag) == "v":
                    text = child.text or ""
                    if cell_type == "s":
                        try:
                            value = shared[int(text)]
                        except (ValueError, IndexError):
                            value = ""
                    elif cell_type == "b":
                        value = "true" if text.strip() == "1" else "false"
                    else:
                        value = text
                    break
        values[col] = value
    if max_col < 0:
        return []
    return [values.get(i, "") for i in range(max_col + 1)]


def _xlsx_rows(
    zf: zipfile.ZipFile,
    sheet_path: str,
    shared: list[str],
    *,
    budget: _XlsxByteBudget | None = None,
    max_rows: int | None = None,
) -> list[list[str]]:
    if max_rows is not None and max_rows <= 0:
        return []
    active_budget = budget if budget is not None else _XlsxByteBudget()
    try:
        stream = _BoundedZipStream(zf, sheet_path, active_budget)
    except KeyError as exc:
        raise JobInputError(f"invalid xlsx worksheet {sheet_path}: {exc}") from exc

    rows: list[list[str]] = []
    sheet_data: ET.Element | None = None
    try:
        with stream:
            for event, elem in ET.iterparse(stream, events=("start", "end")):
                if event == "start" and _localname(elem.tag) == "sheetData":
                    sheet_data = elem
                elif event == "end" and _localname(elem.tag) == "row":
                    row_values = _parse_xlsx_row(elem, shared)
                    elem.clear()
                    if sheet_data is not None:
                        sheet_data.clear()
                    if any(str(v).strip() for v in row_values):
                        rows.append(row_values)
                        if max_rows is not None and len(rows) >= max_rows:
                            break
    except (ET.ParseError, zlib.error, zipfile.BadZipFile) as exc:
        raise JobInputError(f"invalid xlsx worksheet {sheet_path}: {exc}") from exc
    return rows


def _load_xlsx(
    path: Path,
    *,
    sheet: str | None,
    limit: int | None,
    max_entry_bytes: int = _XLSX_MAX_ENTRY_BYTES,
    max_total_bytes: int = _XLSX_MAX_TOTAL_BYTES,
) -> JobBatch:
    budget = _XlsxByteBudget(
        max_entry_bytes=max_entry_bytes,
        max_total_bytes=max_total_bytes,
    )
    max_rows = None if limit is None else limit + 1
    try:
        with zipfile.ZipFile(path) as zf:
            shared = _xlsx_shared_strings(zf, budget)
            sheet_path = _xlsx_sheet_path(zf, sheet, budget)
            non_empty = _xlsx_rows(zf, sheet_path, shared, budget=budget, max_rows=max_rows)
    except (OSError, zipfile.BadZipFile, zlib.error) as exc:
        raise JobInputError(f"cannot read xlsx {path}: {exc}") from exc

    if not non_empty:
        return JobBatch(records=(), source=str(path), fmt="xlsx")

    raw_headers = non_empty[0]
    headers: list[str] = []
    used: dict[str, int] = {}
    for idx, raw in enumerate(raw_headers):
        header = str(raw).strip() or f"column_{idx + 1}"
        count = used.get(header, 0) + 1
        used[header] = count
        headers.append(header if count == 1 else f"{header}_{count}")

    records: list[JobRecord] = []
    seen: dict[str, int] = {}
    for row in non_empty[1:]:
        if limit is not None and len(records) >= limit:
            break
        mapping: dict[str, str] = {}
        for idx, header in enumerate(headers):
            mapping[header] = _stringify(row[idx]) if idx < len(row) else ""
        records.append(
            _record_from_mapping(
                mapping,
                index=len(records) + 1,
                source=str(path),
                seen=seen,
                prefix="row",
            )
        )
    return JobBatch(records=tuple(records), source=str(path), fmt="xlsx", columns=tuple(headers))


_EML_COLUMNS = ("message_id", "from", "to", "cc", "subject", "date", "body", "id")


def _load_eml_files(paths: list[Path], source: str, limit: int | None) -> JobBatch:
    records: list[JobRecord] = []
    seen: dict[str, int] = {}
    for path in paths:
        if limit is not None and len(records) >= limit:
            break
        try:
            message = email.message_from_bytes(path.read_bytes())
        except OSError as exc:
            raise JobInputError(f"cannot read {path}: {exc}") from exc
        body = ""
        if message.is_multipart():
            for part in message.walk():
                if part.get_content_type() == "text/plain":
                    payload = part.get_payload(decode=True)
                    if isinstance(payload, bytes):
                        charset = part.get_content_charset() or "utf-8"
                        body = payload.decode(charset, errors="replace")
                        break
        else:
            payload = message.get_payload(decode=True)
            if isinstance(payload, bytes):
                charset = message.get_content_charset() or "utf-8"
                body = payload.decode(charset, errors="replace")
            elif isinstance(payload, str):
                body = payload
        fields = {
            "message_id": path.stem,
            "from": str(message.get("From", "")),
            "to": str(message.get("To", "")),
            "cc": str(message.get("Cc", "")),
            "subject": str(message.get("Subject", "")),
            "date": str(message.get("Date", "")),
            "body": body,
            "id": path.stem,
        }
        records.append(
            _record_from_mapping(
                fields,
                index=len(records) + 1,
                source=str(path),
                seen=seen,
                prefix="mail",
            )
        )
    fmt = "eml" if source.endswith(".eml") else "eml_dir"
    return JobBatch(records=tuple(records), source=source, fmt=fmt, columns=_EML_COLUMNS)


def load_jobs(
    path: str | Path,
    *,
    fmt: str = "auto",
    limit: int | None = None,
    sheet: str | None = None,
) -> JobBatch:
    """Load structured job records from CSV/TSV, JSON/JSONL, XLSX, or EML."""
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0")
    source = Path(path)
    if not source.exists():
        raise JobInputError(f"job input does not exist: {source}")

    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() == ".eml")
        if not files:
            raise JobInputError(f"directory contains no .eml files: {source}")
        return _load_eml_files(files, str(source), limit)

    kind = fmt.lower()
    if kind == "auto":
        suffix = source.suffix.lower()
        kind = {
            ".csv": "csv",
            ".tsv": "tsv",
            ".json": "json",
            ".jsonl": "jsonl",
            ".ndjson": "jsonl",
            ".xlsx": "xlsx",
            ".xlsm": "xlsx",
            ".eml": "eml",
        }.get(suffix, "")
    if kind == "csv":
        return _load_delimited(source, ",", limit)
    if kind == "tsv":
        return _load_delimited(source, "\t", limit)
    if kind == "json":
        return _load_json(source, jsonl=False, limit=limit)
    if kind == "jsonl":
        return _load_json(source, jsonl=True, limit=limit)
    if kind == "xlsx":
        return _load_xlsx(source, sheet=sheet, limit=limit)
    if kind == "eml":
        return _load_eml_files([source], str(source), limit)
    raise JobInputError(f"unsupported job input format {kind or source.suffix!r} for {source}")


def job_batch_from_records(records: Iterable[Mapping[str, Any]], *, source: str = "") -> JobBatch:
    """Build a batch in memory (useful for tests/API callers)."""
    records_out: list[JobRecord] = []
    seen: dict[str, int] = {}
    columns: list[str] = []
    for item in records:
        if not isinstance(item, Mapping):
            raise JobInputError("each record must be a mapping")
        for key in item:
            if str(key) not in columns:
                columns.append(str(key))
        records_out.append(
            _record_from_mapping(
                item,
                index=len(records_out) + 1,
                source=source,
                seen=seen,
                prefix="job",
            )
        )
    return JobBatch(records=tuple(records_out), source=source, fmt="memory", columns=tuple(columns))

