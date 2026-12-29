"""DuckDB-backed store for normalised telemetry.

DuckDB is used because the natural queries here — window functions over
time-ordered events, `diff` on timestamps, percentile aggregates — are slow in
SQLite at this row count and awkward in pandas.  The store keeps the raw
payload as JSON so drill-down never needs a schema migration.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import timezone
from pathlib import Path
from typing import Any

from mimichost.models import Channel, TelemetryEvent

__all__ = ["TelemetryStore"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    ts              TIMESTAMP,
    channel         VARCHAR,
    event_id        INTEGER,
    host            VARCHAR,
    user            VARCHAR,
    image           VARCHAR,
    parent_image    VARCHAR,
    command_line    VARCHAR,
    process_id      BIGINT,
    parent_process_id BIGINT,
    target          VARCHAR,
    raw             JSON
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events (ts);
CREATE INDEX IF NOT EXISTS idx_events_eid ON events (event_id);
"""

_INSERT = """
INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


class TelemetryStore:
    """Thin, typed wrapper around a DuckDB database file."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        try:
            import duckdb
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "duckdb is required for the telemetry store; install mimichost[analytics]"
            ) from exc
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._con = duckdb.connect(self.path)
        self._con.execute(_SCHEMA)

    # -- writes ------------------------------------------------------------
    def insert(self, events: Iterable[TelemetryEvent]) -> int:
        rows = [
            (
                e.ts.astimezone(timezone.utc).replace(tzinfo=None) if e.ts.tzinfo else e.ts,
                e.channel.value,
                e.event_id,
                e.host,
                e.user,
                e.image,
                e.parent_image,
                e.command_line,
                e.process_id,
                e.parent_process_id,
                e.target,
                _json(e.raw),
            )
            for e in events
        ]
        if not rows:
            return 0
        self._con.executemany(_INSERT, rows)
        return len(rows)

    def insert_many(self, events: list[TelemetryEvent]) -> int:
        return self.insert(events)

    # -- reads -------------------------------------------------------------
    def count(self) -> int:
        row = self._con.execute("SELECT count(*) FROM events").fetchone()
        return int(row[0]) if row is not None else 0

    def summary(self) -> list[tuple[str, int, int]]:
        return [
            (str(ch), int(eid), int(n))
            for ch, eid, n in self._con.execute(
                "SELECT channel, event_id, count(*) AS n FROM events "
                "GROUP BY channel, event_id ORDER BY n DESC"
            ).fetchall()
        ]

    def inter_event_seconds(
        self,
        *,
        channel: Channel | None = None,
        event_ids: Iterable[int] | None = None,
    ) -> list[float]:
        clauses: list[str] = []
        params: list[Any] = []
        if channel is not None:
            clauses.append("channel = ?")
            params.append(channel.value)
        if event_ids is not None:
            ids = list(event_ids)
            if not ids:
                return []
            clauses.append(f"event_id IN ({', '.join('?' for _ in ids)})")
            params.extend(ids)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._con.execute(
            f"""
            SELECT epoch(ts) - epoch(lag(ts) OVER (ORDER BY ts)) AS gap
            FROM events
            {where}
            ORDER BY ts
            """,
            params,
        ).fetchall()
        return [float(r[0]) for r in rows if r[0] is not None and float(r[0]) >= 0]

    def hourly_counts(self) -> list[tuple[int, int]]:
        return [
            (int(h), int(n))
            for h, n in self._con.execute(
                "SELECT hour(ts) AS h, count(*) AS n FROM events GROUP BY h ORDER BY h"
            ).fetchall()
        ]

    def sql(self, query: str, params: list[Any] | None = None) -> list[tuple[Any, ...]]:
        return self._con.execute(query, params or []).fetchall()

    def to_records(self) -> list[dict[str, Any]]:
        cur = self._con.execute(
            "SELECT ts, channel, event_id, host, user, image, parent_image, "
            "command_line, target FROM events ORDER BY ts"
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> TelemetryStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _json(value: dict[str, Any]) -> str:
    import json

    return json.dumps(value, default=str)
