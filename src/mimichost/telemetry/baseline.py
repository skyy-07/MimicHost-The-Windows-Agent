"""Feature extraction and reference baselines.

Two directions of comparison are supported:

**Input-level** — cadence features taken directly from a :class:`RunPlan`
(keystroke intervals, pointer speed, click dwell, task and app dwell times).
The reference is a recorded session from a real operator, or a run produced
from an independently seeded reference persona.

**Event-log level** — process and network inter-arrival features extracted
from ingested EVTX records.  The reference is a real corpus such as
``OTRF/Security-Datasets``; :func:`synthetic_baseline_events` exists so the
pipeline is demonstrable without shipping restricted data, and is clearly
labelled as synthetic in every report.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

from mimichost.models import (
    AppKind,
    Channel,
    InputKind,
    Persona,
    RunPlan,
    TelemetryEvent,
)
from mimichost.telemetry.normalize import SysmonFields

__all__ = [
    "extract_run_features",
    "extract_telemetry_features",
    "load_plan",
    "plan_to_telemetry",
    "save_plan",
    "synthetic_baseline_events",
]

_MODIFIERS = {"shift", "ctrl", "alt", "win"}
_PROCESS_EIDS = {1}


# --------------------------------------------------------------------------- #
# RunPlan feature extraction
# --------------------------------------------------------------------------- #


def _quantile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, round(q * (len(s) - 1))))
    return s[idx]


def extract_run_features(plan: RunPlan, desktop: tuple[int, int] = (1920, 1080)) -> dict[str, list[float]]:
    """Cadence features from a synthetic (or recorded) input timeline."""
    w, h = desktop
    key_interval: list[float] = []
    last_down: float | None = None
    for ev in plan.inputs:
        if ev.kind is not InputKind.KEY_DOWN:
            continue
        if ev.key in _MODIFIERS:
            continue
        if last_down is not None:
            gap = ev.t_ms - last_down
            if 5.0 < gap < 3000.0:
                key_interval.append(gap)
        last_down = ev.t_ms

    speeds: list[float] = []
    prev: tuple[float, float, float] | None = None
    for ev in plan.inputs:
        if ev.kind is not InputKind.MOUSE_MOVE or ev.x is None or ev.y is None:
            continue
        px, py = ev.x * w, ev.y * h
        if prev is not None and ev.t_ms > prev[2]:
            dt = (ev.t_ms - prev[2]) / 1000.0
            d = math.dist((px, py), (prev[0], prev[1]))
            if dt > 0:
                speeds.append(min(6000.0, d / dt))
        prev = (px, py, ev.t_ms)

    dwell: list[float] = []
    down_at: float | None = None
    for ev in plan.inputs:
        if ev.kind is InputKind.MOUSE_DOWN:
            down_at = ev.t_ms
        elif ev.kind is InputKind.MOUSE_UP and down_at is not None:
            dt = ev.t_ms - down_at
            if 5.0 < dt < 800.0:
                dwell.append(dt)
            down_at = None

    task_durations: list[float] = []
    started: dict[str, float] = {}
    for te in plan.events:
        if te.kind == "task_start":
            started[str(te.payload.get("template", te.detail))] = te.t_ms
        elif te.kind == "task_end":
            key = str(te.payload.get("template", te.detail))
            if key in started:
                task_durations.append((te.t_ms - started.pop(key)) / 1000.0)

    app_dwell: list[float] = []
    last_switch: float | None = None
    for te in plan.events:
        if te.kind in ("app_switch", "app_launch"):
            if last_switch is not None:
                dt = (te.t_ms - last_switch) / 1000.0
                if 0.5 < dt < 7200:
                    app_dwell.append(dt)
            last_switch = te.t_ms

    return {
        "key_interval_ms": key_interval,
        "pointer_speed_px_s": speeds,
        "click_dwell_ms": dwell,
        "task_duration_s": task_durations,
        "app_dwell_s": app_dwell,
    }


def extract_telemetry_features(events: list[TelemetryEvent]) -> dict[str, list[float]]:
    """Inter-arrival features from normalised event-log records."""
    processes = sorted(
        (e for e in events if e.channel is Channel.SYSMON and e.event_id in _PROCESS_EIDS),
        key=lambda e: e.ts,
    )
    networks = sorted(
        (e for e in events if e.channel is Channel.SYSMON and e.event_id in (3, 22)),
        key=lambda e: e.ts,
    )

    def gaps(xs: list[TelemetryEvent]) -> list[float]:
        return [
            (xs[i].ts - xs[i - 1].ts).total_seconds()
            for i in range(1, len(xs))
            if (xs[i].ts - xs[i - 1].ts).total_seconds() >= 0
        ]

    per_hour: list[float] = []
    if processes:
        span = (processes[-1].ts - processes[0].ts).total_seconds() or 1.0
        per_hour.append(len(processes) / (span / 3600.0))
    images: dict[str, int] = {}
    for p in processes:
        images[p.process_name] = images.get(p.process_name, 0) + 1
    distinct = [float(len(images))] if images else []

    return {
        "process_interval_s": gaps(processes),
        "network_interval_s": gaps(networks),
        "processes_per_hour": per_hour,
        "distinct_processes": distinct,
    }


# --------------------------------------------------------------------------- #
# RunPlan <-> telemetry
# --------------------------------------------------------------------------- #


def plan_to_telemetry(plan: RunPlan, persona: Persona, *, host: str | None = None) -> list[TelemetryEvent]:
    """Project a synthetic run onto the Sysmon records a real host would emit.

    Process creations are attributed to ``explorer.exe`` because that is the
    parent a user-initiated launch actually has; the simulation runner is not
    a process on the target host at all.
    """
    host = host or f"WS-{persona.persona_id[-4:]}"
    user = f"CORP\\{persona.display_name.split()[0].lower()}"
    out: list[TelemetryEvent] = []
    open_apps: dict[str, TelemetryEvent] = {}

    for ev in plan.events:
        if ev.kind != "app_launch":
            continue
        app_value = str(ev.payload.get("app", "browser"))
        try:
            kind = AppKind(app_value)
        except ValueError:
            kind = AppKind.BROWSER
        profile = persona.app_for(kind)
        if profile is None:
            continue
        ts = plan.started_at + timedelta(milliseconds=ev.t_ms)
        record = TelemetryEvent(
            ts=ts,
            channel=Channel.SYSMON,
            event_id=1,
            host=host,
            user=user,
            image=profile.executable,
            parent_image=r"C:\Windows\explorer.exe",
            command_line=f'"{profile.executable}"',
            process_id=_pid(ts, profile.process_name),
            parent_process_id=4712,
            raw={SysmonFields.USER: user},
        )
        out.append(record)
        open_apps[profile.process_name] = record

        if kind is AppKind.BROWSER:
            out.append(
                TelemetryEvent(
                    ts=ts + timedelta(seconds=2.5),
                    channel=Channel.SYSMON,
                    event_id=3,
                    host=host,
                    user=user,
                    image=profile.executable,
                    parent_image=r"C:\Windows\explorer.exe",
                    process_id=record.process_id,
                    target="intranet.corp.example",
                    raw={"DestinationPort": 443, "Protocol": "tcp"},
                )
            )

    # Terminate on session end.
    end = plan.finished_at
    for name, launched in open_apps.items():
        out.append(
            TelemetryEvent(
                ts=end,
                channel=Channel.SYSMON,
                event_id=5,
                host=host,
                user=user,
                image=launched.image,
                process_id=launched.process_id,
                target=name,
                raw={},
            )
        )
    out.sort(key=lambda e: e.ts)
    return out


def _pid(ts: datetime, name: str) -> int:
    # Stable across processes: Python's built-in hash() is salted per run.
    digest = hashlib.blake2b(f"{name}:{ts.isoformat()}".encode(), digest_size=4).digest()
    return 1000 + int.from_bytes(digest, "big") % 60000


def synthetic_baseline_events(
    persona: Persona,
    *,
    day: datetime | None = None,
    hours: float = 8.0,
    seed: int = 7,
) -> list[TelemetryEvent]:
    """Reference event stream from an independently seeded human model.

    Clearly synthetic: it exists so the analysis pipeline runs end-to-end
    without restricted data.  Reports label the source, and the CLI accepts a
    real EVTX/CSV corpus for production scoring.
    """
    from mimichost.runner import SimulationRunner

    day = day or datetime.now(timezone.utc)
    runner = SimulationRunner(persona, seed=seed)
    plan = runner.run(day=day.date(), start=day, duration_s=hours * 3600.0)
    return plan_to_telemetry(plan, persona)


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #


def save_plan(plan: RunPlan, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_plan(path: str | Path) -> RunPlan:
    return RunPlan.model_validate_json(Path(path).read_text(encoding="utf-8"))


def summarise(features: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for name, xs in features.items():
        if not xs:
            continue
        out[name] = {
            "n": len(xs),
            "median": round(_quantile(xs, 0.5), 3),
            "p05": round(_quantile(xs, 0.05), 3),
            "p95": round(_quantile(xs, 0.95), 3),
        }
    return out


def dump_features(features: dict[str, list[float]], path: str | Path) -> None:
    Path(path).write_text(json.dumps(features, indent=2), encoding="utf-8")


def load_features(path: str | Path) -> dict[str, list[float]]:
    return {
        k: [float(x) for x in v]
        for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items()
    }
