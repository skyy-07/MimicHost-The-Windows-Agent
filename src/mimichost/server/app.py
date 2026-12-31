"""FastAPI application: simulation API plus the operator dashboard."""

from __future__ import annotations

import hmac
import logging
import math
import os
import threading
from collections import OrderedDict
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mimichost import __version__
from mimichost.models import InputKind, Persona, RunPlan
from mimichost.persona import PersonaFactory
from mimichost.runner import SimulationConfig, SimulationRunner
from mimichost.settings import (
    FORBIDDEN_SETTINGS_KEYS,
    SettingsError,
    SettingsScope,
    load_settings,
    reset_settings,
    update_settings,
)
from mimichost.telemetry import score_plans, verdict

STATIC = Path(__file__).parent / "static"
logger = logging.getLogger(__name__)

_DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_PUBLIC_API_PATHS: frozenset[str] = frozenset({"/api/health"})

app = FastAPI(
    title="MimicHost",
    version=__version__,
    description="Neuromorphic Windows telemetry & persona simulation engine",
)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def _parse_host_header(raw: str) -> tuple[str, int | None] | None:
    """Parse an HTTP Host header into ``(hostname, port)`` or ``None`` if invalid."""
    cleaned = raw.strip()
    if not cleaned:
        return None
    if any(ch in cleaned for ch in (" ", "\t", "\r", "\n", "\x00", "@", "/", "\\", "?", "#")):
        return None
    port: int | None = None
    if cleaned.startswith("["):
        end = cleaned.find("]")
        if end <= 1:
            return None
        host = cleaned[1:end].lower()
        rest = cleaned[end + 1 :]
        if rest:
            if not rest.startswith(":") or not rest[1:].isdigit():
                return None
            port = int(rest[1:])
            if not (1 <= port <= 65535):
                return None
        return (host, port)
    if cleaned.count(":") > 1:
        return None
    if ":" in cleaned:
        host_part, port_part = cleaned.split(":", 1)
        if not host_part or not port_part.isdigit():
            return None
        port = int(port_part)
        if not (1 <= port <= 65535):
            return None
        host = host_part.lower().rstrip(".")
    else:
        host = cleaned.lower().rstrip(".")
    return (host, port) if host else None


def _allowed_hosts() -> frozenset[str]:
    configured = getattr(app.state, "allowed_hosts", None)
    if configured is not None:
        return frozenset(str(h).strip().lower().strip("[]").rstrip(".") for h in configured if str(h).strip())
    env_hosts = os.environ.get("MIMICHOST_ALLOWED_HOSTS", "").strip()
    if env_hosts:
        parsed = {
            part.strip().lower().strip("[]").rstrip(".")
            for part in env_hosts.split(",")
            if part.strip()
        }
        return frozenset(parsed) if parsed else _DEFAULT_ALLOWED_HOSTS
    return _DEFAULT_ALLOWED_HOSTS


def _configured_api_token() -> str | None:
    state_token = getattr(app.state, "api_token", None)
    if state_token is not None:
        cleaned = str(state_token).strip()
        return cleaned or None
    env_token = os.environ.get("MIMICHOST_API_TOKEN", "").strip()
    return env_token or None


def _extract_presented_token(request: Request) -> str | None:
    auth_header = request.headers.get("authorization", "").strip()
    if auth_header:
        scheme, _, value = auth_header.partition(" ")
        if scheme.lower() == "bearer" and value.strip():
            return value.strip()
        return None
    token_header = request.headers.get("x-mimichost-token", "").strip()
    return token_header or None


def _origin_matches_host(origin: str, host: str, port: int | None) -> bool:
    cleaned = origin.strip()
    if not cleaned or cleaned.lower() == "null":
        return False
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    origin_host = parsed.hostname.lower().rstrip(".")
    if origin_host != host:
        return False
    default_port = 80 if parsed.scheme == "http" else 443
    origin_port = parsed.port if parsed.port is not None else default_port
    effective_host_port = port if port is not None else default_port
    return origin_port == effective_host_port


@app.middleware("http")
async def security_middleware(request: Request, call_next: Any) -> Any:
    raw_host = request.headers.get("host", "")
    parsed_host = _parse_host_header(raw_host)
    if parsed_host is None:
        return JSONResponse(status_code=403, content={"error": "invalid host header"})
    host, port = parsed_host
    client_host = request.client.host if request.client is not None else ""
    is_test_client = host == "testserver" and client_host == "testclient"
    if host not in _allowed_hosts() and not is_test_client:
        return JSONResponse(status_code=403, content={"error": "forbidden host header"})

    path = request.url.path
    if path.startswith("/api/"):
        sec_fetch_site = request.headers.get("sec-fetch-site", "").strip().lower()
        if sec_fetch_site == "cross-site":
            return JSONResponse(status_code=403, content={"error": "cross-site request forbidden"})
        origin = request.headers.get("origin")
        if origin is not None and not _origin_matches_host(origin, host, port):
            return JSONResponse(status_code=403, content={"error": "cross-origin request forbidden"})

        token = _configured_api_token()
        if token is not None and path not in _PUBLIC_API_PATHS:
            presented = _extract_presented_token(request)
            if presented is None or not hmac.compare_digest(
                presented.encode("utf-8"), token.encode("utf-8")
            ):
                return JSONResponse(
                    status_code=401,
                    content={"error": "authentication required"},
                    headers={"WWW-Authenticate": "Bearer"},
                )

    return await call_next(request)

#: In-process registry with LRU bounds and thread safety.
MAX_RUNS_IN_MEMORY = 64
MAX_PERSONAS_IN_MEMORY = 256

_STATE_LOCK = threading.RLock()
_RUNS: OrderedDict[str, RunPlan] = OrderedDict()
_RUN_PERSONAS: OrderedDict[str, Persona] = OrderedDict()
_PERSONAS: OrderedDict[str, Persona] = OrderedDict()


def _effective_settings() -> Any:
    return load_settings()


def _max_runs_cap() -> int:
    try:
        configured = int(_effective_settings().settings.server.max_runs_in_memory)
    except SettingsError:
        return MAX_RUNS_IN_MEMORY
    # Respect explicit monkeypatching of MAX_RUNS_IN_MEMORY in tests/callers.
    return min(MAX_RUNS_IN_MEMORY, configured) if MAX_RUNS_IN_MEMORY != 64 else configured


def _max_personas_cap() -> int:
    try:
        configured = int(_effective_settings().settings.server.max_personas_in_memory)
    except SettingsError:
        return MAX_PERSONAS_IN_MEMORY
    return min(MAX_PERSONAS_IN_MEMORY, configured) if MAX_PERSONAS_IN_MEMORY != 256 else configured


def _store_persona(persona: Persona) -> None:
    cap = _max_personas_cap()
    with _STATE_LOCK:
        _PERSONAS[persona.persona_id] = persona
        _PERSONAS.move_to_end(persona.persona_id)
        while len(_PERSONAS) > cap:
            _PERSONAS.popitem(last=False)


def _store_run(plan: RunPlan, persona: Persona) -> None:
    cap = _max_runs_cap()
    with _STATE_LOCK:
        _RUNS[plan.run_id] = plan
        _RUNS.move_to_end(plan.run_id)
        _RUN_PERSONAS[plan.run_id] = persona
        _RUN_PERSONAS.move_to_end(plan.run_id)
        while len(_RUNS) > cap:
            evicted_id, _ = _RUNS.popitem(last=False)
            _RUN_PERSONAS.pop(evicted_id, None)
        while len(_RUN_PERSONAS) > cap:
            _RUN_PERSONAS.popitem(last=False)


# --------------------------------------------------------------------------- #
# schemas
# --------------------------------------------------------------------------- #


class SimulateRequest(BaseModel):
    persona_id: str | None = None
    seed: int | None = Field(default=None, ge=0)
    run_seed: int | None = Field(default=None, ge=0)
    hours: float | None = Field(default=None, gt=0.02, le=10.0)
    day: str | None = None
    include_distractions: bool | None = None


class ScoreRequest(BaseModel):
    run_id: str
    baseline_run_id: str | None = None
    baseline_seed: int | None = Field(default=None, ge=0)
    baseline_hours: float | None = Field(default=None, gt=0.02, le=10.0)


class SettingsPatchRequest(BaseModel):
    scope: SettingsScope = "user"
    values: dict[str, Any] = Field(default_factory=dict)


class SettingsResetRequest(BaseModel):
    scope: SettingsScope = "user"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _next_workday(p: Persona) -> date:
    d = date.today()
    for _ in range(14):
        if p.is_workday(d):
            return d
        d = date.fromordinal(d.toordinal() + 1)
    return d


def _get_persona(persona_id: str | None, seed: int) -> Persona:
    if persona_id:
        with _STATE_LOCK:
            cached = _PERSONAS.get(persona_id)
            if cached is not None:
                _PERSONAS.move_to_end(persona_id)
                return cached
        cohort = PersonaFactory(seed=seed).cohort(6)
        for p in cohort:
            if p.persona_id == persona_id:
                _store_persona(p)
                return p
        raise HTTPException(404, f"unknown persona {persona_id}")
    cohort = PersonaFactory(seed=seed).cohort(6)
    for p in cohort:
        _store_persona(p)
    return cohort[0]


def _minute_rates(plan: RunPlan) -> list[float]:
    """Input events per minute, for the activity histogram."""
    if not plan.inputs:
        return []
    minutes = max(1, math.ceil(plan.duration_s / 60.0))
    bins: list[float] = [0.0] * minutes
    for ev in plan.inputs:
        if ev.kind is InputKind.MOUSE_MOVE:
            continue  # moves dominate; the shape is clearer without them
        idx = min(minutes - 1, int(ev.t_ms // 60_000))
        bins[idx] += 1.0
    return bins


def _summary(plan: RunPlan) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for ev in plan.events:
        counts[ev.kind] = counts.get(ev.kind, 0) + 1
    return {
        "run_id": plan.run_id,
        "persona_id": plan.persona_id,
        "started_at": plan.started_at.isoformat(),
        "finished_at": plan.finished_at.isoformat(),
        "duration_s": round(plan.duration_s, 1),
        "duration_h": round(plan.duration_s / 3600.0, 3),
        "inputs": len(plan.inputs),
        "input_counts": plan.event_counts(),
        "timeline_counts": counts,
        "workflows": len(plan.workflow_ids),
        "workflow_mix": _mix(plan.workflow_ids),
        "seed": plan.seed,
        "minute_rates": _minute_rates(plan),
        "hourly_inputs": _hourly(plan),
        "marks": [
            {"t": round(e.t_ms / 1000.0, 2), "kind": e.kind, "detail": e.detail}
            for e in plan.events
            if e.kind in ("task_start", "task_end", "distraction", "lunch", "app_launch")
        ][:400],
    }


def _mix(ids: tuple[str, ...]) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in ids:
        out[i] = out.get(i, 0) + 1
    return out


def _hourly(plan: RunPlan) -> list[int]:
    hours = max(1, math.ceil(plan.duration_s / 3600.0))
    bins = [0] * hours
    for ev in plan.inputs:
        if ev.kind is InputKind.MOUSE_MOVE:
            continue
        bins[min(hours - 1, int(ev.t_ms // 3_600_000))] += 1
    return bins


def _persona_public(p: Persona) -> dict[str, Any]:
    return {
        "persona_id": p.persona_id,
        "display_name": p.display_name,
        "role": p.role.value,
        "seniority": p.seniority.value,
        "department": p.department,
        "chronotype": p.chronotype.value,
        "work_hours": f"{p.work_start.strftime('%H:%M')}–{p.work_end.strftime('%H:%M')}",
        "baseline_wpm": p.baseline_wpm,
        "typo_rate": p.typo_rate,
        "attention_span_minutes": p.attention_span_minutes,
        "tremor": {"amplitude_px": p.tremor_amplitude, "frequency_hz": p.tremor_frequency_hz},
    }


# --------------------------------------------------------------------------- #
# routes
# --------------------------------------------------------------------------- #


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    with _STATE_LOCK:
        count = len(_RUNS)
    return {"ok": True, "version": __version__, "runs_in_memory": count}


def _settings_payload(resolved: Any) -> dict[str, Any]:
    return {
        "settings": resolved.settings.model_dump(mode="json"),
        "sources": dict(resolved.sources),
        "paths": {
            "user": resolved.user_path,
            "user_exists": resolved.user_exists,
            "project": resolved.project_path,
            "project_exists": resolved.project_exists,
        },
        "forbidden_keys": sorted(FORBIDDEN_SETTINGS_KEYS),
    }


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    try:
        resolved = _effective_settings()
    except SettingsError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _settings_payload(resolved)


@app.patch("/api/settings")
def patch_settings(req: SettingsPatchRequest) -> dict[str, Any]:
    if not req.values:
        raise HTTPException(400, "values must not be empty")
    try:
        update_settings(req.values, scope=req.scope)
        resolved = _effective_settings()
    except SettingsError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _settings_payload(resolved)


@app.post("/api/settings/reset")
def reset_settings_endpoint(req: SettingsResetRequest) -> dict[str, Any]:
    try:
        reset_settings(scope=req.scope)
        resolved = _effective_settings()
    except SettingsError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _settings_payload(resolved)


@app.get("/api/personas")
def personas(seed: int | None = Query(default=None, ge=0), count: int = 6) -> dict[str, Any]:
    effective_seed = seed if seed is not None else _effective_settings().settings.general.default_seed
    cohort = PersonaFactory(seed=effective_seed).cohort(max(2, min(12, count)))
    for p in cohort:
        _store_persona(p)
    return {"personas": [_persona_public(p) for p in cohort]}


@app.post("/api/simulate")
def simulate(req: SimulateRequest) -> dict[str, Any]:
    s = _effective_settings().settings
    seed = req.seed if req.seed is not None else s.general.default_seed
    hours = req.hours if req.hours is not None else s.general.default_hours
    include_distractions = (
        req.include_distractions
        if req.include_distractions is not None
        else s.general.include_distractions
    )
    p = _get_persona(req.persona_id, seed)
    if req.day is not None:
        raw_day = req.day.strip()
        if not raw_day:
            raise HTTPException(400, "invalid day ''; expected YYYY-MM-DD")
        try:
            day = date.fromisoformat(raw_day)
        except ValueError as exc:
            raise HTTPException(
                400, f"invalid day {req.day!r}; expected YYYY-MM-DD"
            ) from exc
    else:
        day = _next_workday(p)
    cfg = SimulationConfig(
        desktop=(s.general.desktop_width, s.general.desktop_height),
        include_distractions=include_distractions,
    )
    plan = SimulationRunner(p, seed=req.run_seed, config=cfg).run(
        day=day, duration_s=hours * 3600.0
    )
    _store_run(plan, p)
    return {"persona": _persona_public(p), "run": _summary(plan)}


@app.post("/api/score")
def score(req: ScoreRequest) -> dict[str, Any]:
    s = _effective_settings().settings
    baseline_seed = (
        req.baseline_seed if req.baseline_seed is not None else s.general.baseline_seed
    )
    baseline_hours = (
        req.baseline_hours if req.baseline_hours is not None else s.general.default_hours
    )
    with _STATE_LOCK:
        cand = _RUNS.get(req.run_id)
        if cand is not None:
            _RUNS.move_to_end(req.run_id)
        cand_persona = _RUN_PERSONAS.get(req.run_id)
        if cand_persona is not None:
            _RUN_PERSONAS.move_to_end(req.run_id)
        ref = _RUNS.get(req.baseline_run_id) if req.baseline_run_id else None
        if ref is not None and req.baseline_run_id is not None:
            _RUNS.move_to_end(req.baseline_run_id)
    if cand is None:
        raise HTTPException(404, "unknown run; simulate first")
    if req.baseline_run_id and ref is not None:
        source = req.baseline_run_id
    else:
        p = (
            cand_persona
            if cand_persona is not None
            else _get_persona(cand.persona_id, s.general.default_seed)
        )
        ref = SimulationRunner(p, seed=baseline_seed).run(
            day=cand.started_at.date(), duration_s=baseline_hours * 3600.0
        )
        _store_run(ref, p)
        source = f"synthetic-reference(seed={baseline_seed})"
    report = score_plans(cand, ref, baseline_source=source)
    return {
        "report": report.model_dump(mode="json"),
        "verdict": verdict(report.turing_score),
    }


@app.get("/api/demo")
def demo(
    hours: float | None = Query(default=None, gt=0.02, le=10.0),
    seed: int | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    """One call that builds a persona, simulates, scores and returns everything."""
    s = _effective_settings().settings
    effective_hours = hours if hours is not None else s.general.default_hours
    effective_seed = seed if seed is not None else s.general.default_seed
    people = PersonaFactory(seed=effective_seed).cohort(4)
    p = people[0]
    day = _next_workday(p)
    cfg = SimulationConfig(
        desktop=(s.general.desktop_width, s.general.desktop_height),
        include_distractions=s.general.include_distractions,
    )
    cand = SimulationRunner(p, seed=effective_seed + 11, config=cfg).run(
        day=day, duration_s=effective_hours * 3600.0
    )
    ref = SimulationRunner(p, seed=effective_seed + 97, config=cfg).run(
        day=day, duration_s=effective_hours * 3600.0
    )
    _store_run(cand, p)
    _store_run(ref, p)
    report = score_plans(
        cand, ref, baseline_source=f"synthetic-reference(seed={effective_seed + 97})"
    )
    return {
        "persona": _persona_public(p),
        "cohort": [_persona_public(x) for x in people],
        "run": _summary(cand),
        "report": report.model_dump(mode="json"),
        "verdict": verdict(report.turing_score),
    }


@app.get("/api/runs")
def runs() -> dict[str, Any]:
    with _STATE_LOCK:
        items = list(_RUNS.items())
    return {
        "runs": [
            {"run_id": rid, "persona_id": r.persona_id, "duration_s": round(r.duration_s, 1)}
            for rid, r in items
        ]
    }


@app.exception_handler(Exception)
async def unhandled(_request: Any, exc: Exception) -> JSONResponse:  # pragma: no cover
    logger.exception("Unhandled dashboard API error", exc_info=exc)
    return JSONResponse(status_code=500, content={"error": "internal server error"})
