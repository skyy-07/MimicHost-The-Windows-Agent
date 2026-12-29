"""FastAPI application: simulation API plus the operator dashboard."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mimichost import __version__
from mimichost.models import InputKind, Persona, RunPlan
from mimichost.persona import PersonaFactory
from mimichost.runner import SimulationConfig, SimulationRunner
from mimichost.telemetry import score_plans, verdict

STATIC = Path(__file__).parent / "static"

app = FastAPI(
    title="MimicHost",
    version=__version__,
    description="Neuromorphic Windows telemetry & persona simulation engine",
)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

#: In-process registry with LRU bounds and thread safety.
MAX_RUNS_IN_MEMORY = 64
MAX_PERSONAS_IN_MEMORY = 256

_STATE_LOCK = threading.RLock()
_RUNS: OrderedDict[str, RunPlan] = OrderedDict()
_RUN_PERSONAS: OrderedDict[str, Persona] = OrderedDict()
_PERSONAS: OrderedDict[str, Persona] = OrderedDict()


def _store_persona(persona: Persona) -> None:
    with _STATE_LOCK:
        _PERSONAS[persona.persona_id] = persona
        _PERSONAS.move_to_end(persona.persona_id)
        while len(_PERSONAS) > MAX_PERSONAS_IN_MEMORY:
            _PERSONAS.popitem(last=False)


def _store_run(plan: RunPlan, persona: Persona) -> None:
    with _STATE_LOCK:
        _RUNS[plan.run_id] = plan
        _RUNS.move_to_end(plan.run_id)
        _RUN_PERSONAS[plan.run_id] = persona
        _RUN_PERSONAS.move_to_end(plan.run_id)
        while len(_RUNS) > MAX_RUNS_IN_MEMORY:
            evicted_id, _ = _RUNS.popitem(last=False)
            _RUN_PERSONAS.pop(evicted_id, None)
        while len(_RUN_PERSONAS) > MAX_RUNS_IN_MEMORY:
            _RUN_PERSONAS.popitem(last=False)


# --------------------------------------------------------------------------- #
# schemas
# --------------------------------------------------------------------------- #


class SimulateRequest(BaseModel):
    persona_id: str | None = None
    seed: int = 20260101
    run_seed: int | None = None
    hours: float = Field(default=2.0, gt=0.02, le=10.0)
    day: str | None = None
    include_distractions: bool = True


class ScoreRequest(BaseModel):
    run_id: str
    baseline_run_id: str | None = None
    baseline_seed: int = 777
    baseline_hours: float = Field(default=2.0, gt=0.02, le=10.0)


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


@app.get("/api/personas")
def personas(seed: int = 20260101, count: int = 6) -> dict[str, Any]:
    cohort = PersonaFactory(seed=seed).cohort(max(2, min(12, count)))
    for p in cohort:
        _store_persona(p)
    return {"personas": [_persona_public(p) for p in cohort]}


@app.post("/api/simulate")
def simulate(req: SimulateRequest) -> dict[str, Any]:
    p = _get_persona(req.persona_id, req.seed)
    if req.day:
        try:
            day = date.fromisoformat(req.day)
        except ValueError as exc:
            raise HTTPException(400, f"invalid day format {req.day!r}; expected YYYY-MM-DD") from exc
    else:
        day = _next_workday(p)
    cfg = SimulationConfig(include_distractions=req.include_distractions)
    plan = SimulationRunner(p, seed=req.run_seed, config=cfg).run(
        day=day, duration_s=req.hours * 3600.0
    )
    _store_run(plan, p)
    return {"persona": _persona_public(p), "run": _summary(plan)}


@app.post("/api/score")
def score(req: ScoreRequest) -> dict[str, Any]:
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
    if req.baseline_run_id:
        if ref is None:
            raise HTTPException(404, "unknown baseline run; simulate first")
        source = req.baseline_run_id
    else:
        p = cand_persona if cand_persona is not None else _get_persona(cand.persona_id, 20260101)
        ref = SimulationRunner(p, seed=req.baseline_seed).run(
            day=cand.started_at.date(), duration_s=req.baseline_hours * 3600.0
        )
        _store_run(ref, p)
        source = f"synthetic-reference(seed={req.baseline_seed})"
    report = score_plans(cand, ref, baseline_source=source)
    return {
        "report": report.model_dump(mode="json"),
        "verdict": verdict(report.turing_score),
    }


@app.get("/api/demo")
def demo(hours: float = Query(default=2.0, gt=0.02, le=10.0), seed: int = 20260101) -> dict[str, Any]:
    """One call that builds a persona, simulates, scores and returns everything."""
    people = PersonaFactory(seed=seed).cohort(4)
    p = people[0]
    day = _next_workday(p)
    cand = SimulationRunner(p, seed=seed + 11).run(day=day, duration_s=hours * 3600.0)
    ref = SimulationRunner(p, seed=seed + 97).run(day=day, duration_s=hours * 3600.0)
    _store_run(cand, p)
    _store_run(ref, p)
    report = score_plans(cand, ref, baseline_source=f"synthetic-reference(seed={seed + 97})")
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
    return JSONResponse(status_code=500, content={"error": str(exc)})
