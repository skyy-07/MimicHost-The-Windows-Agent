"""FastAPI application: simulation API plus the operator dashboard."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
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

#: In-process registry.  Deliberately simple: this is a lab tool, and a run
#: is cheap to regenerate from its seed.
_RUNS: dict[str, RunPlan] = {}
_PERSONAS: dict[str, Persona] = {}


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
    baseline_hours: float = 2.0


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
        if persona_id in _PERSONAS:
            return _PERSONAS[persona_id]
        cohort = PersonaFactory(seed=seed).cohort(6)
        for p in cohort:
            if p.persona_id == persona_id:
                _PERSONAS[p.persona_id] = p
                return p
        raise HTTPException(404, f"unknown persona {persona_id}")
    cohort = PersonaFactory(seed=seed).cohort(6)
    for p in cohort:
        _PERSONAS[p.persona_id] = p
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
    return {"ok": True, "version": __version__, "runs_in_memory": len(_RUNS)}


@app.get("/api/personas")
def personas(seed: int = 20260101, count: int = 6) -> dict[str, Any]:
    cohort = PersonaFactory(seed=seed).cohort(max(2, min(12, count)))
    for p in cohort:
        _PERSONAS[p.persona_id] = p
    return {"personas": [_persona_public(p) for p in cohort]}


@app.post("/api/simulate")
def simulate(req: SimulateRequest) -> dict[str, Any]:
    p = _get_persona(req.persona_id, req.seed)
    day = date.fromisoformat(req.day) if req.day else _next_workday(p)
    cfg = SimulationConfig(include_distractions=req.include_distractions)
    plan = SimulationRunner(p, seed=req.run_seed, config=cfg).run(
        day=day, duration_s=req.hours * 3600.0
    )
    _RUNS[plan.run_id] = plan
    return {"persona": _persona_public(p), "run": _summary(plan)}


@app.post("/api/score")
def score(req: ScoreRequest) -> dict[str, Any]:
    cand = _RUNS.get(req.run_id)
    if cand is None:
        raise HTTPException(404, "unknown run; simulate first")
    if req.baseline_run_id and req.baseline_run_id in _RUNS:
        ref = _RUNS[req.baseline_run_id]
        source = req.baseline_run_id
    else:
        p = _get_persona(cand.persona_id, 20260101)
        ref = SimulationRunner(p, seed=req.baseline_seed).run(
            day=cand.started_at.date(), duration_s=req.baseline_hours * 3600.0
        )
        _RUNS[ref.run_id] = ref
        source = f"synthetic-reference(seed={req.baseline_seed})"
    report = score_plans(cand, ref, baseline_source=source)
    return {
        "report": report.model_dump(mode="json"),
        "verdict": verdict(report.turing_score),
    }


@app.get("/api/demo")
def demo(hours: float = 2.0, seed: int = 20260101) -> dict[str, Any]:
    """One call that builds a persona, simulates, scores and returns everything."""
    people = PersonaFactory(seed=seed).cohort(4)
    p = people[0]
    day = _next_workday(p)
    cand = SimulationRunner(p, seed=seed + 11).run(day=day, duration_s=hours * 3600.0)
    ref = SimulationRunner(p, seed=seed + 97).run(day=day, duration_s=hours * 3600.0)
    _RUNS[cand.run_id] = cand
    _RUNS[ref.run_id] = ref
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
    return {
        "runs": [
            {"run_id": rid, "persona_id": r.persona_id, "duration_s": round(r.duration_s, 1)}
            for rid, r in _RUNS.items()
        ]
    }


@app.exception_handler(Exception)
async def unhandled(_request: Any, exc: Exception) -> JSONResponse:  # pragma: no cover
    return JSONResponse(status_code=500, content={"error": str(exc)})
