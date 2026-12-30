"""Command-line interface for MimicHost."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from mimichost import __version__
from mimichost.actuation import (
    AgentBackend,
    DryRunBackend,
    RecordingBackend,
    SafetyPolicy,
    replay_plan,
)
from mimichost.learning import LearningConfig, SelfLearningLoop
from mimichost.mining import (
    ApprovalRequiredError,
    ApprovalStatus,
    ArtifactValidationError,
    MinedBundle,
    MinedUiMap,
    MinedWorkflowArtifact,
    MiningConfig,
    load_mined_bundle,
    load_session_traces,
    load_ui_map_artifact,
    load_workflow_artifact,
    mine_traces,
    save_mined_artifacts,
    update_artifact_approval,
)
from mimichost.mining.artifacts import _detect_artifact_kind
from mimichost.models import Persona
from mimichost.office import (
    OfficeTaskRunner,
    OfficeWorkflow,
    PaceConfig,
    load_jobs,
    load_workflow,
)
from mimichost.perception import (
    GroundedTarget,
    GroundingResolver,
    ScreenStateVerifier,
    TargetSpec,
    TransitionExpectation,
    TransitionResult,
    create_default_ocr_engine,
)
from mimichost.persona import (
    ConsentRequiredError,
    PersonaFactory,
    ProfileVersionError,
    fit_persona_from_paths,
    load_profile,
    save_profile,
)
from mimichost.planner.loader import load_mined_catalog
from mimichost.runner import SimulationConfig, SimulationRunner
from mimichost.telemetry import (
    TelemetryStore,
    load_plan,
    parse_csv,
    parse_evtx,
    parse_jsonl,
    plan_to_telemetry,
    save_plan,
    score_plans,
    verdict,
)

app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
    help="MimicHost — neuromorphic Windows telemetry & persona simulation engine.",
)
console = Console()


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _next_workday(p: Persona, from_day: date | None = None) -> date:
    d = from_day or date.today()
    for _ in range(14):
        if p.is_workday(d):
            return d
        d += timedelta(days=1)
    return d


def _load_persona(persona_id: str | None, seed: int) -> Persona:
    people = PersonaFactory(seed=seed).cohort(6)
    if persona_id is None:
        return people[0]
    for p in people:
        if p.persona_id == persona_id:
            return p
    known = ", ".join(p.persona_id for p in people)
    raise typer.BadParameter(
        f"unknown persona {persona_id!r} for seed {seed} (available: {known})"
    )


def _persona_table(people: list[Persona]) -> Table:
    table = Table(title="Persona cohort", show_lines=False)
    for col in ("ID", "Name", "Role", "Department", "Chronotype", "WPM", "Hours"):
        table.add_column(col)
    for p in people:
        table.add_row(
            p.persona_id,
            p.display_name,
            p.role.value,
            p.department,
            p.chronotype.value,
            f"{p.baseline_wpm:.0f}",
            f"{p.work_start.strftime('%H:%M')}–{p.work_end.strftime('%H:%M')}",
        )
    return table


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #


@app.command()
def version() -> None:
    """Print the version."""
    console.print(f"MimicHost {__version__}")


@app.command()
def personas(
    count: int = typer.Option(6, "--count", "-n", help="Cohort size."),
    seed: int = typer.Option(20260101, "--seed", help="Generator seed."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON instead of a table."),
) -> None:
    """Generate a persona cohort and its communication graph."""
    people = PersonaFactory(seed=seed).cohort(count)
    if as_json:
        console.print_json(json.dumps([p.model_dump(mode="json") for p in people], default=str))
        return
    console.print(_persona_table(people))


@app.command("fit-persona")
def fit_persona_cmd(
    inputs: list[Path] = typer.Option(
        ...,
        "--input",
        "-i",
        exists=True,
        help="Consented RunPlan JSON, EVTX, CSV, JSONL file, or directory (repeatable).",
    ),
    out: Path = typer.Option(
        Path("runs/persona.json"),
        "--out",
        "-o",
        help="Output versioned persona profile JSON.",
    ),
    consent_ref: str | None = typer.Option(
        None,
        "--consent-ref",
        help="Required consent/authorisation reference recorded in provenance (see docs/RESPONSIBLE_USE.md).",
    ),
    acknowledge_consent: bool = typer.Option(
        False,
        "--acknowledge-consent",
        help="Confirm explicit authorisation and aggregate-only fitting per docs/RESPONSIBLE_USE.md.",
    ),
    source_id: str | None = typer.Option(
        None,
        "--source-id",
        help="Optional anonymised source label (defaults to SHA-256 fingerprint).",
    ),
    persona_id: str | None = typer.Option(
        None,
        "--persona-id",
        help="Optional calibrated persona identifier.",
    ),
    fmt: str = typer.Option("auto", "--format", help="auto|plan|evtx|csv|jsonl"),
    desktop_width: int = typer.Option(1920, "--desktop-width", min=320),
    desktop_height: int = typer.Option(1080, "--desktop-height", min=240),
) -> None:
    """Fit a versioned, privacy-preserving persona profile from consented telemetry."""
    if not consent_ref or not consent_ref.strip() or not acknowledge_consent:
        console.print(
            Panel(
                "Refusing to calibrate without explicit consent metadata. Pass both "
                "[bold]--consent-ref <ID>[/bold] and [bold]--acknowledge-consent[/bold] "
                "to confirm you are using authorised, consented telemetry per "
                "[bold]docs/RESPONSIBLE_USE.md[/bold].",
                title="Consent gate",
                border_style="red",
            )
        )
        raise typer.Exit(code=2)

    try:
        profile = fit_persona_from_paths(
            inputs,
            consent_ref=consent_ref,
            acknowledge_consent=acknowledge_consent,
            source_id=source_id,
            persona_id=persona_id,
            fmt=fmt,
            desktop=(desktop_width, desktop_height),
        )
    except ConsentRequiredError as exc:
        console.print(Panel(str(exc), title="Consent gate", border_style="red"))
        raise typer.Exit(code=2) from exc
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    save_profile(profile, out)
    table = Table(title=f"Calibrated persona {profile.persona_id} (schema {profile.schema_version})")
    table.add_column("parameter")
    table.add_column("value", justify="right")
    table.add_column("n", justify="right")
    table.add_column("conf", justify="right")
    table.add_column("source", justify="left")
    for name, diag in profile.diagnostics.items():
        val_str = (
            f"{diag.value[0]:g}–{diag.value[1]:g}"
            if isinstance(diag.value, tuple)
            else (f"{diag.value:g}" if isinstance(diag.value, float) else str(diag.value))
        )
        src = f"fallback ({diag.fallback_reason})" if diag.used_fallback else diag.method
        table.add_row(name, val_str, str(diag.sample_count), f"{diag.confidence:.2f}", src)
    console.print(table)
    console.print(f"profile written to [bold]{out}[/bold] (source_id={profile.provenance.source_id})")


@app.command()
def simulate(
    persona_id: str | None = typer.Option(None, "--persona", help="Persona id from the cohort."),
    profile: Path | None = typer.Option(
        None,
        "--profile",
        exists=True,
        help="Calibrated persona profile JSON (mutually exclusive with --persona).",
    ),
    seed: int = typer.Option(20260101, "--seed", help="Cohort seed."),
    run_seed: int | None = typer.Option(None, "--run-seed", help="Overrides the persona-derived RNG seed."),
    day: str | None = typer.Option(None, "--day", help="YYYY-MM-DD (defaults to next workday)."),
    hours: float = typer.Option(2.0, "--hours", "-h", help="Session length in hours."),
    out: Path = typer.Option(Path("runs/plan.json"), "--out", "-o", help="Where to write the plan."),
    speed: float = typer.Option(0.0, "--speed", help="Replay speed after simulation (0 = do not replay)."),
    live: bool = typer.Option(False, "--live", help="Replay against the Windows agent (requires --arm)."),
    arm: bool = typer.Option(False, "--arm", help="Confirm you are on an authorised lab host."),
    allow: list[str] = typer.Option([], "--allow", help="Executable allow-list entry (repeatable)."),
    port: int = typer.Option(8787, "--port", help="Agent TCP port."),
    token: str | None = typer.Option(None, "--token", help="Agent handshake token."),
) -> None:
    """Simulate a work session and optionally replay it."""
    if profile is not None and persona_id is not None:
        raise typer.BadParameter("pass either --profile or --persona, not both")
    if profile is not None:
        try:
            loaded_profile = load_profile(profile)
        except ProfileVersionError as exc:
            console.print(Panel(str(exc), title="Incompatible profile", border_style="red"))
            raise typer.Exit(code=2) from exc
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        p = loaded_profile.to_persona()
    else:
        p = _load_persona(persona_id, seed)
    d = date.fromisoformat(day) if day else _next_workday(p)
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as prog:
        task = prog.add_task(f"Simulating {p.display_name} on {d} …", total=None)
        runner = SimulationRunner(p, seed=run_seed)
        plan = runner.run(day=d, duration_s=hours * 3600.0)
        prog.update(task, description="Simulation complete")

    save_plan(plan, out)
    counts = plan.event_counts()
    table = Table(title=f"Run {plan.run_id}", show_header=True)
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("persona", f"{p.display_name} ({p.role.value})")
    table.add_row("session", f"{plan.started_at:%Y-%m-%d %H:%M} → {plan.finished_at:%H:%M}")
    table.add_row("duration", f"{plan.duration_s / 3600:.2f} h")
    table.add_row("workflows", str(len(plan.workflow_ids)))
    table.add_row("input events", f"{len(plan.inputs):,}")
    table.add_row("  mouse moves", f"{counts.get('mouse_move', 0):,}")
    table.add_row("  key events", f"{counts.get('key_down', 0) * 2:,}")
    table.add_row("timeline events", str(len(plan.events)))
    table.add_row("plan written", str(out))
    console.print(table)

    if speed <= 0:
        return
    if live and not arm:
        console.print(
            Panel(
                "Refusing to drive a live host without [bold]--arm[/bold]. "
                "This software sends real mouse and keyboard input; use it only on "
                "systems you own or are explicitly authorised to test.",
                title="Safety interlock",
                border_style="red",
            )
        )
        raise typer.Exit(code=2)

    policy = SafetyPolicy(
        allowed_executables=frozenset(a.lower() for a in allow),
        allow_launch=bool(allow) and arm,
        max_duration_s=hours * 3600.0 + 60,
    )
    backend = (
        AgentBackend(port=port, token=token) if live and arm else DryRunBackend()
    )
    trace = out.with_suffix(".trace.jsonl")
    with RecordingBackend(backend, trace) as recording:
        stats = replay_plan(plan, recording, persona=p, speed=speed, policy=policy)
    console.print(
        f"replayed {stats.commands:,} commands in {stats.wall_seconds:.1f}s "
        f"({stats.moves:,} moves, {stats.keys:,} keys) → {trace}"
    )


@app.command()
def score(
    run: Path = typer.Option(..., "--run", exists=True, help="Candidate plan JSON."),
    baseline: Path | None = typer.Option(None, "--baseline", exists=True, help="Reference plan JSON."),
    baseline_seed: int = typer.Option(777, "--baseline-seed", help="Generate a reference run instead."),
    baseline_hours: float = typer.Option(2.0, "--baseline-hours"),
    out: Path | None = typer.Option(None, "--out", help="Write the report JSON."),
) -> None:
    """Score a run against a reference session."""
    cand = load_plan(run)
    if baseline is not None:
        ref = load_plan(baseline)
        source = str(baseline)
    else:
        p = _load_persona(None, baseline_seed)
        ref = SimulationRunner(p, seed=baseline_seed).run(
            day=cand.started_at.date(), duration_s=baseline_hours * 3600.0
        )
        source = f"synthetic-reference(seed={baseline_seed})"

    report = score_plans(cand, ref, baseline_source=source)
    table = Table(title=f"Divergence report — {report.run_id}")
    for col, just in (("feature", "left"), ("n", "right"), ("KS", "right"),
                      ("p", "right"), ("W scaled", "right"), ("median", "right")):
        table.add_column(col, justify=just)  # type: ignore[arg-type]
    for c in report.comparisons:
        table.add_row(
            c.feature, f"{c.n_candidate:,}", f"{c.ks_statistic:.3f}",
            f"{c.ks_pvalue:.4f}", f"{c.wasserstein_scaled:.2f}",
            f"{c.median_candidate:,.1f}",
        )
    console.print(table)
    colour = "green" if report.turing_score >= 78 else "yellow" if report.turing_score >= 62 else "red"
    console.print(
        Panel(
            f"[bold {colour}]{report.turing_score:.1f} / 100[/bold {colour}]  —  {verdict(report.turing_score)}\n"
            + "\n".join(f"• {n}" for n in report.notes),
            title="Turing score",
            border_style=colour,
        )
    )
    if out:
        out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"report written to {out}")


@app.command()
def ingest(
    path: Path = typer.Option(..., "--path", exists=True, help="EVTX, CSV or JSONL file."),
    db: Path = typer.Option(Path("data/telemetry.duckdb"), "--db"),
    fmt: str = typer.Option("auto", "--format", help="auto|evtx|csv|jsonl"),
) -> None:
    """Normalise an event-log export into the DuckDB store."""
    suffix = path.suffix.lower()
    kind = fmt if fmt != "auto" else {"evtx": "evtx", ".evtx": "evtx", ".csv": "csv", ".jsonl": "jsonl"}.get(
        suffix, "jsonl"
    )
    if kind == "evtx":
        events = parse_evtx(path)
    elif kind == "csv":
        events = parse_csv(path)
    else:
        events = parse_jsonl(path)

    with TelemetryStore(db) as store:
        n = store.insert(events)
        summary = store.summary()
    table = Table(title=f"Ingested {n:,} events → {db}")
    table.add_column("channel")
    table.add_column("event id", justify="right")
    table.add_column("count", justify="right")
    for ch, eid, count in summary:
        table.add_row(ch, str(eid), f"{count:,}")
    console.print(table)


@app.command()
def export_telemetry(
    run: Path = typer.Option(..., "--run", exists=True),
    out: Path = typer.Option(Path("runs/telemetry.jsonl"), "--out"),
    seed: int = typer.Option(20260101, "--seed"),
) -> None:
    """Project a plan onto Sysmon-shaped events (for ingestion tests)."""
    plan = load_plan(run)
    p = _load_persona(plan.persona_id, seed)
    events = plan_to_telemetry(plan, p)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for e in events:
            fh.write(e.model_dump_json() + "\n")
    console.print(f"wrote {len(events)} telemetry events → {out}")


class _DryRunResolver(GroundingResolver):
    """Synthetic UIA resolver used only with the dry-run backend."""

    def __init__(self) -> None:
        super().__init__()

    def resolve(
        self,
        backend: object,
        target: TargetSpec,
        *,
        screen: dict[str, int] | None = None,
    ) -> GroundedTarget | None:
        screen_info = dict(screen or self.default_screen)
        elem = {
            "name": target.name or target.label or target.visual_description or "dryrun",
            "left": 100.0,
            "top": 100.0,
            "right": 260.0,
            "bottom": 140.0,
            "width": 160.0,
            "height": 40.0,
            "enabled": True,
            "offscreen": False,
        }
        return GroundedTarget(
            source="uia",
            element=elem,
            screen=screen_info,
            normalised_center=(
                (100.0 + 260.0) / 2.0 / screen_info["width"],
                (100.0 + 140.0) / 2.0 / screen_info["height"],
            ),
            width_px=160.0,
            height_px=40.0,
            matched_text=str(elem["name"]),
        )

    def wait_for_target(
        self,
        backend: object,
        target: TargetSpec,
        *,
        screen: dict[str, int] | None = None,
        timeout_s: float = 0.0,
        poll_s: float = 0.25,
    ) -> GroundedTarget | None:
        return self.resolve(backend, target, screen=screen)


class _DryRunVerifier(ScreenStateVerifier):
    """Synthetic verifier used only with the dry-run backend."""

    def capture_frame(self, backend: object, *, region: object = None) -> None:
        return None

    def verify_transition(
        self,
        backend: object,
        expectation: TransitionExpectation | None = None,
        *,
        before_frame: object = None,
        before_ocr: object = None,
        region: object = None,
    ) -> TransitionResult:
        return TransitionResult(ok=True, status="ok", changed=True)


class _DryRunBackendWithWindow(DryRunBackend):
    """Dry-run backend that reports a plausible active window for validation."""

    def __init__(self, window: str | None = None) -> None:
        super().__init__()
        self._window = window or "dryrun"

    def execute(self, op: str, **args: object) -> dict[str, object]:
        if op == "focus":
            match = str(args.get("match", "")).strip()
            if match:
                self._window = match
        if op == "active_window":
            return {
                "window": {
                    "process": self._window,
                    "title": self._window,
                    "focused": True,
                }
            }
        if op == "windows":
            return {
                "windows": [
                    {
                        "process": self._window,
                        "title": self._window,
                        "focused": True,
                        "width": 1920,
                        "height": 1080,
                    }
                ]
            }
        return super().execute(op, **args)

    def wait_for_window(
        self,
        match: str,
        *,
        timeout_s: float = 5.0,
        poll_s: float = 0.25,
    ) -> dict[str, object] | None:
        self._window = match
        return {"process": match, "title": match, "focused": True, "width": 1920, "height": 1080}

    def wait_for_element(
        self,
        *,
        name: str | None = None,
        automation_id: str | None = None,
        control_type: str | None = None,
        hwnd: int | None = None,
        timeout_s: float = 5.0,
        poll_s: float = 0.25,
    ) -> dict[str, object] | None:
        return {
            "name": name or automation_id or "dryrun",
            "control_type": control_type or "Button",
            "enabled": True,
            "offscreen": False,
        }


def _load_office_workflow(path: Path) -> OfficeWorkflow:
    try:
        return load_workflow(path)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("run-job")
def run_job(
    workflow: Path = typer.Option(..., "--workflow", exists=True, help="JSON office workflow."),
    jobs: Path = typer.Option(..., "--jobs", exists=True, help="CSV/TSV/JSON/JSONL/XLSX/EML job input."),
    persona_id: str | None = typer.Option(None, "--persona", help="Persona id from the cohort."),
    seed: int = typer.Option(20260101, "--seed", help="Persona cohort seed."),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Maximum records to process."),
    live: bool = typer.Option(False, "--live", help="Drive the Windows agent (requires --arm)."),
    arm: bool = typer.Option(False, "--arm", help="Confirm you are on an authorised lab host."),
    allow: list[str] = typer.Option([], "--allow", help="Executable allow-list entry (repeatable)."),
    port: int = typer.Option(8787, "--port", help="Agent TCP port."),
    token: str | None = typer.Option(None, "--token", help="Agent handshake token."),
    kill_switch: Path | None = typer.Option(None, "--kill-switch", help="Abort when this file exists."),
    speed: float = typer.Option(1.0, "--speed", help="Execution speed multiplier (0 = as fast as possible)."),
    pace: bool = typer.Option(False, "--pace", help="Use persona-keystroke and fatigue pacing."),
    local_ocr: bool = typer.Option(False, "--local-ocr", help="Enable local OCR fallback for grounding/verification."),
    out: Path | None = typer.Option(None, "--out", help="Write the run report JSON."),
) -> None:
    """Execute a closed-loop office workflow over structured job records."""
    if live and not arm:
        console.print(
            Panel(
                "Refusing to drive a live host without [bold]--arm[/bold]. "
                "This software sends real mouse and keyboard input; use it only on "
                "systems you own or are explicitly authorised to test.",
                title="Safety interlock",
                border_style="red",
            )
        )
        raise typer.Exit(code=2)
    if not live and arm:
        console.print("[yellow]--arm ignored in dry-run mode (no live input is sent).[/yellow]")

    persona = _load_persona(persona_id, seed)
    office_workflow = _load_office_workflow(workflow)
    try:
        batch = load_jobs(jobs, limit=limit)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if live and arm:
        allowed = frozenset(a.lower() for a in allow)
        allow_launch = bool(allow)
    else:
        # Dry-run never launches processes, so allow workflow-mapped apps to
        # validate the whole plan without weakening the live policy.
        allowed = frozenset(
            {a.lower() for a in allow}
            | {exe.lower() for exe in office_workflow.apps.values()}
        )
        allow_launch = True
    policy = SafetyPolicy(
        allowed_executables=allowed,
        allow_launch=allow_launch,
        kill_switch=kill_switch,
    )
    backend: DryRunBackend | AgentBackend
    resolver: GroundingResolver
    verifier: ScreenStateVerifier
    if live and arm:
        backend = AgentBackend(port=port, token=token)
        ocr = create_default_ocr_engine() if local_ocr else None
        resolver = GroundingResolver(ocr_engine=ocr)
        verifier = ScreenStateVerifier(ocr_engine=ocr)
    else:
        backend = _DryRunBackendWithWindow(office_workflow.window)
        resolver = _DryRunResolver()
        verifier = _DryRunVerifier()

    runner = OfficeTaskRunner(
        backend,
        office_workflow,
        persona=persona,
        resolver=resolver,
        state_verifier=verifier,
        policy=policy,
        pace=PaceConfig(enabled=pace, fatigue_pacing=pace),
        speed=speed,
        strict_templates=True,
    )
    try:
        report = runner.run(batch)
    finally:
        if isinstance(backend, AgentBackend):
            backend.close()

    table = Table(title=f"Office job {report.run_id}", show_header=True)
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("workflow", office_workflow.id)
    table.add_row("backend", "dry-run" if report.dry_run else "windows-agent")
    table.add_row("records", f"{report.processed}/{report.total_records}")
    table.add_row("succeeded", str(report.succeeded))
    table.add_row("failed", str(report.failed))
    table.add_row("aborted", str(report.aborted))
    table.add_row("duration", f"{report.duration_s:.2f}s")
    console.print(table)
    for job in report.jobs:
        if job.status != "ok":
            console.print(f"[red]{job.record_id}: {job.status} — {job.error}[/red]")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"report written to [bold]{out}[/bold]")
    if report.failed or report.aborted:
        raise typer.Exit(code=1)


def _style_status(status: str) -> str:
    if status == "approved":
        return f"[green]{status}[/green]"
    if status == "rejected":
        return f"[red]{status}[/red]"
    return f"[yellow]{status}[/yellow]"


def _print_bundle_next_steps(bundle: MinedBundle, bundle_dir: Path) -> None:
    approved_wfs = [wf.template.template_id for wf in bundle.workflows if wf.approval.is_approved]
    pending_wfs = [
        f"{wf.template.template_id} ({wf.approval.status})"
        for wf in bundle.workflows
        if not wf.approval.is_approved
    ]
    ui_needed = bool(bundle.ui_map.apps)
    ui_approved = (not ui_needed) or bundle.ui_map.approval.is_approved

    if approved_wfs or (ui_needed and ui_approved):
        parts: list[str] = list(approved_wfs)
        if ui_needed and ui_approved:
            parts.append("ui_map.json")
        console.print(f"Approved: [green]{', '.join(parts)}[/green]")

    unapproved_parts: list[str] = list(pending_wfs)
    if ui_needed and not ui_approved:
        unapproved_parts.append(f"ui_map.json ({bundle.ui_map.approval.status})")

    if unapproved_parts:
        console.print(f"Pending: [yellow]{', '.join(unapproved_parts)}[/yellow]")
        if ui_needed and not ui_approved and not pending_wfs:
            cmd = f"mimichost review-mined --path {bundle_dir / 'ui_map.json'} --approve"
        elif ui_needed and ui_approved and len(pending_wfs) == 1:
            tid = next(wf.template.template_id for wf in bundle.workflows if not wf.approval.is_approved)
            cmd = f"mimichost review-mined --path {bundle_dir} --template {tid} --approve"
        else:
            cmd = f"mimichost review-mined --path {bundle_dir} --approve"
        console.print(f"Next step: [bold]{cmd}[/bold]", soft_wrap=True)
    else:
        console.print(f"Next step: [bold]mimichost run-mined --artifacts {bundle_dir}[/bold]", soft_wrap=True)


def _print_mined_summary(bundle: MinedBundle, bundle_dir: Path | None = None) -> None:
    table = Table(title=f"Mined bundle — {bundle.bundle_id}", show_header=True)
    for col, just in (
        ("Template ID", "left"),
        ("Apps", "left"),
        ("Nodes", "right"),
        ("Loops", "right"),
        ("Support", "right"),
        ("Confidence", "right"),
        ("Status", "left"),
    ):
        table.add_column(col, justify=just)  # type: ignore[arg-type]
    for wf in bundle.workflows:
        apps = ", ".join(wf.stats.get("apps", []))
        table.add_row(
            wf.template.template_id,
            apps or "—",
            str(len(wf.template.nodes)),
            str(len(wf.detected_loops)),
            str(wf.support),
            f"{wf.confidence:.2f}",
            _style_status(wf.approval.status),
        )
    console.print(table)
    console.print(
        f"UI map: {bundle.ui_map.total_targets()} target(s) · "
        f"approval status: {_style_status(bundle.ui_map.approval.status)}"
    )
    if bundle_dir is not None:
        _print_bundle_next_steps(bundle, bundle_dir)


def _print_ui_map_table(ui_map: MinedUiMap, path: Path) -> None:
    table = Table(title=f"UI map artifact — {path.name}")
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("apps", ", ".join(sorted(ui_map.apps)) or "—")
    table.add_row("targets", str(ui_map.total_targets()))
    table.add_row("status", ui_map.approval.status)
    table.add_row("reviewer", ui_map.approval.reviewer or "—")
    if ui_map.approval.notes:
        table.add_row("notes", ui_map.approval.notes)
    console.print(table)


@app.command()
def mine(
    traces: list[Path] = typer.Option(..., "--trace", exists=True, help="Session trace JSON/JSONL (repeatable)."),
    out_dir: Path = typer.Option(Path("runs/mined"), "--out-dir", "-o", help="Output directory for JSON artifacts."),
    idle_gap_s: float = typer.Option(30.0, "--idle-gap-s", min=0.1, help="Idle gap (seconds) to split segments."),
    min_workflow_support: int = typer.Option(2, "--min-support", min=1, help="Minimum workflow occurrences."),
    min_node_support: int = typer.Option(2, "--min-node-support", min=1, help="Minimum node occurrences."),
    min_edge_support: int = typer.Option(1, "--min-edge-support", min=1, help="Minimum edge occurrences."),
    min_region_support: int = typer.Option(2, "--min-region-support", min=1, help="Minimum UI target observations."),
    min_sequence_length: int = typer.Option(2, "--min-length", min=1, help="Minimum nodes per workflow."),
    split_on_app: bool = typer.Option(False, "--split-on-app", help="Split segments on app transitions."),
    redact_text: bool = typer.Option(False, "--redact-text", help="Replace typed text with placeholders."),
) -> None:
    """Mine workflow templates and UI regions from authorised session traces."""
    cfg = MiningConfig(
        idle_gap_ms=idle_gap_s * 1000.0,
        min_workflow_support=min_workflow_support,
        min_node_support=min_node_support,
        min_edge_support=min_edge_support,
        min_region_support=min_region_support,
        min_sequence_length=min_sequence_length,
        split_on_app_transition=split_on_app,
        redact_text=redact_text,
    )
    try:
        loaded = load_session_traces(traces)
        bundle = mine_traces(loaded, config=cfg)
    except (ValueError, PermissionError) as exc:
        console.print(Panel(str(exc), title="Mining refused", border_style="red"))
        raise typer.Exit(code=2) from exc

    manifest = save_mined_artifacts(bundle, out_dir)
    _print_mined_summary(bundle, out_dir)
    console.print(f"Artifacts written to [bold]{manifest}[/bold] (status: [yellow]draft[/yellow]).")


@app.command()
def learn(
    traces: list[Path] = typer.Option(
        ..., "--trace", exists=True, help="Authorised session trace JSON/JSONL (repeatable)."
    ),
    workspace: Path = typer.Option(
        Path("runs/learning"),
        "--workspace",
        "-w",
        help="Self-learning workspace directory (trace library, state, current draft).",
    ),
    baseline: Path | None = typer.Option(
        None,
        "--baseline",
        exists=True,
        help="Optional mined bundle used to seed an empty workspace as the initial champion.",
    ),
    validation_fraction: float = typer.Option(
        0.25, "--validation-fraction", min=0.1, max=0.5,
        help="Fraction of sessions held out for validation.",
    ),
    min_improvement: float = typer.Option(
        0.01, "--min-improvement", min=0.0, max=1.0,
        help="Minimum held-out score gain required to replace the current model.",
    ),
    min_validation_score: float = typer.Option(
        0.35, "--min-validation-score", min=0.0, max=1.0,
        help="Minimum absolute held-out score required to stage a candidate.",
    ),
    max_candidates: int = typer.Option(
        24, "--max-candidates", min=1, max=128,
        help="Maximum mining configurations evaluated per cycle.",
    ),
    redact_text: bool = typer.Option(
        True,
        "--redact-text/--no-redact-text",
        help="Redact typed content and character keystrokes before storing learning traces.",
    ),
) -> None:
    """Run one validation-gated self-learning cycle over authorised session traces.

    New traces are added to the workspace library, a challenger is mined on the
    training split, and it replaces the current model only if it improves
    held-out coverage. Promoted models are always staged as drafts and still
    require ``review-mined --approve`` before they can be executed.
    """
    config = LearningConfig(
        validation_fraction=validation_fraction,
        min_improvement=min_improvement,
        min_validation_score=min_validation_score,
        max_candidates=max_candidates,
        redact_text=redact_text,
    )
    try:
        loaded = load_session_traces(traces)
        loop = SelfLearningLoop(
            workspace,
            config=config,
            baseline_bundle=baseline,
        )
        record = loop.run_cycle(loaded)
    except (ValueError, PermissionError, ArtifactValidationError) as exc:
        console.print(Panel(str(exc), title="Learning refused", border_style="red"))
        raise typer.Exit(code=2) from exc

    table = Table(title=f"Self-learning cycle {record.cycle}", show_header=True)
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_row("outcome", record.outcome)
    table.add_row("trace library", str(record.total_traces))
    table.add_row("new traces", str(len(record.new_trace_ids)))
    table.add_row("train sessions", str(len(record.train_sessions)))
    table.add_row("validation sessions", str(len(record.validation_sessions)))
    table.add_row("configurations evaluated", str(record.evaluated_candidates))
    if record.candidate_evaluation is not None:
        ev = record.candidate_evaluation
        table.add_row("candidate score", f"{ev.score:.3f}")
        table.add_row("  sequence coverage", f"{ev.sequence_coverage:.3f}")
        table.add_row("  target coverage", f"{ev.target_coverage:.3f}")
    if record.champion_evaluation is not None:
        table.add_row("champion score", f"{record.champion_evaluation.score:.3f}")
    if record.candidate_digest:
        table.add_row("candidate digest", record.candidate_digest)
    if record.current_path:
        table.add_row("current model", str(workspace / record.current_path))
    if record.candidate_path:
        table.add_row("candidate saved", str(workspace / record.candidate_path))
    if record.archived_previous:
        table.add_row("previous archived", str(workspace / record.archived_previous))
    console.print(table)

    if record.notes:
        console.print(f"[dim]{record.notes}[/dim]")
    if record.approval_required:
        console.print(
            "Next step: [bold]mimichost review-mined --path "
            f"{workspace / 'current'} --approve --reviewer <name>[/bold]",
            soft_wrap=True,
        )
        console.print(
            "The learned model is a draft; it cannot execute until explicitly approved.",
            soft_wrap=True,
        )


@app.command("review-mined")
def review_mined(
    path: Path = typer.Option(
        ...,
        "--path",
        exists=True,
        help="Mined bundle directory, manifest.json, ui_map.json, or workflow JSON.",
    ),
    template_id: str | None = typer.Option(None, "--template", help="Apply decision to one workflow template id."),
    approve: bool = typer.Option(False, "--approve", help="Mark artifact(s) as approved for execution."),
    reject: bool = typer.Option(False, "--reject", help="Mark artifact(s) as rejected."),
    reviewer: str | None = typer.Option(None, "--reviewer", help="Reviewer name/id recorded in approval metadata."),
    note: str = typer.Option("", "--note", help="Review note."),
) -> None:
    """Inspect, approve, or reject mined workflow and UI target map artifacts."""
    if approve and reject:
        raise typer.BadParameter("specify at most one of --approve or --reject")

    kind = _detect_artifact_kind(path)

    if approve or reject:
        status: ApprovalStatus = "approved" if approve else "rejected"
        reviewed_at = datetime.now(timezone.utc).isoformat()
        try:
            updated = update_artifact_approval(
                path,
                status=status,
                reviewer=reviewer,
                reviewed_at=reviewed_at,
                notes=note,
                template_id=template_id,
            )
        except ArtifactValidationError as exc:
            console.print(Panel(str(exc), title="Validation failed", border_style="red"))
            raise typer.Exit(code=2) from exc
        if isinstance(updated, MinedUiMap):
            console.print(
                f"UI map [bold]{path.name}[/bold] marked {_style_status(updated.approval.status)}."
            )
            manifest = path.parent / "manifest.json"
            if path.name == "ui_map.json" and manifest.is_file():
                _print_bundle_next_steps(load_mined_bundle(manifest), path.parent)
            return
        if isinstance(updated, MinedWorkflowArtifact):
            console.print(
                f"Workflow [bold]{updated.template.template_id}[/bold] marked "
                f"{_style_status(updated.approval.status)}."
            )
            wf_manifest = path.parent.parent / "manifest.json" if path.parent.name == "workflows" else None
            if wf_manifest is not None and wf_manifest.is_file():
                _print_bundle_next_steps(load_mined_bundle(wf_manifest), path.parent.parent)
            elif updated.approval.is_approved:
                console.print(f"Next step: [bold]mimichost run-mined --artifacts {path}[/bold]")
            return
        bundle_dir = path if path.is_dir() else path.parent
        _print_mined_summary(updated, bundle_dir)
        return

    if kind == "ui_map":
        try:
            ui_map = load_ui_map_artifact(path)
        except ArtifactValidationError as exc:
            raise typer.BadParameter(str(exc)) from exc
        _print_ui_map_table(ui_map, path)
        manifest = path.parent / "manifest.json"
        if path.name == "ui_map.json" and manifest.is_file():
            _print_bundle_next_steps(load_mined_bundle(manifest), path.parent)
        elif not ui_map.approval.is_approved:
            console.print(f"Next step: [bold]mimichost review-mined --path {path} --approve[/bold]")
        return

    if kind == "workflow":
        try:
            wf = load_workflow_artifact(path)
        except ArtifactValidationError as exc:
            raise typer.BadParameter(str(exc)) from exc
        table = Table(title=f"Workflow artifact — {wf.template.template_id}")
        table.add_column("metric")
        table.add_column("value", justify="right")
        table.add_row("name", wf.template.name)
        table.add_row("nodes", str(len(wf.template.nodes)))
        table.add_row("loops", ", ".join(wf.detected_loops) or "none")
        table.add_row("support", str(wf.support))
        table.add_row("confidence", f"{wf.confidence:.2f}")
        table.add_row("status", wf.approval.status)
        table.add_row("reviewer", wf.approval.reviewer or "—")
        console.print(table)
        wf_manifest = path.parent.parent / "manifest.json" if path.parent.name == "workflows" else None
        if wf_manifest is not None and wf_manifest.is_file():
            _print_bundle_next_steps(load_mined_bundle(wf_manifest), path.parent.parent)
        elif not wf.approval.is_approved:
            console.print(f"Next step: [bold]mimichost review-mined --path {path} --approve[/bold]")
        else:
            console.print(f"Next step: [bold]mimichost run-mined --artifacts {path}[/bold]")
        return

    try:
        bundle = load_mined_bundle(path)
    except ArtifactValidationError as exc:
        raise typer.BadParameter(str(exc)) from exc
    _print_mined_summary(bundle, path if path.is_dir() else path.parent)


@app.command("run-mined")
def run_mined(
    artifacts: Path = typer.Option(..., "--artifacts", exists=True, help="Approved mined bundle dir, manifest, or workflow JSON."),
    ui_map: Path | None = typer.Option(None, "--ui-map", exists=True, help="Optional explicit UI map JSON."),
    template_id: str | None = typer.Option(None, "--template", help="Restrict execution to one template id."),
    persona_id: str | None = typer.Option(None, "--persona", help="Persona id from the cohort."),
    seed: int = typer.Option(20260101, "--seed", help="Cohort seed."),
    run_seed: int | None = typer.Option(None, "--run-seed", help="Overrides the persona-derived RNG seed."),
    day: str | None = typer.Option(None, "--day", help="YYYY-MM-DD (defaults to next workday)."),
    hours: float = typer.Option(0.5, "--hours", "-h", help="Session length in hours."),
    out: Path = typer.Option(Path("runs/mined_plan.json"), "--out", "-o", help="Where to write the plan."),
    speed: float = typer.Option(0.0, "--speed", help="Replay speed after simulation (0 = do not replay)."),
    include_distractions: bool = typer.Option(False, "--distractions", help="Include built-in distraction tasks."),
    live: bool = typer.Option(False, "--live", help="Replay against the Windows agent (requires --arm)."),
    arm: bool = typer.Option(False, "--arm", help="Confirm you are on an authorised lab host."),
    allow: list[str] = typer.Option([], "--allow", help="Executable allow-list entry (repeatable)."),
    port: int = typer.Option(8787, "--port", help="Agent TCP port."),
    token: str | None = typer.Option(None, "--token", help="Agent handshake token."),
) -> None:
    """Simulate and optionally replay approved mined workflows + UI target maps."""
    if live and not arm:
        console.print(
            Panel(
                "Refusing to drive a live host without [bold]--arm[/bold]. "
                "This software sends real mouse and keyboard input; use it only on "
                "systems you own or are explicitly authorised to test.",
                title="Safety interlock",
                border_style="red",
            )
        )
        raise typer.Exit(code=2)

    try:
        catalog = load_mined_catalog(
            artifacts,
            ui_map_path=ui_map,
            template_id=template_id,
            merge_default_ui_map=True,
        )
    except (ApprovalRequiredError, ArtifactValidationError) as exc:
        console.print(Panel(str(exc), title="Approval gate", border_style="red"))
        raise typer.Exit(code=2) from exc

    p = _load_persona(persona_id, seed)
    d = date.fromisoformat(day) if day else _next_workday(p)
    cfg = SimulationConfig(include_distractions=include_distractions)
    runner = SimulationRunner(
        p,
        seed=run_seed,
        config=cfg,
        templates=catalog.templates,
        ui_map=catalog.ui_map,
    )
    plan = runner.run(day=d, duration_s=hours * 3600.0)
    save_plan(plan, out)

    console.print(
        f"Simulated {len(plan.workflow_ids)} approved mined workflow run(s) "
        f"({len(plan.inputs):,} input events, {plan.duration_s / 60:.1f} min) → [bold]{out}[/bold]"
    )

    if speed <= 0:
        return
    policy = SafetyPolicy(
        allowed_executables=frozenset(a.lower() for a in allow),
        allow_launch=bool(allow) and arm,
        max_duration_s=hours * 3600.0 + 60,
    )
    backend = AgentBackend(port=port, token=token) if live and arm else DryRunBackend()
    trace = out.with_suffix(".trace.jsonl")
    with RecordingBackend(backend, trace) as recording:
        stats = replay_plan(plan, recording, persona=p, speed=speed, policy=policy)
    console.print(
        f"replayed {stats.commands:,} commands in {stats.wall_seconds:.1f}s "
        f"({stats.moves:,} moves, {stats.keys:,} keys) → {trace}"
    )


@app.command()
def demo(
    hours: float = typer.Option(2.0, "--hours"),
    out_dir: Path = typer.Option(Path("runs"), "--out-dir"),
    seed: int = typer.Option(20260101, "--seed"),
) -> None:
    """End-to-end demonstration: persona → simulation → score."""
    people = PersonaFactory(seed=seed).cohort(4)
    p = people[0]
    d = _next_workday(p)
    out_dir.mkdir(parents=True, exist_ok=True)

    console.print(_persona_table(people))
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as prog:
        t1 = prog.add_task("Simulating candidate …", total=None)
        cand = SimulationRunner(p, seed=seed + 11).run(day=d, duration_s=hours * 3600)
        prog.update(t1, description="Simulating reference …")
        ref = SimulationRunner(p, seed=seed + 97).run(day=d, duration_s=hours * 3600)
        prog.update(t1, description="Scoring …")
        report = score_plans(cand, ref, baseline_source=f"synthetic-reference(seed={seed + 97})")

    save_plan(cand, out_dir / "candidate.json")
    save_plan(ref, out_dir / "reference.json")
    (out_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    console.print(
        f"[bold]{p.display_name}[/bold] · {len(cand.inputs):,} inputs · "
        f"{len(cand.workflow_ids)} workflows · {cand.duration_s / 3600:.2f} h"
    )
    table = Table(title="Feature comparison")
    for col in ("feature", "KS", "p", "W scaled", "cand median", "ref median"):
        table.add_column(col)
    for c in report.comparisons:
        table.add_row(
            c.feature, f"{c.ks_statistic:.3f}", f"{c.ks_pvalue:.4f}",
            f"{c.wasserstein_scaled:.2f}", f"{c.median_candidate:,.1f}", f"{c.median_reference:,.1f}",
        )
    console.print(table)
    colour = "green" if report.turing_score >= 88 else "yellow" if report.turing_score >= 78 else "red"
    console.print(
        Panel(
            f"[bold {colour}]{report.turing_score:.1f}/100[/bold {colour}] — {verdict(report.turing_score)}",
            border_style=colour,
        )
    )
    console.print(f"artefacts in [bold]{out_dir}/[/bold]")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """Start the dashboard / API server."""
    try:
        import uvicorn
    except ImportError as exc:
        console.print("[red]Install the UI extras: pip install 'mimichost[ui]'[/red]")
        raise typer.Exit(1) from exc
    uvicorn.run("mimichost.server.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    app()
