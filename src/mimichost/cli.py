"""Command-line interface for MimicHost."""

from __future__ import annotations

import contextlib
import json
import sys
from datetime import date, timedelta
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
from mimichost.runner import SimulationRunner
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

# Windows legacy consoles default to code pages such as cp1252, which cannot
# encode the Unicode characters rich renders (spinners, em dashes).  Replace
# unencodable glyphs instead of crashing when output is piped or the code page
# lacks the glyphs.  This is a no-op on UTF-8 capable terminals.
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            with contextlib.suppress(Exception):
                _stream.reconfigure(errors="replace")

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
        allowed_executables=frozenset(
            a.replace("/", "\\").rsplit("\\", 1)[-1].lower() for a in allow
        ),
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
        out.parent.mkdir(parents=True, exist_ok=True)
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
    kind = (
        fmt.lower()
        if fmt.lower() != "auto"
        else {".evtx": "evtx", ".csv": "csv", ".jsonl": "jsonl"}.get(suffix, "jsonl")
    )
    if kind == "evtx":
        events = parse_evtx(path)
    elif kind == "csv":
        events = parse_csv(path)
    elif kind == "jsonl":
        events = parse_jsonl(path)
    else:
        raise typer.BadParameter(f"unknown format {fmt!r} (expected auto, evtx, csv, or jsonl)")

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
    try:
        p = _load_persona(plan.persona_id, seed)
    except typer.BadParameter:
        # ``mimichost demo`` generates a 4-person cohort, which yields different IDs
        # from the default 6-person cohort for the same seed.
        demo_people = PersonaFactory(seed=seed).cohort(4)
        match = next((person for person in demo_people if person.persona_id == plan.persona_id), None)
        if match is None:
            raise
        p = match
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
