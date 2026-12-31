"""Command-line interface for MimicHost."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from mimichost import __version__
from mimichost.actuation import (
    ActuationBackend,
    AgentBackend,
    DryRunBackend,
    RecordingBackend,
    SafetyPolicy,
    canonicalise_executable,
    replay_plan,
)
from mimichost.learning import LearningConfig, LearningCycleRecord, SelfLearningLoop
from mimichost.mining import (
    ApprovalRequiredError,
    ApprovalStatus,
    ArtifactValidationError,
    MinedBundle,
    MinedUiMap,
    MinedWorkflowArtifact,
    MiningConfig,
    load_mined_bundle,
    load_session_trace,
    load_session_traces,
    load_ui_map_artifact,
    load_workflow_artifact,
    mine_traces,
    save_mined_artifacts,
    update_artifact_approval,
)
from mimichost.mining.artifacts import _detect_artifact_kind
from mimichost.models import InputEvent, InputKind, Persona, RunPlan
from mimichost.office import (
    OfficeTaskRunner,
    OfficeWorkflow,
    PaceConfig,
    PopupPolicy,
    RetryPolicy,
    load_jobs,
    load_workflow,
)
from mimichost.perception import (
    GroundedTarget,
    GroundingResolver,
    OcrEngine,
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
from mimichost.settings import (
    ResolvedSettings,
    SettingsError,
    SettingsScope,
    get_setting_value,
    load_settings,
    parse_setting_value,
    reset_settings,
    set_setting_value,
    unset_setting_value,
    validate_settings_file,
)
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
settings_app = typer.Typer(
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
    help="Inspect, update, and validate layered MimicHost settings/preferences.",
)
app.add_typer(settings_app, name="settings")
console = Console()


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _load_cli_settings() -> ResolvedSettings:
    try:
        return load_settings()
    except SettingsError as exc:
        console.print(Panel(str(exc), title="Settings error", border_style="red"))
        raise typer.Exit(code=2) from exc


def _resolve_scope(scope: str) -> SettingsScope:
    norm = scope.strip().lower()
    if norm not in ("user", "project"):
        raise typer.BadParameter(f"scope must be 'user' or 'project', got {scope!r}")
    return norm  # type: ignore[return-value]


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


def _print_learning_record(record: LearningCycleRecord, workspace: Path) -> None:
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


def _auto_ingest_trace(trace_path: Path, workspace: Path) -> LearningCycleRecord:
    """Feed one captured replay trace into the redacted draft-only learning loop."""
    try:
        trace = load_session_trace(trace_path)
        loop = SelfLearningLoop(workspace, config=LearningConfig(redact_text=True))
        record = loop.run_cycle([trace])
    except (ValueError, PermissionError, ArtifactValidationError) as exc:
        console.print(Panel(str(exc), title="Learning refused", border_style="red"))
        raise typer.Exit(code=2) from exc
    _print_learning_record(record, workspace)
    return record


def _executable_name(path: str) -> str:
    return canonicalise_executable(path)


def _replay_safety_policy(
    persona: Persona,
    allow: list[str],
    *,
    live: bool,
    arm: bool,
    hours: float,
) -> SafetyPolicy:
    """Build the replay policy; dry-run validates mapped apps without live risk."""
    requested = {_executable_name(a) for a in allow if a.strip()}
    if live and arm:
        allowed = frozenset(requested)
        allow_launch = bool(allowed)
    else:
        allowed = frozenset(
            requested | {_executable_name(app.executable) for app in persona.apps}
        )
        allow_launch = True
    return SafetyPolicy(
        allowed_executables=allowed,
        allow_launch=allow_launch,
        max_duration_s=hours * 3600.0 + 60,
    )


def _replay_and_record(
    plan: RunPlan,
    persona: Persona,
    *,
    out: Path,
    speed: float,
    policy: SafetyPolicy,
    backend: ActuationBackend,
    session_trace: Path | None,
    learning_workspace: Path | None,
) -> None:
    """Replay a plan, emit an authorised session trace, and optionally learn from it."""
    trace = out.with_suffix(".trace.jsonl")
    session_path = session_trace or out.with_suffix(".session.json")
    with RecordingBackend(
        backend,
        trace,
        session_trace=session_path,
        authorised=True,
        session_id=plan.run_id,
        persona_id=persona.persona_id,
    ) as recording:

        def _before_event(ev: InputEvent, _index: int) -> None:
            recording.set_trace_time(ev.t_ms)
            if (
                ev.kind is InputKind.MOUSE_DOWN
                and ev.label
                and ev.x is not None
                and ev.y is not None
            ):
                recording.record_target_observation(
                    label=ev.label,
                    x=ev.x,
                    y=ev.y,
                    source="heuristic",
                )

        stats = replay_plan(
            plan,
            recording,
            persona=persona,
            speed=speed,
            policy=policy,
            before_event=_before_event,
        )
    console.print(
        f"replayed {stats.commands:,} commands in {stats.wall_seconds:.1f}s "
        f"({stats.moves:,} moves, {stats.keys:,} keys) → {trace}"
    )
    console.print(f"authorised session trace → {session_path}")
    if learning_workspace is not None:
        _auto_ingest_trace(session_path, learning_workspace)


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
    seed: int | None = typer.Option(None, "--seed", help="Generator seed (defaults to settings)."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON instead of a table."),
) -> None:
    """Generate a persona cohort and its communication graph."""
    s = _load_cli_settings().settings
    effective_seed = seed if seed is not None else s.general.default_seed
    people = PersonaFactory(seed=effective_seed).cohort(count)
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
    out: Path | None = typer.Option(
        None,
        "--out",
        "-o",
        help="Output versioned persona profile JSON (defaults to <out_dir>/persona.json).",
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
    fmt: str | None = typer.Option(None, "--format", help="auto|plan|evtx|csv|jsonl"),
    desktop_width: int | None = typer.Option(None, "--desktop-width", min=320),
    desktop_height: int | None = typer.Option(None, "--desktop-height", min=240),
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

    s = _load_cli_settings().settings
    effective_out = out if out is not None else Path(s.general.default_out_dir) / "persona.json"
    effective_fmt = fmt if fmt is not None else s.calibration.default_format
    effective_w = desktop_width if desktop_width is not None else s.calibration.desktop_width
    effective_h = desktop_height if desktop_height is not None else s.calibration.desktop_height

    try:
        profile = fit_persona_from_paths(
            inputs,
            consent_ref=consent_ref,
            acknowledge_consent=acknowledge_consent,
            source_id=source_id,
            persona_id=persona_id,
            fmt=effective_fmt,
            desktop=(effective_w, effective_h),
        )
    except ConsentRequiredError as exc:
        console.print(Panel(str(exc), title="Consent gate", border_style="red"))
        raise typer.Exit(code=2) from exc
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    save_profile(profile, effective_out)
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
    console.print(
        f"profile written to [bold]{effective_out}[/bold] (source_id={profile.provenance.source_id})"
    )


@app.command()
def simulate(
    persona_id: str | None = typer.Option(None, "--persona", help="Persona id from the cohort."),
    profile: Path | None = typer.Option(
        None,
        "--profile",
        exists=True,
        help="Calibrated persona profile JSON (mutually exclusive with --persona).",
    ),
    seed: int | None = typer.Option(None, "--seed", help="Cohort seed (defaults to settings)."),
    run_seed: int | None = typer.Option(None, "--run-seed", help="Overrides the persona-derived RNG seed."),
    day: str | None = typer.Option(None, "--day", help="YYYY-MM-DD (defaults to next workday)."),
    hours: float | None = typer.Option(None, "--hours", "-h", help="Session length in hours."),
    out: Path | None = typer.Option(None, "--out", "-o", help="Where to write the plan."),
    speed: float | None = typer.Option(
        None,
        "--speed",
        help="Replay speed after simulation (0 = skip replay unless trace capture is requested).",
    ),
    distractions: bool | None = typer.Option(
        None,
        "--distractions/--no-distractions",
        help="Include micro-distractions (defaults to settings).",
    ),
    live: bool = typer.Option(False, "--live", help="Replay against the Windows agent (requires --arm)."),
    arm: bool = typer.Option(False, "--arm", help="Confirm you are on an authorised lab host."),
    allow: list[str] = typer.Option([], "--allow", help="Executable allow-list entry (repeatable)."),
    port: int | None = typer.Option(None, "--port", help="Agent TCP port (defaults to settings)."),
    token: str | None = typer.Option(None, "--token", help="Agent handshake token."),
    session_trace: Path | None = typer.Option(
        None,
        "--session-trace",
        help="Structured authorised session trace path (default: <out>.session.json); implies replay.",
    ),
    learning_workspace: Path | None = typer.Option(
        None,
        "--learning-workspace",
        "--learn-workspace",
        help=(
            "Capture an authorised trace and auto-ingest it into this redacted "
            "draft-only learning workspace (implies replay)."
        ),
    ),
) -> None:
    """Simulate a work session and optionally replay it."""
    if profile is not None and persona_id is not None:
        raise typer.BadParameter("pass either --profile or --persona, not both")
    s = _load_cli_settings().settings
    effective_seed = seed if seed is not None else s.general.default_seed
    effective_hours = hours if hours is not None else s.general.default_hours
    effective_out = out if out is not None else Path(s.general.default_out_dir) / "plan.json"
    effective_speed = speed if speed is not None else s.agent.replay_speed
    effective_port = port if port is not None else s.agent.port
    effective_distractions = (
        distractions if distractions is not None else s.general.include_distractions
    )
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
        p = _load_persona(persona_id, effective_seed)
    d = date.fromisoformat(day) if day else _next_workday(p)
    cfg = SimulationConfig(
        desktop=(s.general.desktop_width, s.general.desktop_height),
        include_distractions=effective_distractions,
    )
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as prog:
        task = prog.add_task(f"Simulating {p.display_name} on {d} …", total=None)
        runner = SimulationRunner(p, seed=run_seed, config=cfg)
        plan = runner.run(day=d, duration_s=effective_hours * 3600.0)
        prog.update(task, description="Simulation complete")

    save_plan(plan, effective_out)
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
    table.add_row("plan written", str(effective_out))
    console.print(table)

    capture_requested = session_trace is not None or learning_workspace is not None
    if effective_speed <= 0 and not capture_requested:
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
    if effective_speed < 0:
        raise typer.BadParameter("--speed must be >= 0")
    if live and effective_speed <= 0:
        raise typer.BadParameter("--speed must be > 0 for live replay")

    policy = _replay_safety_policy(p, allow, live=live, arm=arm, hours=effective_hours)
    backend = (
        AgentBackend(port=effective_port, token=token) if live and arm else DryRunBackend()
    )
    _replay_and_record(
        plan,
        p,
        out=effective_out,
        speed=effective_speed,
        policy=policy,
        backend=backend,
        session_trace=session_trace,
        learning_workspace=learning_workspace,
    )


@app.command()
def score(
    run: Path = typer.Option(..., "--run", exists=True, help="Candidate plan JSON."),
    baseline: Path | None = typer.Option(None, "--baseline", exists=True, help="Reference plan JSON."),
    baseline_seed: int | None = typer.Option(None, "--baseline-seed", help="Generate a reference run instead."),
    baseline_hours: float | None = typer.Option(None, "--baseline-hours"),
    out: Path | None = typer.Option(None, "--out", help="Write the report JSON."),
) -> None:
    """Score a run against a reference session."""
    s = _load_cli_settings().settings
    effective_seed = baseline_seed if baseline_seed is not None else s.general.baseline_seed
    effective_hours = baseline_hours if baseline_hours is not None else s.general.default_hours
    cand = load_plan(run)
    if baseline is not None:
        ref = load_plan(baseline)
        source = str(baseline)
    else:
        p = _load_persona(None, effective_seed)
        ref = SimulationRunner(p, seed=effective_seed).run(
            day=cand.started_at.date(), duration_s=effective_hours * 3600.0
        )
        source = f"synthetic-reference(seed={effective_seed})"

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
    db: Path | None = typer.Option(None, "--db", help="DuckDB path (defaults to settings)."),
    fmt: str = typer.Option("auto", "--format", help="auto|evtx|csv|jsonl"),
) -> None:
    """Normalise an event-log export into the DuckDB store."""
    s = _load_cli_settings().settings
    effective_db = db if db is not None else Path(s.general.default_db_path)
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

    with TelemetryStore(effective_db) as store:
        n = store.insert(events)
        summary = store.summary()
    table = Table(title=f"Ingested {n:,} events → {effective_db}")
    table.add_column("channel")
    table.add_column("event id", justify="right")
    table.add_column("count", justify="right")
    for ch, eid, count in summary:
        table.add_row(ch, str(eid), f"{count:,}")
    console.print(table)


@app.command()
def export_telemetry(
    run: Path = typer.Option(..., "--run", exists=True),
    out: Path | None = typer.Option(None, "--out", help="Output JSONL path (defaults to settings)."),
    seed: int | None = typer.Option(None, "--seed", help="Cohort seed (defaults to settings)."),
) -> None:
    """Project a plan onto Sysmon-shaped events (for ingestion tests)."""
    s = _load_cli_settings().settings
    effective_out = out if out is not None else Path(s.general.default_out_dir) / "telemetry.jsonl"
    effective_seed = seed if seed is not None else s.general.default_seed
    plan = load_plan(run)
    p = _load_persona(plan.persona_id, effective_seed)
    events = plan_to_telemetry(plan, p)
    effective_out.parent.mkdir(parents=True, exist_ok=True)
    with effective_out.open("w", encoding="utf-8") as fh:
        for e in events:
            fh.write(e.model_dump_json() + "\n")
    console.print(f"wrote {len(events)} telemetry events → {effective_out}")


class _DryRunResolver(GroundingResolver):
    """Synthetic UIA resolver used only with the dry-run backend."""

    def __init__(
        self,
        *,
        on_resolved: Callable[[GroundedTarget, TargetSpec], None] | None = None,
    ) -> None:
        super().__init__(on_resolved=on_resolved)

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
        resolved = GroundedTarget(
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
        return self._emit_resolved(resolved, target)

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
    seed: int | None = typer.Option(None, "--seed", help="Persona cohort seed (defaults to settings)."),
    limit: int | None = typer.Option(None, "--limit", min=1, help="Maximum records to process."),
    live: bool = typer.Option(False, "--live", help="Drive the Windows agent (requires --arm)."),
    arm: bool = typer.Option(False, "--arm", help="Confirm you are on an authorised lab host."),
    allow: list[str] = typer.Option([], "--allow", help="Executable allow-list entry (repeatable)."),
    port: int | None = typer.Option(None, "--port", help="Agent TCP port (defaults to settings)."),
    token: str | None = typer.Option(None, "--token", help="Agent handshake token."),
    kill_switch: Path | None = typer.Option(None, "--kill-switch", help="Abort when this file exists."),
    speed: float | None = typer.Option(None, "--speed", help="Execution speed multiplier (0 = as fast as possible)."),
    pace: bool | None = typer.Option(None, "--pace/--no-pace", help="Use persona-keystroke and fatigue pacing."),
    local_ocr: bool | None = typer.Option(None, "--local-ocr/--no-local-ocr", help="Enable local OCR fallback for grounding/verification."),
    out: Path | None = typer.Option(None, "--out", help="Write the run report JSON."),
    session_trace: Path | None = typer.Option(
        None,
        "--session-trace",
        help="Emit an authorised structured session trace with grounded target observations.",
    ),
    learning_workspace: Path | None = typer.Option(
        None,
        "--learning-workspace",
        "--learn-workspace",
        help=(
            "Capture an authorised session trace and auto-ingest it into this "
            "redacted draft-only learning workspace."
        ),
    ),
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

    resolved_settings = _load_cli_settings()
    s = resolved_settings.settings
    effective_seed = seed if seed is not None else s.general.default_seed
    effective_port = port if port is not None else s.agent.port
    effective_speed = speed if speed is not None else s.office.speed
    effective_pace = pace if pace is not None else s.office.pace
    if local_ocr is not None:
        effective_local_ocr = local_ocr
    elif resolved_settings.sources.get("office.local_ocr") in ("project", "user"):
        effective_local_ocr = s.office.local_ocr
    else:
        effective_local_ocr = s.office.local_ocr or s.perception.local_ocr

    persona = _load_persona(persona_id, effective_seed)
    office_workflow = _load_office_workflow(workflow)
    try:
        batch = load_jobs(jobs, limit=limit)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if live and arm:
        allowed = frozenset(_executable_name(a) for a in allow if a.strip())
        allow_launch = bool(allowed)
    else:
        # Dry-run never launches processes, so allow workflow-mapped apps to
        # validate the whole plan without weakening the live policy.
        allowed = frozenset(
            {_executable_name(a) for a in allow if a.strip()}
            | {_executable_name(exe) for exe in office_workflow.apps.values()}
        )
        allow_launch = True
    policy = SafetyPolicy(
        allowed_executables=allowed,
        allow_launch=allow_launch,
        kill_switch=kill_switch,
    )
    raw_backend: ActuationBackend
    ocr: OcrEngine | None = None
    if live and arm:
        raw_backend = AgentBackend(port=effective_port, token=token)
        ocr = create_default_ocr_engine() if effective_local_ocr else None
    else:
        raw_backend = _DryRunBackendWithWindow(office_workflow.window)

    recording: RecordingBackend | None = None
    session_path: Path | None = None
    if session_trace is not None or learning_workspace is not None:
        session_path = session_trace or (
            out.with_suffix(".session.json")
            if out is not None
            else Path("runs") / f"{office_workflow.id}.session.json"
        )
        legacy_trace = session_path.with_suffix(".trace.jsonl")
        recording = RecordingBackend(
            raw_backend,
            legacy_trace,
            session_trace=session_path,
            authorised=True,
            session_id=session_path.stem,
            persona_id=persona.persona_id,
        )
        backend: ActuationBackend = recording
    else:
        backend = raw_backend

    resolver: GroundingResolver
    verifier: ScreenStateVerifier
    if live and arm:
        resolver = GroundingResolver(
            ocr_engine=ocr,
            on_resolved=recording.record_perception if recording is not None else None,
        )
        verifier = ScreenStateVerifier(ocr_engine=ocr)
    else:
        resolver = _DryRunResolver(
            on_resolved=recording.record_perception if recording is not None else None
        )
        verifier = _DryRunVerifier()

    runner = OfficeTaskRunner(
        backend,
        office_workflow,
        persona=persona,
        resolver=resolver,
        state_verifier=verifier,
        policy=policy,
        retry=RetryPolicy(max_attempts=s.office.retry_max_attempts),
        popup=PopupPolicy(recover=s.office.popup_recover),
        pace=PaceConfig(enabled=effective_pace, fatigue_pacing=effective_pace),
        speed=effective_speed,
        strict_templates=s.office.strict_templates,
    )
    try:
        report = runner.run(batch)
    finally:
        if recording is not None:
            recording.close()
        elif isinstance(raw_backend, AgentBackend):
            raw_backend.close()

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
    if session_path is not None:
        console.print(f"authorised session trace → {session_path}")
    if learning_workspace is not None and session_path is not None:
        _auto_ingest_trace(session_path, learning_workspace)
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
    out_dir: Path | None = typer.Option(None, "--out-dir", "-o", help="Output directory for JSON artifacts."),
    idle_gap_s: float | None = typer.Option(None, "--idle-gap-s", min=0.1, help="Idle gap (seconds) to split segments."),
    min_workflow_support: int | None = typer.Option(None, "--min-support", min=1, help="Minimum workflow occurrences."),
    min_node_support: int | None = typer.Option(None, "--min-node-support", min=1, help="Minimum node occurrences."),
    min_edge_support: int | None = typer.Option(None, "--min-edge-support", min=1, help="Minimum edge occurrences."),
    min_region_support: int | None = typer.Option(None, "--min-region-support", min=1, help="Minimum UI target observations."),
    min_sequence_length: int | None = typer.Option(None, "--min-length", min=1, help="Minimum nodes per workflow."),
    split_on_app: bool | None = typer.Option(None, "--split-on-app/--no-split-on-app", help="Split segments on app transitions."),
    redact_text: bool | None = typer.Option(None, "--redact-text/--no-redact-text", help="Replace typed text with placeholders (default: true)."),
) -> None:
    """Mine workflow templates and UI regions from authorised session traces."""
    s = _load_cli_settings().settings
    effective_out_dir = out_dir if out_dir is not None else Path(s.general.default_out_dir) / "mined"
    cfg = MiningConfig(
        idle_gap_ms=(idle_gap_s if idle_gap_s is not None else s.mining.idle_gap_s) * 1000.0,
        min_workflow_support=(
            min_workflow_support
            if min_workflow_support is not None
            else s.mining.min_workflow_support
        ),
        min_node_support=(
            min_node_support if min_node_support is not None else s.mining.min_node_support
        ),
        min_edge_support=(
            min_edge_support if min_edge_support is not None else s.mining.min_edge_support
        ),
        min_region_support=(
            min_region_support if min_region_support is not None else s.mining.min_region_support
        ),
        min_sequence_length=(
            min_sequence_length
            if min_sequence_length is not None
            else s.mining.min_sequence_length
        ),
        split_on_app_transition=(
            split_on_app if split_on_app is not None else s.mining.split_on_app_transition
        ),
        redact_text=redact_text if redact_text is not None else s.mining.redact_text,
    )
    try:
        loaded = load_session_traces(traces)
        bundle = mine_traces(loaded, config=cfg)
    except (ValueError, PermissionError) as exc:
        console.print(Panel(str(exc), title="Mining refused", border_style="red"))
        raise typer.Exit(code=2) from exc

    manifest = save_mined_artifacts(bundle, effective_out_dir)
    _print_mined_summary(bundle, effective_out_dir)
    console.print(f"Artifacts written to [bold]{manifest}[/bold] (status: [yellow]draft[/yellow]).")


def _discover_watch_traces(watch_dir: Path, pattern: str) -> list[Path]:
    """Return candidate trace files in ``watch_dir`` excluding legacy op logs."""
    if not watch_dir.is_dir():
        return []
    found: list[Path] = []
    for path in sorted(watch_dir.glob(pattern)):
        if not path.is_file():
            continue
        if path.name.endswith(".trace.jsonl"):
            continue
        if path.suffix.lower() not in (".json", ".jsonl"):
            continue
        found.append(path)
    return found


@app.command()
def learn(
    traces: list[Path] = typer.Option(
        [], "--trace", exists=True, help="Authorised session trace JSON/JSONL (repeatable)."
    ),
    watch: Path | None = typer.Option(
        None,
        "--watch",
        "--watch-dir",
        help="Loop mode: watch a directory and auto-ingest new authorised session traces.",
    ),
    pattern: str = typer.Option(
        "*.json",
        "--pattern",
        help="Glob pattern used in --watch mode (e.g. '*.session.json').",
    ),
    poll_seconds: float = typer.Option(
        2.0,
        "--poll-seconds",
        min=0.0,
        help="Seconds to sleep between directory polls in --watch mode.",
    ),
    max_cycles: int | None = typer.Option(
        None,
        "--max-cycles",
        min=1,
        help="Maximum learning cycles to run in --watch mode (default: run until interrupted).",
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
    redact_text: bool | None = typer.Option(
        None,
        "--redact-text/--no-redact-text",
        help="Redact typed content and character keystrokes before storing learning traces (default: settings).",
    ),
) -> None:
    """Run validation-gated self-learning cycles over authorised session traces.

    New traces are added to the workspace library, a challenger is mined on the
    training split, and it replaces the current model only if it improves
    held-out coverage. Pass ``--watch <dir>`` to run in loop mode and ingest
    traces automatically as they appear. Promoted models are always staged as
    drafts and still require ``review-mined --approve`` before they can be
    executed.
    """
    if not traces and watch is None:
        raise typer.BadParameter("specify at least one --trace or a --watch directory")

    s = _load_cli_settings().settings
    effective_redact_text = redact_text if redact_text is not None else s.mining.redact_text

    config = LearningConfig(
        validation_fraction=validation_fraction,
        min_improvement=min_improvement,
        min_validation_score=min_validation_score,
        max_candidates=max_candidates,
        redact_text=effective_redact_text,
    )
    try:
        loop = SelfLearningLoop(
            workspace,
            config=config,
            baseline_bundle=baseline,
        )
    except (ValueError, PermissionError, ArtifactValidationError) as exc:
        console.print(Panel(str(exc), title="Learning refused", border_style="red"))
        raise typer.Exit(code=2) from exc

    def _run_batch(paths: list[Path]) -> LearningCycleRecord:
        try:
            loaded = load_session_traces(paths)
            record = loop.run_cycle(loaded)
        except (ValueError, PermissionError, ArtifactValidationError) as exc:
            console.print(Panel(str(exc), title="Learning refused", border_style="red"))
            raise typer.Exit(code=2) from exc
        _print_learning_record(record, workspace)
        return record

    cycles_run = 0
    if traces:
        _run_batch(traces)
        cycles_run += 1

    if watch is None:
        return

    watch.mkdir(parents=True, exist_ok=True)
    seen: dict[Path, tuple[int, int]] = {}
    console.print(
        f"Watching [bold]{watch}[/bold] (pattern={pattern!r}, poll={poll_seconds}s) "
        f"→ workspace [bold]{workspace}[/bold]"
    )
    try:
        while max_cycles is None or cycles_run < max_cycles:
            new_paths: list[Path] = []
            for candidate in _discover_watch_traces(watch, pattern):
                try:
                    stat = candidate.stat()
                except OSError:
                    continue
                sig = (stat.st_mtime_ns, stat.st_size)
                resolved = candidate.resolve()
                if seen.get(resolved) == sig:
                    continue
                seen[resolved] = sig
                new_paths.append(candidate)

            if new_paths:
                _run_batch(new_paths)
                cycles_run += 1
                if max_cycles is not None and cycles_run >= max_cycles:
                    break
            elif max_cycles is not None and poll_seconds == 0:
                break

            if max_cycles is None or cycles_run < max_cycles:
                time.sleep(poll_seconds)
    except KeyboardInterrupt:
        console.print(f"[dim]Watch loop stopped after {cycles_run} cycle(s).[/dim]")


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
    seed: int | None = typer.Option(None, "--seed", help="Cohort seed (defaults to settings)."),
    run_seed: int | None = typer.Option(None, "--run-seed", help="Overrides the persona-derived RNG seed."),
    day: str | None = typer.Option(None, "--day", help="YYYY-MM-DD (defaults to next workday)."),
    hours: float = typer.Option(0.5, "--hours", "-h", help="Session length in hours."),
    out: Path | None = typer.Option(None, "--out", "-o", help="Where to write the plan."),
    speed: float | None = typer.Option(
        None,
        "--speed",
        help="Replay speed after simulation (0 = skip replay unless trace capture is requested).",
    ),
    include_distractions: bool = typer.Option(False, "--distractions", help="Include built-in distraction tasks."),
    live: bool = typer.Option(False, "--live", help="Replay against the Windows agent (requires --arm)."),
    arm: bool = typer.Option(False, "--arm", help="Confirm you are on an authorised lab host."),
    allow: list[str] = typer.Option([], "--allow", help="Executable allow-list entry (repeatable)."),
    port: int | None = typer.Option(None, "--port", help="Agent TCP port (defaults to settings)."),
    token: str | None = typer.Option(None, "--token", help="Agent handshake token."),
    session_trace: Path | None = typer.Option(
        None,
        "--session-trace",
        help="Structured authorised session trace path (default: <out>.session.json); implies replay.",
    ),
    learning_workspace: Path | None = typer.Option(
        None,
        "--learning-workspace",
        "--learn-workspace",
        help=(
            "Capture an authorised trace and auto-ingest it into this redacted "
            "draft-only learning workspace (implies replay)."
        ),
    ),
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

    s = _load_cli_settings().settings
    effective_seed = seed if seed is not None else s.general.default_seed
    effective_out = out if out is not None else Path(s.general.default_out_dir) / "mined_plan.json"
    effective_speed = speed if speed is not None else s.agent.replay_speed
    effective_port = port if port is not None else s.agent.port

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

    p = _load_persona(persona_id, effective_seed)
    d = date.fromisoformat(day) if day else _next_workday(p)
    cfg = SimulationConfig(
        desktop=(s.general.desktop_width, s.general.desktop_height),
        include_distractions=include_distractions,
    )
    runner = SimulationRunner(
        p,
        seed=run_seed,
        config=cfg,
        templates=catalog.templates,
        ui_map=catalog.ui_map,
    )
    plan = runner.run(day=d, duration_s=hours * 3600.0)
    save_plan(plan, effective_out)

    console.print(
        f"Simulated {len(plan.workflow_ids)} approved mined workflow run(s) "
        f"({len(plan.inputs):,} input events, {plan.duration_s / 60:.1f} min) → [bold]{effective_out}[/bold]"
    )

    capture_requested = session_trace is not None or learning_workspace is not None
    if effective_speed <= 0 and not capture_requested:
        return
    if effective_speed < 0:
        raise typer.BadParameter("--speed must be >= 0")
    if live and effective_speed <= 0:
        raise typer.BadParameter("--speed must be > 0 for live replay")
    policy = _replay_safety_policy(p, allow, live=live, arm=arm, hours=hours)
    backend = AgentBackend(port=effective_port, token=token) if live and arm else DryRunBackend()
    _replay_and_record(
        plan,
        p,
        out=effective_out,
        speed=effective_speed,
        policy=policy,
        backend=backend,
        session_trace=session_trace,
        learning_workspace=learning_workspace,
    )


@app.command()
def demo(
    hours: float | None = typer.Option(None, "--hours"),
    out_dir: Path | None = typer.Option(None, "--out-dir"),
    seed: int | None = typer.Option(None, "--seed"),
) -> None:
    """End-to-end demonstration: persona → simulation → score."""
    s = _load_cli_settings().settings
    effective_hours = hours if hours is not None else s.general.default_hours
    effective_out_dir = out_dir if out_dir is not None else Path(s.general.default_out_dir)
    effective_seed = seed if seed is not None else s.general.default_seed

    people = PersonaFactory(seed=effective_seed).cohort(4)
    p = people[0]
    d = _next_workday(p)
    effective_out_dir.mkdir(parents=True, exist_ok=True)
    cfg = SimulationConfig(
        desktop=(s.general.desktop_width, s.general.desktop_height),
        include_distractions=s.general.include_distractions,
    )

    console.print(_persona_table(people))
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as prog:
        t1 = prog.add_task("Simulating candidate …", total=None)
        cand = SimulationRunner(p, seed=effective_seed + 11, config=cfg).run(
            day=d, duration_s=effective_hours * 3600
        )
        prog.update(t1, description="Simulating reference …")
        ref = SimulationRunner(p, seed=effective_seed + 97, config=cfg).run(
            day=d, duration_s=effective_hours * 3600
        )
        prog.update(t1, description="Scoring …")
        report = score_plans(
            cand, ref, baseline_source=f"synthetic-reference(seed={effective_seed + 97})"
        )

    save_plan(cand, effective_out_dir / "candidate.json")
    save_plan(ref, effective_out_dir / "reference.json")
    (effective_out_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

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
    console.print(f"artefacts in [bold]{effective_out_dir}/[/bold]")


@app.command()
def serve(
    host: str | None = typer.Option(None, "--host"),
    port: int | None = typer.Option(None, "--port"),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """Start the dashboard / API server."""
    s = _load_cli_settings().settings
    effective_host = host if host is not None else s.server.host
    effective_port = port if port is not None else s.server.port
    try:
        import uvicorn
    except ImportError as exc:
        console.print("[red]Install the UI extras: pip install 'mimichost[ui]'[/red]")
        raise typer.Exit(1) from exc
    uvicorn.run(
        "mimichost.server.app:app",
        host=effective_host,
        port=effective_port,
        reload=reload,
    )


# --------------------------------------------------------------------------- #
# settings subcommands
# --------------------------------------------------------------------------- #


@settings_app.command("show")
def settings_show(
    as_json: bool = typer.Option(False, "--json", help="Emit JSON instead of a table."),
    sources: bool = typer.Option(False, "--sources", help="Show provenance layer column."),
) -> None:
    """Display effective settings merged across defaults, user, and project layers."""
    resolved = _load_cli_settings()
    if as_json:
        payload: dict[str, object] = {"settings": resolved.settings.model_dump(mode="json")}
        if sources:
            payload["sources"] = resolved.sources
            payload["paths"] = {
                "user": resolved.user_path,
                "user_exists": resolved.user_exists,
                "project": resolved.project_path,
                "project_exists": resolved.project_exists,
            }
        console.print_json(json.dumps(payload))
        return

    table = Table(title="MimicHost settings", show_header=True)
    table.add_column("Key")
    table.add_column("Value")
    if sources:
        table.add_column("Source")

    data = resolved.settings.model_dump(mode="json")
    for section, sub in sorted(data.items()):
        if not isinstance(sub, dict):
            continue
        for field_name, val in sorted(sub.items()):
            dotted = f"{section}.{field_name}"
            row = [dotted, "null" if val is None else str(val)]
            if sources:
                row.append(resolved.sources.get(dotted, "default"))
            table.add_row(*row)
    console.print(table)
    if sources:
        user_state = "exists" if resolved.user_exists else "absent"
        proj_label = resolved.project_path or "none discovered"
        proj_state = "exists" if resolved.project_exists else "absent"
        console.print(f"user: [bold]{resolved.user_path}[/bold] ({user_state})", soft_wrap=True)
        console.print(f"project: [bold]{proj_label}[/bold] ({proj_state})", soft_wrap=True)


@settings_app.command("path")
def settings_path() -> None:
    """Print resolved user and project settings file paths."""
    resolved = _load_cli_settings()
    console.print(
        f"user: {resolved.user_path} ({'exists' if resolved.user_exists else 'absent'})",
        soft_wrap=True,
    )
    if resolved.project_path is not None:
        console.print(
            f"project: {resolved.project_path} ({'exists' if resolved.project_exists else 'absent'})",
            soft_wrap=True,
        )
    else:
        console.print("project: (none discovered)")


@settings_app.command("get")
def settings_get(
    key: str = typer.Argument(..., help="Dotted setting key (e.g. general.default_hours)."),
) -> None:
    """Print the effective value of one setting key."""
    resolved = _load_cli_settings()
    try:
        value = get_setting_value(resolved.settings, key)
    except SettingsError as exc:
        console.print(Panel(str(exc), title="Settings error", border_style="red"))
        raise typer.Exit(code=2) from exc
    console.print("null" if value is None else (json.dumps(value) if isinstance(value, bool) else str(value)))


@settings_app.command("set")
def settings_set(
    key: str = typer.Argument(..., help="Dotted setting key (e.g. mining.redact_text)."),
    value: str = typer.Argument(..., help="New value."),
    scope: str = typer.Option("user", "--scope", help="Target layer: user | project."),
) -> None:
    """Validate and persist a setting override into the user or project layer."""
    target_scope = _resolve_scope(scope)
    try:
        parsed = parse_setting_value(key, value)
        target = set_setting_value(key, parsed, scope=target_scope)
    except SettingsError as exc:
        console.print(Panel(str(exc), title="Settings error", border_style="red"))
        raise typer.Exit(code=2) from exc
    console.print(
        f"Set [bold]{key}[/bold] = {parsed!r} in [bold]{target}[/bold] ({target_scope})",
        soft_wrap=True,
    )


@settings_app.command("unset")
def settings_unset(
    key: str = typer.Argument(..., help="Dotted setting key to remove."),
    scope: str = typer.Option("user", "--scope", help="Target layer: user | project."),
) -> None:
    """Remove an override from the user or project settings file."""
    target_scope = _resolve_scope(scope)
    try:
        target, removed = unset_setting_value(key, scope=target_scope)
    except SettingsError as exc:
        console.print(Panel(str(exc), title="Settings error", border_style="red"))
        raise typer.Exit(code=2) from exc
    if removed:
        console.print(f"Removed [bold]{key}[/bold] from [bold]{target}[/bold]", soft_wrap=True)
    else:
        console.print(f"[dim]{key} was not set in {target}[/dim]", soft_wrap=True)


@settings_app.command("reset")
def settings_reset(
    scope: str = typer.Option("user", "--scope", help="Target layer: user | project."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt."),
) -> None:
    """Remove the config file for a layer so built-in defaults apply."""
    target_scope = _resolve_scope(scope)
    if not yes:
        typer.confirm(f"Reset {target_scope} settings to built-in defaults?", abort=True)
    try:
        target, removed = reset_settings(scope=target_scope)
    except SettingsError as exc:
        console.print(Panel(str(exc), title="Settings error", border_style="red"))
        raise typer.Exit(code=2) from exc
    if removed:
        console.print(f"Reset {target_scope} settings (removed [bold]{target}[/bold])", soft_wrap=True)
    else:
        console.print(f"[dim]No {target_scope} settings file at {target}[/dim]", soft_wrap=True)


@settings_app.command("validate")
def settings_validate(
    path: Path | None = typer.Option(None, "--path", exists=True, help="Explicit TOML file to validate."),
) -> None:
    """Validate one TOML file, or all active settings layers."""
    try:
        if path is not None:
            validate_settings_file(path)
            console.print(f"[green]Valid[/green]: {path}", soft_wrap=True)
            return
        resolved = _load_cli_settings()
    except SettingsError as exc:
        console.print(Panel(str(exc), title="Settings validation failed", border_style="red"))
        raise typer.Exit(code=2) from exc
    console.print("[green]Valid[/green]: effective settings loaded cleanly.")
    if resolved.user_exists:
        console.print(f"  • user: {resolved.user_path}", soft_wrap=True)
    if resolved.project_exists and resolved.project_path is not None:
        console.print(f"  • project: {resolved.project_path}", soft_wrap=True)


if __name__ == "__main__":
    app()
