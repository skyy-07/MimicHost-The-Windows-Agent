"""Closed-loop office task execution: observe -> decide -> act -> verify.

The runner executes a declarative :class:`OfficeWorkflow` once per structured
job record.  Every step is grounded through the shared perception stack
(UIA first, then local OCR, then an optional vision endpoint) and pointer
actions use the human-kinematic controller.  Failures are bounded and
fail-closed:

* pre-action failures (focus loss, missing target, slow window/element) are
  retried up to ``max_attempts`` with exponential backoff;
* once an action has been performed, verification failures never re-submit it
  unless ``retry_action_on_verification_failure`` is explicitly enabled;
* unexpected dialogs are dismissed only through an allow-list of safe buttons
  and never when the dialog matches a dangerous pattern;
* the safety policy's kill switch, launch allow-list, duration and event limits
  are checked throughout.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from mimichost.actuation import (
    ActuationBackend,
    AgentError,
    DryRunBackend,
    SafetyPolicy,
)
from mimichost.kinematics import KeyboardModel, KeyEvent
from mimichost.models import Persona, Seeded
from mimichost.office.jobs import (
    JobBatch,
    JobRecord,
    TemplateRenderError,
    load_jobs,
)
from mimichost.office.workflow import OfficeStep, OfficeWorkflow, StepKind
from mimichost.perception import (
    GroundedPointerController,
    GroundedTarget,
    GroundingResolver,
    ScreenshotFrame,
    ScreenStateVerifier,
    TargetSpec,
    TransitionExpectation,
    TransitionResult,
    create_default_ocr_engine,
)
from mimichost.persona import PersonaFactory
from mimichost.persona.circadian import CircadianEngine

__all__ = [
    "JobResult",
    "Observation",
    "OfficeTaskRunner",
    "PaceConfig",
    "PopupPolicy",
    "RetryPolicy",
    "RunReport",
    "StepResult",
]

_KEY_ALIASES: dict[str, str] = {
    " ": "space",
    "\n": "enter",
    "\r": "enter",
    "\t": "tab",
    "\b": "backspace",
}

_RETRYABLE_VERIFY_STATUSES = frozenset(
    {"loading_timeout", "capture_unavailable", "perception_error", "expected_text_missing", "no_change"}
)


def _normalise_key(name: str) -> str:
    return _KEY_ALIASES.get(name, name)


class RetryPolicy(BaseModel):
    """Bounded retry/backoff controls for step execution."""

    model_config = ConfigDict(extra="forbid")

    max_attempts: int = Field(default=3, ge=1, le=20)
    backoff_s: float = Field(default=0.25, ge=0.0)
    backoff_multiplier: float = Field(default=2.0, ge=1.0)
    max_backoff_s: float = Field(default=5.0, ge=0.0)
    retry_action_on_verification_failure: bool = False


class PopupPolicy(BaseModel):
    """Safe handling of unexpected modal dialogs."""

    model_config = ConfigDict(extra="forbid")

    recover: bool = True
    safe_buttons: tuple[str, ...] = ("Continue", "OK", "Close", "Dismiss")
    dangerous_patterns: tuple[str, ...] = (
        "save changes",
        "delete",
        "overwrite",
        "replace",
        "are you sure",
        "confirm",
        "sign in",
        "log in",
        "login",
        "session expired",
        "password",
        "credential",
        "payment",
        "purchase",
        "security warning",
        "terms",
        "consent",
    )
    max_dismissals_per_step: int = Field(default=2, ge=0, le=10)
    settle_s: float = Field(default=0.15, ge=0.0)


class PaceConfig(BaseModel):
    """Optional human-cadence execution controls."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    fatigue_pacing: bool = True
    step_pause_s: float = Field(default=0.0, ge=0.0)


class StepResult(BaseModel):
    """Outcome of one workflow step for one job record."""

    step_id: str
    kind: str
    status: Literal["ok", "failed", "aborted", "skipped"]
    attempts: int = 1
    elapsed_s: float = 0.0
    error: str = ""
    label: str = ""
    target_source: str | None = None
    matched_text: str = ""
    transition_status: str | None = None
    popups_dismissed: int = 0
    output: dict[str, Any] = Field(default_factory=dict)


class JobResult(BaseModel):
    """Outcome of executing the workflow for one structured job record."""

    record_id: str
    status: Literal["ok", "failed", "aborted"]
    started_at: datetime
    finished_at: datetime
    steps: tuple[StepResult, ...] = ()
    error: str = ""

    @property
    def duration_s(self) -> float:
        return max(0.0, (self.finished_at - self.started_at).total_seconds())


class RunReport(BaseModel):
    """Serializable report for a batch run."""

    run_id: str
    workflow_id: str
    job_source: str
    backend: str
    dry_run: bool
    started_at: datetime
    finished_at: datetime
    total_records: int
    processed: int
    succeeded: int
    failed: int
    aborted: int
    jobs: tuple[JobResult, ...] = ()

    @property
    def duration_s(self) -> float:
        return max(0.0, (self.finished_at - self.started_at).total_seconds())


@dataclass(slots=True)
class Observation:
    """Pre-action snapshot from the backend."""

    active_window: dict[str, Any] | None
    window_match: str | None
    focused: bool | None
    before_frame: ScreenshotFrame | None


class _StepFailure(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool,
        transition_status: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.transition_status = transition_status


class _AbortJob(RuntimeError):
    pass


def _unwrap_backend(backend: ActuationBackend) -> ActuationBackend:
    seen: set[int] = set()
    current = backend
    while hasattr(current, "inner") and id(current) not in seen:
        seen.add(id(current))
        inner = current.inner
        if not isinstance(inner, ActuationBackend):
            break
        current = inner
    return current


class OfficeTaskRunner:
    """Execute structured office jobs through a live or dry-run backend."""

    def __init__(
        self,
        backend: ActuationBackend,
        workflow: OfficeWorkflow,
        *,
        persona: Persona | None = None,
        resolver: GroundingResolver | None = None,
        state_verifier: ScreenStateVerifier | None = None,
        policy: SafetyPolicy | None = None,
        retry: RetryPolicy | None = None,
        popup: PopupPolicy | None = None,
        pace: PaceConfig | None = None,
        speed: float = 1.0,
        seed: int | None = None,
        strict_templates: bool = True,
        include_local_ocr: bool = False,
    ) -> None:
        if speed < 0:
            raise ValueError("speed must be >= 0")
        self.backend = backend
        self.workflow = workflow
        self.persona = persona or PersonaFactory(seed=20260101).create(
            persona_id="P-OFFICE",
            display_name="Office Runner",
        )
        self.policy = policy or SafetyPolicy()
        self.retry = retry or RetryPolicy()
        self.popup = popup or PopupPolicy()
        self.pace = pace or PaceConfig()
        self.speed = speed
        self.strict_templates = strict_templates
        self.seed = seed

        local_ocr = None
        if resolver is None and include_local_ocr:
            local_ocr = create_default_ocr_engine()
        self.resolver = resolver or GroundingResolver(ocr_engine=local_ocr)
        self.state_verifier = state_verifier
        if (
            self.state_verifier is None
            and (self.resolver.ocr_engine is not None or self.resolver.vision_client is not None)
        ):
            self.state_verifier = ScreenStateVerifier(
                ocr_engine=self.resolver.ocr_engine,
                vision_client=self.resolver.vision_client,
            )

        self._keyboard_persona = self.persona.model_copy(update={"typo_rate": 0.0})
        self._rng = Seeded(self.seed if self.seed is not None else self.persona.seed)
        self._keyboard = KeyboardModel(
            self._keyboard_persona,
            self._rng.stream("office_keyboard"),
        )
        self._controller = GroundedPointerController(
            persona=self.persona,
            resolver=self.resolver,
            seed=self.seed,
            policy=self.policy,
            state_verifier=None,
        )

        self.executables: dict[str, str] = {
            app.kind.value: app.executable for app in self.persona.apps
        }
        self.executables.update(workflow.apps)

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def run(
        self,
        source: JobBatch | str | Path | list[JobRecord],
        *,
        run_id: str | None = None,
        limit: int | None = None,
    ) -> RunReport:
        """Execute the workflow for every record in ``source``."""
        if isinstance(source, JobBatch):
            batch = source
        elif isinstance(source, (str, Path)):
            batch = load_jobs(source, limit=limit)
        else:
            records = tuple(source)
            batch = JobBatch(records=records, source="", fmt="memory")

        started_at = datetime.now(timezone.utc)
        jobs: list[JobResult] = []
        for record in batch.records:
            result = self.execute_job(record)
            jobs.append(result)
            if result.status == "aborted":
                break
        finished_at = datetime.now(timezone.utc)
        return RunReport(
            run_id=run_id or f"job-{uuid.uuid4().hex[:12]}",
            workflow_id=self.workflow.id,
            job_source=batch.source,
            backend=type(self.backend).__name__,
            dry_run=isinstance(_unwrap_backend(self.backend), DryRunBackend),
            started_at=started_at,
            finished_at=finished_at,
            total_records=len(batch.records),
            processed=len(jobs),
            succeeded=sum(1 for j in jobs if j.status == "ok"),
            failed=sum(1 for j in jobs if j.status == "failed"),
            aborted=sum(1 for j in jobs if j.status == "aborted"),
            jobs=tuple(jobs),
        )

    def execute_job(self, record: JobRecord) -> JobResult:
        self.backend.record_task_boundary(label=record.record_id)
        started_at = datetime.now(timezone.utc)
        started_mono = time.monotonic()
        steps_out: list[StepResult] = []
        status: Literal["ok", "failed", "aborted"] = "ok"
        error = ""
        try:
            for step in self.workflow.steps:
                self.policy.check_aborted()
                self._check_policy_limits(started_mono)
                step_result = self.execute_step(record, step)
                steps_out.append(step_result)
                if step_result.status == "aborted":
                    status = "aborted"
                    error = step_result.error
                    break
                if step_result.status == "failed":
                    status = "failed"
                    error = error or f"step {step_result.step_id} failed: {step_result.error}"
                    if not step.continue_on_error:
                        break
                elif step_result.status == "ok" and self.pace.step_pause_s > 0:
                    self._delay(self.pace.step_pause_s)
        except KeyboardInterrupt:
            status = "aborted"
            error = "kill switch file present"
        except _AbortJob as exc:
            status = "aborted"
            error = str(exc)
        return JobResult(
            record_id=record.record_id,
            status=status,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc),
            steps=tuple(steps_out),
            error=error,
        )

    def _check_policy_limits(self, started_mono: float) -> None:
        if time.monotonic() - started_mono > self.policy.max_duration_s:
            raise _AbortJob("policy max_duration_s exceeded")
        if self.backend.stats.commands > self.policy.max_events:
            raise _AbortJob("policy max_events exceeded")

    # ------------------------------------------------------------------ #
    # one step: observe -> decide -> act -> verify
    # ------------------------------------------------------------------ #
    def execute_step(self, record: JobRecord, step: OfficeStep) -> StepResult:
        started = time.monotonic()
        try:
            rendered = step.render(record, strict=self.strict_templates)
        except TemplateRenderError as exc:
            return StepResult(
                step_id=step.id,
                kind=step.kind.value,
                status="failed",
                attempts=0,
                elapsed_s=time.monotonic() - started,
                error=f"template_error: {exc}",
                label=step.label,
            )

        max_attempts = step.max_attempts or self.retry.max_attempts
        attempts = 0
        popups_dismissed = 0
        label = rendered.label or rendered.id
        for attempt in range(1, max_attempts + 1):
            attempts = attempt
            try:
                self.policy.check_aborted()
                observation = self.observe(backend=self.backend, step=rendered)
                target = self._decide_for_step(self.backend, rendered)
                fatigue = self._current_fatigue()
                output = self.act(
                    backend=self.backend,
                    step=rendered,
                    observation=observation,
                    target=target,
                    fatigue=fatigue,
                )
                transition, dismissed = self.verify(
                    backend=self.backend,
                    step=rendered,
                    before_frame=observation.before_frame,
                    fatigue=fatigue,
                )
                popups_dismissed += dismissed
                if transition is not None and not transition.ok:
                    if transition.status == "unexpected_dialog":
                        raise _StepFailure(
                            "blocked_dialog",
                            transition.message or "unexpected dialog could not be dismissed",
                            retryable=False,
                            transition_status=transition.status,
                        )
                    retryable = (
                        self.retry.retry_action_on_verification_failure
                        and transition.status in _RETRYABLE_VERIFY_STATUSES
                    )
                    raise _StepFailure(
                        "verification_failed",
                        transition.message or transition.status,
                        retryable=retryable,
                        transition_status=transition.status,
                    )
                return StepResult(
                    step_id=rendered.id,
                    kind=rendered.kind.value,
                    status="ok",
                    attempts=attempts,
                    elapsed_s=time.monotonic() - started,
                    label=label,
                    target_source=(
                        target.source if target is not None else output.get("target_source")
                    ),
                    matched_text=(
                        target.matched_text if target is not None else output.get("matched_text", "")
                    ),
                    transition_status=transition.status if transition is not None else None,
                    popups_dismissed=popups_dismissed,
                    output=output,
                )
            except KeyboardInterrupt:
                raise
            except _StepFailure as exc:
                if exc.retryable and attempt < max_attempts:
                    self._backoff(attempt)
                    continue
                return StepResult(
                    step_id=rendered.id,
                    kind=rendered.kind.value,
                    status="failed",
                    attempts=attempts,
                    elapsed_s=time.monotonic() - started,
                    error=f"{exc.code}: {exc.message}",
                    label=label,
                    transition_status=exc.transition_status,
                    popups_dismissed=popups_dismissed,
                )
            except PermissionError as exc:
                return StepResult(
                    step_id=rendered.id,
                    kind=rendered.kind.value,
                    status="failed",
                    attempts=attempts,
                    elapsed_s=time.monotonic() - started,
                    error=f"policy_denied: {exc}",
                    label=label,
                    popups_dismissed=popups_dismissed,
                )
            except AgentError as exc:
                message = str(exc)
                non_retryable = any(
                    marker in message.lower()
                    for marker in ("disabled", "allow-list", "handshake", "token", "unknown op")
                )
                if not non_retryable and attempt < max_attempts:
                    self._backoff(attempt)
                    continue
                return StepResult(
                    step_id=rendered.id,
                    kind=rendered.kind.value,
                    status="failed",
                    attempts=attempts,
                    elapsed_s=time.monotonic() - started,
                    error=f"agent_error: {message}",
                    label=label,
                    popups_dismissed=popups_dismissed,
                )
            except Exception as exc:
                return StepResult(
                    step_id=rendered.id,
                    kind=rendered.kind.value,
                    status="failed",
                    attempts=attempts,
                    elapsed_s=time.monotonic() - started,
                    error=f"unexpected_error: {type(exc).__name__}: {exc}",
                    label=label,
                    popups_dismissed=popups_dismissed,
                )
        return StepResult(
            step_id=rendered.id,
            kind=rendered.kind.value,
            status="failed",
            attempts=attempts,
            elapsed_s=time.monotonic() - started,
            error="exhausted retries",
            label=label,
            popups_dismissed=popups_dismissed,
        )

    def observe(self, *, backend: ActuationBackend, step: OfficeStep) -> Observation:
        """Observe window focus and capture a pre-action frame if needed."""
        window_match = step.window if step.window is not None else self.workflow.window
        if step.kind in {
            StepKind.LAUNCH,
            StepKind.FOCUS,
            StepKind.WAIT_WINDOW,
            StepKind.WAIT,
        }:
            window_match = None

        active_window: dict[str, Any] | None = None
        try:
            active_resp = backend.active_window()
            raw_active = active_resp.get("window")
            if isinstance(raw_active, dict):
                active_window = dict(raw_active)
        except Exception as exc:
            raise _StepFailure(
                "observation_failed",
                f"active_window failed: {type(exc).__name__}: {exc}",
                retryable=True,
            ) from exc

        focused: bool | None = None
        if window_match:
            self._ensure_focus(backend, window_match, step)
            focused = True

        before_frame: ScreenshotFrame | None = None
        if self.state_verifier is not None:
            try:
                before_frame = self.state_verifier.capture_frame(backend)
            except Exception:
                before_frame = None
        return Observation(
            active_window=active_window,
            window_match=window_match,
            focused=focused,
            before_frame=before_frame,
        )

    def _ensure_focus(self, backend: ActuationBackend, match: str, step: OfficeStep) -> None:
        try:
            if backend.verify_focus(match, retries=0):
                return
        except Exception as exc:
            raise _StepFailure(
                "focus_lost",
                f"focus check failed: {type(exc).__name__}: {exc}",
                retryable=True,
            ) from exc
        try:
            backend.focus(match)
        except Exception as exc:
            raise _StepFailure(
                "focus_lost",
                f"focus({match!r}) failed: {type(exc).__name__}: {exc}",
                retryable=True,
            ) from exc
        try:
            if backend.verify_focus(match, retries=1, delay_s=min(0.2, max(0.01, step.poll_s))):
                return
        except Exception as exc:
            raise _StepFailure(
                "focus_lost",
                f"focus verification failed: {type(exc).__name__}: {exc}",
                retryable=True,
            ) from exc
        raise _StepFailure(
            "focus_lost",
            f"window {match!r} did not gain focus",
            retryable=True,
        )

    def _decide_for_step(
        self,
        backend: ActuationBackend,
        step: OfficeStep,
    ) -> GroundedTarget | None:
        needs_target = step.kind is StepKind.CLICK or (
            step.kind in {StepKind.SCROLL, StepKind.TYPE_TEXT} and step.target is not None
        )
        if not needs_target:
            return None
        return self.decide(backend, step)

    def decide(self, backend: ActuationBackend, step: OfficeStep) -> GroundedTarget:
        """Resolve the step's target through UIA, local OCR, or vision."""
        if step.target is None:
            raise _StepFailure("invalid_step", "target is required", retryable=False)
        spec = step.target.to_spec()
        try:
            resolved = self.resolver.wait_for_target(
                backend,
                spec,
                timeout_s=step.timeout_s,
                poll_s=step.poll_s,
            )
        except Exception as exc:
            raise _StepFailure(
                "perception_error",
                f"target resolution failed: {type(exc).__name__}: {exc}",
                retryable=True,
            ) from exc
        if resolved is None:
            label = spec.label or spec.name or spec.visual_description or spec.automation_id or "?"
            raise _StepFailure(
                "target_not_found",
                f"target {label!r} could not be resolved",
                retryable=True,
            )
        return resolved

    def act(
        self,
        *,
        backend: ActuationBackend,
        step: OfficeStep,
        observation: Observation,
        target: GroundedTarget | None,
        fatigue: float,
    ) -> dict[str, Any]:
        """Perform the concrete action for one rendered step."""
        kind = step.kind
        if kind is StepKind.LAUNCH:
            return self._act_launch(backend, step)
        if kind is StepKind.FOCUS:
            return self._act_focus(backend, step)
        if kind is StepKind.CLICK:
            return self._act_click(backend, step, target, fatigue)
        if kind is StepKind.INVOKE:
            return self._act_invoke(backend, step, fatigue)
        if kind is StepKind.SET_TEXT:
            return self._act_set_text(backend, step, fatigue)
        if kind is StepKind.TYPE_TEXT:
            return self._act_type_text(backend, step, target, fatigue)
        if kind is StepKind.PRESS_KEY:
            key = _normalise_key(step.key or "")
            if not key:
                raise _StepFailure("invalid_step", "press_key requires key", retryable=False)
            self._safe_key(backend, key, down=True)
            self._safe_key(backend, key, down=False)
            return {"key": key}
        if kind is StepKind.HOTKEY:
            return self._act_hotkey(backend, step)
        if kind is StepKind.WAIT:
            self._delay(step.seconds)
            return {"seconds": step.seconds}
        if kind is StepKind.WAIT_WINDOW:
            match = step.match or step.window or self.workflow.window or ""
            try:
                win = backend.wait_for_window(
                    match, timeout_s=step.timeout_s, poll_s=step.poll_s
                )
            except Exception as exc:
                raise _StepFailure(
                    "window_error",
                    f"wait_for_window failed: {type(exc).__name__}: {exc}",
                    retryable=True,
                ) from exc
            if win is None:
                raise _StepFailure(
                    "window_not_found",
                    f"window matching {match!r} did not appear",
                    retryable=True,
                )
            return {"window": win}
        if kind is StepKind.WAIT_ELEMENT:
            return self._act_wait_element(backend, step)
        if kind is StepKind.VERIFY:
            if self.state_verifier is None:
                raise _StepFailure(
                    "perception_unavailable",
                    "verify step requires a state verifier",
                    retryable=False,
                )
            return {}
        if kind is StepKind.SCROLL:
            return self._act_scroll(backend, step, target, fatigue)
        raise _StepFailure("invalid_step", f"unsupported step kind {kind.value}", retryable=False)

    def verify(
        self,
        *,
        backend: ActuationBackend,
        step: OfficeStep,
        before_frame: ScreenshotFrame | None,
        fatigue: float,
    ) -> tuple[TransitionResult | None, int]:
        """Verify post-action state and safely dismiss allow-listed dialogs."""
        if self.state_verifier is None:
            return None, 0
        if step.expect is not None:
            expectation = step.expect.to_expectation()
        else:
            expectation = TransitionExpectation(
                timeout_s=min(step.timeout_s, 2.0),
                poll_s=step.poll_s,
            )
        dismissed_total = 0
        while True:
            try:
                result = self.state_verifier.verify_transition(
                    backend,
                    expectation,
                    before_frame=before_frame if step.expect is not None else None,
                )
            except Exception as exc:
                result = TransitionResult(
                    ok=False,
                    status="perception_error",
                    message=f"verification failed: {type(exc).__name__}: {exc}",
                )
            if result.ok:
                return result, dismissed_total
            if (
                result.status == "unexpected_dialog"
                and self.popup.recover
                and dismissed_total < self.popup.max_dismissals_per_step
                and self._dismiss_popup(backend, result, fatigue)
            ):
                dismissed_total += 1
                continue
            return result, dismissed_total

    def _dismiss_popup(
        self,
        backend: ActuationBackend,
        result: TransitionResult,
        fatigue: float,
    ) -> bool:
        dialogs = [f for f in result.findings if f.kind == "dialog"]
        if not dialogs:
            return False
        parts = [f"{finding.label} {finding.text}" for finding in dialogs]
        if result.ocr_result is not None and result.ocr_result.full_text:
            parts.append(result.ocr_result.full_text)
        text = " ".join(parts).lower()
        if any(pattern.lower() in text for pattern in self.popup.dangerous_patterns):
            return False
        dialog_hwnd: int | None = None
        try:
            active_resp = backend.active_window()
        except Exception:
            return False
        raw_win = active_resp.get("window") if isinstance(active_resp, dict) else None
        if isinstance(raw_win, dict):
            raw_handle = raw_win.get("hwnd")
            if raw_handle is None:
                raw_handle = raw_win.get("handle")
            if isinstance(raw_handle, int) and not isinstance(raw_handle, bool) and raw_handle != 0:
                dialog_hwnd = raw_handle
        for button in self.popup.safe_buttons:
            try:
                resp = backend.ui_invoke(name=button, hwnd=dialog_hwnd, exact_name=True)
            except Exception:
                resp = {}
            if isinstance(resp, dict) and (
                resp.get("invoked") is True or resp.get("method") not in (None, "none")
            ):
                self._delay(self.popup.settle_s)
                return True
            try:
                target = self.resolver.resolve(
                    backend,
                    TargetSpec(
                        name=button,
                        label=button,
                        hwnd=dialog_hwnd,
                        min_match_score=0.9,
                    ),
                )
            except Exception:
                target = None
            if (
                target is not None
                and target.matched_text.strip().lower() == button.strip().lower()
            ):
                click = self._controller.click_target(
                    backend,
                    target,
                    speed=self.speed,
                    fatigue=fatigue,
                )
                if click.ok:
                    self._delay(self.popup.settle_s)
                    return True
        return False

    # ------------------------------------------------------------------ #
    # action helpers
    # ------------------------------------------------------------------ #
    def _act_launch(self, backend: ActuationBackend, step: OfficeStep) -> dict[str, Any]:
        executable = step.executable
        if not executable and step.app:
            executable = self.executables.get(step.app, step.app if step.app.lower().endswith(".exe") else None)
        if not executable:
            raise _StepFailure(
                "no_executable",
                f"no executable mapped for app {step.app!r}",
                retryable=False,
            )
        try:
            self.policy.check_launch(executable)
        except PermissionError as exc:
            raise _StepFailure("policy_denied", str(exc), retryable=False) from exc
        try:
            backend.launch(executable, step.arguments)
        except Exception as exc:
            raise _StepFailure(
                "launch_failed",
                f"launch({executable!r}) failed: {type(exc).__name__}: {exc}",
                retryable=False,
            ) from exc
        output: dict[str, Any] = {"executable": executable}
        if step.match:
            try:
                win = backend.wait_for_window(
                    step.match, timeout_s=step.timeout_s, poll_s=step.poll_s
                )
            except Exception as exc:
                raise _StepFailure(
                    "window_error",
                    f"wait_for_window failed: {type(exc).__name__}: {exc}",
                    retryable=False,
                ) from exc
            if win is None:
                raise _StepFailure(
                    "window_not_found",
                    f"window matching {step.match!r} did not appear after launch",
                    retryable=False,
                )
            output["window"] = win
        return output

    def _act_focus(self, backend: ActuationBackend, step: OfficeStep) -> dict[str, Any]:
        match = step.match or ""
        try:
            backend.focus(match)
        except Exception as exc:
            raise _StepFailure(
                "focus_lost",
                f"focus({match!r}) failed: {type(exc).__name__}: {exc}",
                retryable=True,
            ) from exc
        try:
            focused = backend.verify_focus(match, retries=1, delay_s=min(0.2, max(0.01, step.poll_s)))
        except Exception as exc:
            raise _StepFailure(
                "focus_lost",
                f"focus verification failed: {type(exc).__name__}: {exc}",
                retryable=True,
            ) from exc
        if not focused:
            raise _StepFailure("focus_lost", f"window {match!r} did not gain focus", retryable=True)
        return {"focused": match}

    def _act_click(
        self,
        backend: ActuationBackend,
        step: OfficeStep,
        target: GroundedTarget | None,
        fatigue: float,
    ) -> dict[str, Any]:
        if target is None:
            raise _StepFailure("target_not_found", "click target was not resolved", retryable=True)
        click = self._controller.click_target(
            backend,
            target,
            button=step.button,
            double=step.double,
            speed=self.speed,
            fatigue=fatigue,
            trajectory=step.trajectory,
        )
        if not click.ok:
            raise _StepFailure(
                "click_failed",
                click.error or "click failed",
                retryable=False,
            )
        return {
            "target_source": target.source,
            "matched_text": target.matched_text,
            "clicks": len(click.clicks),
            "moves": len(click.move.normalised_points) if click.move is not None else 0,
        }

    def _act_invoke(
        self,
        backend: ActuationBackend,
        step: OfficeStep,
        fatigue: float,
    ) -> dict[str, Any]:
        if step.target is None:
            raise _StepFailure("invalid_step", "invoke requires target", retryable=False)
        selector = step.target
        name = selector.name or selector.label
        try:
            resp = backend.ui_invoke(
                name=name,
                automation_id=selector.automation_id,
                control_type=selector.control_type,
                hwnd=selector.hwnd,
            )
            invoked = bool(resp.get("invoked", False)) or resp.get("method") not in (None, "none")
        except Exception:
            resp = {}
            invoked = False
        if invoked:
            return {
                "invoked": True,
                "method": resp.get("method", "invoke"),
                "target_source": "uia",
                "matched_text": name or "",
            }
        if not step.fallback_to_pointer:
            raise _StepFailure(
                "ui_invoke_failed",
                f"ui_invoke failed for {name!r}",
                retryable=True,
            )
        try:
            target = self.resolver.resolve(backend, selector.to_spec())
        except Exception as exc:
            raise _StepFailure(
                "perception_error",
                f"fallback resolution failed: {type(exc).__name__}: {exc}",
                retryable=True,
            ) from exc
        if target is None:
            raise _StepFailure(
                "target_not_found",
                f"ui_invoke fallback target {name or selector.label!r} not found",
                retryable=True,
            )
        click = self._controller.click_target(
            backend,
            target,
            speed=self.speed,
            fatigue=fatigue,
        )
        if not click.ok:
            raise _StepFailure(
                "click_failed",
                click.error or "fallback click failed",
                retryable=False,
            )
        return {
            "invoked": True,
            "method": "pointer_fallback",
            "target_source": target.source,
            "matched_text": target.matched_text,
        }

    def _act_set_text(
        self,
        backend: ActuationBackend,
        step: OfficeStep,
        fatigue: float,
    ) -> dict[str, Any]:
        if step.target is None:
            raise _StepFailure("invalid_step", "set_text requires target", retryable=False)
        selector = step.target
        text = step.text or ""
        name = selector.name or selector.label
        try:
            resp = backend.ui_set_text(
                text,
                name=name,
                automation_id=selector.automation_id,
                control_type=selector.control_type,
                hwnd=selector.hwnd,
            )
            succeeded = bool(resp.get("set", False))
        except Exception:
            resp = {}
            succeeded = False
        if succeeded:
            return {
                "set": True,
                "chars": len(text),
                "target_source": "uia",
                "matched_text": name or "",
            }
        if not step.fallback_to_pointer:
            raise _StepFailure(
                "ui_set_text_failed",
                f"ui_set_text failed for {name!r}",
                retryable=True,
            )
        try:
            target = self.resolver.resolve(backend, selector.to_spec())
        except Exception as exc:
            raise _StepFailure(
                "perception_error",
                f"fallback resolution failed: {type(exc).__name__}: {exc}",
                retryable=True,
            ) from exc
        if target is None:
            raise _StepFailure(
                "target_not_found",
                f"ui_set_text fallback target {name or selector.label!r} not found",
                retryable=True,
            )
        click = self._controller.click_target(
            backend,
            target,
            speed=self.speed,
            fatigue=fatigue,
        )
        if not click.ok:
            raise _StepFailure("click_failed", click.error or "fallback click failed", retryable=False)
        typing = self._type_text(backend, text)
        return {
            "set": True,
            "method": "pointer_fallback",
            "target_source": target.source,
            "matched_text": target.matched_text,
            **typing,
        }

    def _act_type_text(
        self,
        backend: ActuationBackend,
        step: OfficeStep,
        target: GroundedTarget | None,
        fatigue: float,
    ) -> dict[str, Any]:
        if step.target is not None:
            if target is None:
                target = self._decide_for_step(backend, step)
            if target is None:
                raise _StepFailure("target_not_found", "text field target not found", retryable=True)
            click = self._controller.click_target(
                backend,
                target,
                speed=self.speed,
                fatigue=fatigue,
            )
            if not click.ok:
                raise _StepFailure(
                    "click_failed",
                    click.error or "could not focus text field",
                    retryable=False,
                )
        output = self._type_text(backend, step.text or "")
        if target is not None:
            output["target_source"] = target.source
            output["matched_text"] = target.matched_text
        return output

    def _type_text(self, backend: ActuationBackend, text: str) -> dict[str, Any]:
        if not text:
            return {"mode": "noop", "chars": 0, "keys": 0}
        if self.pace.enabled and text.isascii():
            result = self._keyboard.type_text(text, start_ms=0.0)
            self._emit_key_events(backend, result.events)
            return {
                "mode": "keys",
                "chars": len(text),
                "keys": len(result.events),
                "typos": len(result.typos),
            }
        try:
            backend.text(text)
        except Exception as exc:
            raise _StepFailure(
                "typing_failed",
                f"text entry failed: {type(exc).__name__}: {exc}",
                retryable=False,
            ) from exc
        return {"mode": "text", "chars": len(text), "keys": 0}

    def _act_hotkey(self, backend: ActuationBackend, step: OfficeStep) -> dict[str, Any]:
        keys = list(step.keys)
        if not keys:
            raise _StepFailure("invalid_step", "hotkey requires keys", retryable=False)
        if self.pace.enabled:
            events = self._keyboard.press_hotkey(keys, t_ms=0.0)
            self._emit_key_events(backend, events)
            return {"mode": "keys", "keys": keys}
        held_keys: list[str] = []
        completed = False
        try:
            for key in keys[:-1]:
                norm = _normalise_key(key)
                backend.key(norm, True)
                held_keys.append(norm)
            final = _normalise_key(keys[-1])
            backend.key(final, True)
            held_keys.append(final)
            backend.key(final, False)
            self._pop_held_key(held_keys, final)
            for key in reversed(keys[:-1]):
                norm = _normalise_key(key)
                backend.key(norm, False)
                self._pop_held_key(held_keys, norm)
            completed = True
        except Exception as exc:
            raise _StepFailure(
                "key_failed",
                f"hotkey failed: {type(exc).__name__}: {exc}",
                retryable=False,
            ) from exc
        finally:
            if not completed:
                self._release_held_keys(backend, held_keys)
        return {"mode": "keys", "keys": keys}

    def _act_wait_element(self, backend: ActuationBackend, step: OfficeStep) -> dict[str, Any]:
        if step.target is None:
            raise _StepFailure("invalid_step", "wait_element requires target", retryable=False)
        selector = step.target
        name = selector.name or selector.label
        try:
            element = backend.wait_for_element(
                name=name,
                automation_id=selector.automation_id,
                control_type=selector.control_type,
                hwnd=selector.hwnd,
                timeout_s=step.timeout_s,
                poll_s=step.poll_s,
            )
        except Exception as exc:
            raise _StepFailure(
                "element_error",
                f"wait_for_element failed: {type(exc).__name__}: {exc}",
                retryable=True,
            ) from exc
        if element is None:
            raise _StepFailure(
                "element_not_found",
                f"UI element {name or selector.automation_id or selector.label!r} did not appear",
                retryable=True,
            )
        return {"element": element, "target_source": "uia"}

    def _act_scroll(
        self,
        backend: ActuationBackend,
        step: OfficeStep,
        target: GroundedTarget | None,
        fatigue: float,
    ) -> dict[str, Any]:
        if step.target is not None:
            if target is None:
                target = self.decide(backend, step)
            move = self._controller.move_to_target(
                backend,
                target,
                speed=self.speed,
                fatigue=fatigue,
            )
            if not move.normalised_points:
                raise _StepFailure(
                    "scroll_failed",
                    "could not position pointer for scroll",
                    retryable=False,
                )
        try:
            backend.wheel(step.notches * 120)
        except Exception as exc:
            raise _StepFailure(
                "scroll_failed",
                f"wheel failed: {type(exc).__name__}: {exc}",
                retryable=False,
            ) from exc
        return {"notches": step.notches}

    def _safe_key(self, backend: ActuationBackend, key: str, *, down: bool) -> None:
        try:
            backend.key(key, down=down)
        except Exception as exc:
            raise _StepFailure(
                "key_failed",
                f"key({key!r}) failed: {type(exc).__name__}: {exc}",
                retryable=False,
            ) from exc

    @staticmethod
    def _pop_held_key(held_keys: list[str], key: str) -> None:
        for idx in range(len(held_keys) - 1, -1, -1):
            if held_keys[idx] == key:
                held_keys.pop(idx)
                return

    @staticmethod
    def _release_held_keys(backend: ActuationBackend, held_keys: list[str]) -> None:
        for key in reversed(held_keys):
            try:
                backend.key(key, down=False)
            except Exception as exc:
                backend.stats.errors.append(
                    f"cleanup failed to release key {key!r}: {type(exc).__name__}: {exc}"
                )
        held_keys.clear()

    def _emit_key_events(self, backend: ActuationBackend, events: list[KeyEvent]) -> None:
        prev_t = 0.0
        held_keys: list[str] = []
        completed = False
        try:
            for event in events:
                self.policy.check_aborted()
                if self.speed > 0 and event.t_ms > prev_t:
                    self._delay((event.t_ms - prev_t) / 1000.0)
                prev_t = event.t_ms
                key = _normalise_key(event.key)
                try:
                    backend.key(key, down=event.is_down)
                except Exception as exc:
                    raise _StepFailure(
                        "key_failed",
                        f"key({key!r}) failed: {type(exc).__name__}: {exc}",
                        retryable=False,
                    ) from exc
                if event.is_down:
                    held_keys.append(key)
                else:
                    self._pop_held_key(held_keys, key)
            completed = True
        finally:
            if not completed:
                self._release_held_keys(backend, held_keys)

    # ------------------------------------------------------------------ #
    # timing / helpers
    # ------------------------------------------------------------------ #
    def _current_fatigue(self) -> float:
        if not (self.pace.enabled and self.pace.fatigue_pacing):
            return 0.0
        try:
            return CircadianEngine(self.persona).fatigue_at(datetime.now())
        except Exception:
            return 0.0

    def _delay(self, seconds: float) -> None:
        if self.speed <= 0 or seconds <= 0:
            return
        remaining = seconds / self.speed
        while remaining > 0:
            self.policy.check_aborted()
            chunk = min(remaining, 0.2)
            time.sleep(chunk)
            remaining -= chunk

    def _backoff(self, attempt: int) -> None:
        if self.retry.backoff_s <= 0:
            return
        delay = min(
            self.retry.max_backoff_s,
            self.retry.backoff_s * (self.retry.backoff_multiplier ** (attempt - 1)),
        )
        self._delay(delay)
