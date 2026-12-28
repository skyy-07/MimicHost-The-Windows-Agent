"""Declarative office workflow definition for the closed-loop runner.

A workflow is a JSON-serialisable list of concrete steps.  Unlike the
simulation planner's DAG templates (which describe *how* a persona works),
these steps describe *what* to do to a real application: launch/focus a
window, ground a UIA/OCR/vision target, click it with human-like kinematics,
set or type templated text from a job record, and verify the resulting screen
state before advancing.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mimichost.office.jobs import JobRecord
from mimichost.perception import TargetSpec, TransitionExpectation

__all__ = [
    "ExpectationConfig",
    "OfficeStep",
    "OfficeWorkflow",
    "StepKind",
    "TargetConfig",
    "load_workflow",
]


class StepKind(str, Enum):
    LAUNCH = "launch"
    FOCUS = "focus"
    CLICK = "click"
    INVOKE = "invoke"
    SET_TEXT = "set_text"
    TYPE_TEXT = "type_text"
    PRESS_KEY = "press_key"
    HOTKEY = "hotkey"
    WAIT = "wait"
    WAIT_WINDOW = "wait_window"
    WAIT_ELEMENT = "wait_element"
    VERIFY = "verify"
    SCROLL = "scroll"


class TargetConfig(BaseModel):
    """Serializable counterpart of :class:`mimichost.perception.TargetSpec`."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    automation_id: str | None = None
    control_type: str | None = None
    label: str | None = None
    visual_description: str | None = None
    hwnd: int | None = None
    region: tuple[int, int, int, int] | None = None
    min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    min_match_score: float = Field(default=0.65, ge=0.0, le=1.0)
    prefer_visual: bool = False

    def to_spec(self) -> TargetSpec:
        return TargetSpec(
            name=self.name,
            automation_id=self.automation_id,
            control_type=self.control_type,
            label=self.label,
            visual_description=self.visual_description,
            hwnd=self.hwnd,
            region=self.region,
            min_confidence=self.min_confidence,
            min_match_score=self.min_match_score,
            prefer_visual=self.prefer_visual,
        )

    def render(self, record: JobRecord, *, strict: bool = True) -> TargetConfig:
        return self.model_copy(
            update={
                "name": _render_opt(self.name, record, strict),
                "automation_id": _render_opt(self.automation_id, record, strict),
                "control_type": _render_opt(self.control_type, record, strict),
                "label": _render_opt(self.label, record, strict),
                "visual_description": _render_opt(self.visual_description, record, strict),
            }
        )


class ExpectationConfig(BaseModel):
    """Serializable counterpart of :class:`TransitionExpectation`."""

    model_config = ConfigDict(extra="forbid")

    expect_text: tuple[str, ...] = ()
    expect_any_text: tuple[str, ...] = ()
    expect_absent_text: tuple[str, ...] = ()
    allowed_dialogs: tuple[str, ...] = ()
    require_change: bool = False
    min_diff_score: float = Field(default=0.002, ge=0.0)
    block_on_dialog: bool = True
    block_on_error: bool = True
    wait_for_loading: bool = True
    diff_against_before: bool = True
    timeout_s: float = Field(default=5.0, ge=0.0)
    poll_s: float = Field(default=0.25, gt=0.0)
    context: str = ""

    def to_expectation(self) -> TransitionExpectation:
        return TransitionExpectation(
            expect_text=self.expect_text,
            expect_any_text=self.expect_any_text,
            expect_absent_text=self.expect_absent_text,
            allowed_dialogs=self.allowed_dialogs,
            require_change=self.require_change,
            min_diff_score=self.min_diff_score,
            block_on_dialog=self.block_on_dialog,
            block_on_error=self.block_on_error,
            wait_for_loading=self.wait_for_loading,
            diff_against_before=self.diff_against_before,
            timeout_s=self.timeout_s,
            poll_s=self.poll_s,
            context=self.context,
        )

    def render(self, record: JobRecord, *, strict: bool = True) -> ExpectationConfig:
        return self.model_copy(
            update={
                "expect_text": tuple(record.render(x, strict=strict) for x in self.expect_text),
                "expect_any_text": tuple(
                    record.render(x, strict=strict) for x in self.expect_any_text
                ),
                "expect_absent_text": tuple(
                    record.render(x, strict=strict) for x in self.expect_absent_text
                ),
                "allowed_dialogs": tuple(
                    record.render(x, strict=strict) for x in self.allowed_dialogs
                ),
                "context": record.render(self.context, strict=strict),
            }
        )


def _render_opt(value: str | None, record: JobRecord, strict: bool) -> str | None:
    return None if value is None else record.render(value, strict=strict)


class OfficeStep(BaseModel):
    """One action in a closed-loop office workflow."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    kind: StepKind
    label: str = ""
    # launch / focus / window matching
    app: str | None = None
    executable: str | None = None
    arguments: str = ""
    window: str | None = None
    match: str | None = None
    # grounding / UIA selector
    target: TargetConfig | None = None
    # pointer / keyboard action options
    button: Literal["left", "right", "middle"] = "left"
    double: bool = False
    trajectory: Literal["auto", "windmouse"] = "auto"
    text: str | None = None
    key: str | None = None
    keys: tuple[str, ...] = ()
    notches: int = -3
    # timing / verification / error handling
    seconds: float = Field(default=0.0, ge=0.0)
    timeout_s: float = Field(default=5.0, ge=0.0)
    poll_s: float = Field(default=0.25, gt=0.0)
    expect: ExpectationConfig | None = None
    max_attempts: int | None = Field(default=None, ge=1, le=20)
    continue_on_error: bool = False
    fallback_to_pointer: bool = True

    @model_validator(mode="after")
    def _validate_required_fields(self) -> OfficeStep:
        kind = self.kind
        if kind is StepKind.LAUNCH and not (self.app or self.executable):
            raise ValueError("launch step requires 'app' or 'executable'")
        if kind is StepKind.FOCUS and not self.match:
            raise ValueError("focus step requires 'match'")
        if kind is StepKind.WAIT_WINDOW and not (self.match or self.window):
            raise ValueError("wait_window step requires 'match' or 'window'")
        if kind in {
            StepKind.CLICK,
            StepKind.INVOKE,
            StepKind.SET_TEXT,
            StepKind.WAIT_ELEMENT,
        } and self.target is None:
            raise ValueError(f"{kind.value} step requires 'target'")
        if kind is StepKind.TYPE_TEXT and self.text is None:
            raise ValueError("type_text step requires 'text'")
        if kind is StepKind.PRESS_KEY and not self.key:
            raise ValueError("press_key step requires 'key'")
        if kind is StepKind.HOTKEY and not self.keys:
            raise ValueError("hotkey step requires 'keys'")
        if kind is StepKind.VERIFY and self.expect is None:
            raise ValueError("verify step requires 'expect'")
        return self

    def render(self, record: JobRecord, *, strict: bool = True) -> OfficeStep:
        """Return a copy with job placeholders substituted."""
        updates: dict[str, object] = {}
        for attr in (
            "label",
            "app",
            "executable",
            "arguments",
            "window",
            "match",
            "text",
            "key",
        ):
            value = getattr(self, attr)
            if isinstance(value, str):
                updates[attr] = record.render(value, strict=strict)
        if self.keys:
            updates["keys"] = tuple(record.render(k, strict=strict) for k in self.keys)
        if self.target is not None:
            updates["target"] = self.target.render(record, strict=strict)
        if self.expect is not None:
            updates["expect"] = self.expect.render(record, strict=strict)
        return self.model_copy(update=updates)


class OfficeWorkflow(BaseModel):
    """Ordered closed-loop workflow executed once per job record."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = ""
    window: str | None = None
    apps: dict[str, str] = Field(default_factory=dict)
    steps: tuple[OfficeStep, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_steps(self) -> OfficeWorkflow:
        seen: set[str] = set()
        for step in self.steps:
            if step.id in seen:
                raise ValueError(f"duplicate step id {step.id!r}")
            seen.add(step.id)
        return self


def load_workflow(path: str | Path) -> OfficeWorkflow:
    """Parse and validate a JSON workflow file."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise ValueError(f"cannot read workflow {source}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{source}: invalid workflow JSON: {exc}") from exc
    return OfficeWorkflow.model_validate(payload)
