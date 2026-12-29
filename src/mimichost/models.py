"""Canonical data model shared by every MimicHost subsystem.

Everything that crosses a module boundary is defined here.  Keeping the
contract in one place is what lets the persona engine, the kinematics
engine, the Windows actuation agent and the telemetry scorer evolve
independently.
"""

from __future__ import annotations

import hashlib
import math
from datetime import date, datetime, time
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

# --------------------------------------------------------------------------- #
# Persona
# --------------------------------------------------------------------------- #


class Chronotype(str, Enum):
    """Circadian preference.  Drives the phase of the activity intensity curve."""

    LARK = "lark"          # early riser, sharp before noon
    INTERMEDIATE = "intermediate"
    OWL = "owl"            # late starter, productive into the evening


class Role(str, Enum):
    FINANCE = "finance"
    HR = "hr"
    ENGINEERING = "engineering"
    SALES = "sales"
    IT_OPERATIONS = "it_operations"
    LEGAL = "legal"
    EXECUTIVE = "executive"


class Seniority(str, Enum):
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    PRINCIPAL = "principal"


class AppKind(str, Enum):
    """Application classes the planner can reason about."""

    BROWSER = "browser"
    SPREADSHEET = "spreadsheet"
    WORD_PROCESSOR = "word_processor"
    PDF_READER = "pdf_reader"
    EMAIL = "email"
    CHAT = "chat"
    TERMINAL = "terminal"
    FILE_MANAGER = "file_manager"
    ERP = "erp"


class AppProfile(BaseModel):
    """How a persona uses a given application family."""

    model_config = ConfigDict(frozen=True)

    kind: AppKind
    executable: str
    process_name: str
    #: Relative likelihood of choosing this app for a generic subtask.
    weight: float = Field(default=1.0, gt=0)
    #: Typical dwell time in seconds when the app is the foreground window.
    dwell_seconds: tuple[float, float] = (20.0, 300.0)
    #: Time-to-interactive after launch, seconds.
    launch_latency: tuple[float, float] = (1.2, 6.0)
    #: How long the persona needs to read one "screen" of content.
    reading_wpm: float = Field(default=230.0, gt=0)


DEFAULT_APPS: tuple[AppProfile, ...] = (
    AppProfile(kind=AppKind.BROWSER, executable=r"C:\Program Files\Google\Chrome\Application\chrome.exe",
               process_name="chrome.exe", weight=3.0, dwell_seconds=(15, 240), launch_latency=(1.0, 4.5)),
    AppProfile(kind=AppKind.SPREADSHEET, executable=r"C:\Program Files\Microsoft Office\root\Office16\EXCEL.EXE",
               process_name="EXCEL.EXE", weight=1.6, dwell_seconds=(60, 900), launch_latency=(2.0, 8.0)),
    AppProfile(kind=AppKind.WORD_PROCESSOR, executable=r"C:\Program Files\Microsoft Office\root\Office16\WINWORD.EXE",
               process_name="WINWORD.EXE", weight=1.1, dwell_seconds=(90, 1200), launch_latency=(2.0, 9.0)),
    AppProfile(kind=AppKind.PDF_READER, executable=r"C:\Program Files\Adobe\Acrobat DC\Acrobat\Acrobat.exe",
               process_name="Acrobat.exe", weight=0.8, dwell_seconds=(30, 420), launch_latency=(1.5, 6.0)),
    AppProfile(kind=AppKind.EMAIL, executable=r"C:\Program Files\Microsoft Office\root\Office16\OUTLOOK.EXE",
               process_name="OUTLOOK.EXE", weight=1.8, dwell_seconds=(20, 240), launch_latency=(2.0, 7.0),
               reading_wpm=290),
    AppProfile(kind=AppKind.CHAT, executable=r"C:\Program Files\Microsoft Office\root\Office16\ms-teams.exe",
               process_name="ms-teams.exe", weight=2.0, dwell_seconds=(10, 120), launch_latency=(1.5, 5.0),
               reading_wpm=320),
    AppProfile(kind=AppKind.TERMINAL, executable=r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
               process_name="powershell.exe", weight=0.4, dwell_seconds=(10, 180), launch_latency=(0.4, 2.0)),
    AppProfile(kind=AppKind.FILE_MANAGER, executable=r"C:\Windows\explorer.exe",
               process_name="explorer.exe", weight=1.0, dwell_seconds=(5, 60), launch_latency=(0.2, 1.5)),
)

DEFAULT_APP_BY_KIND: dict[AppKind, AppProfile] = {a.kind: a for a in DEFAULT_APPS}


class Persona(BaseModel):
    """A synthetic employee.  All behavioural constants are derived from these."""

    model_config = ConfigDict(frozen=True)

    persona_id: str
    display_name: str
    role: Role = Role.FINANCE
    seniority: Seniority = Seniority.MID
    department: str = "Finance"
    chronotype: Chronotype = Chronotype.INTERMEDIATE

    # -- schedule -----------------------------------------------------------
    work_start: time = time(8, 45)
    work_end: time = time(17, 30)
    work_days: tuple[int, ...] = (0, 1, 2, 3, 4)  # Monday == 0
    lunch_start: time = time(12, 30)
    lunch_minutes: int = Field(default=42, ge=20, le=90)
    #: Probability of a given workday being skipped (leave, holiday, WFH drift).
    absence_probability: float = Field(default=0.04, ge=0, le=0.5)

    # -- typing -------------------------------------------------------------
    baseline_wpm: float = Field(default=52.0, gt=10, lt=180)
    #: Optional fitted digraph log-normal intercept (ms); overrides WPM calibration.
    keyboard_intercept_ms: float | None = Field(default=None, ge=25.0, le=900.0)
    #: Shape of the log-normal digraph latency (log-space sigma).
    digraph_sigma: float = Field(default=0.26, gt=0.05, lt=1.0)
    #: Probability that a keystroke lands on an adjacent key.
    typo_rate: float = Field(default=0.017, ge=0, le=0.2)
    #: Probability a typo is noticed at all (rest are silently left in).
    typo_detection_rate: float = Field(default=0.82, ge=0, le=1.0)
    #: Probability the persona fixes an *undetected* error on reread.
    silent_typo_rate: float = Field(default=0.004, ge=0, le=0.1)

    # -- pointer ------------------------------------------------------------
    fitts_a_ms: float = Field(default=118.0, ge=40, le=260)
    fitts_b_ms: float = Field(default=132.0, ge=60, le=260)
    tremor_amplitude: float = Field(default=0.55, ge=0, le=3.0)
    tremor_frequency_hz: float = Field(default=9.4, ge=6.0, le=13.0)
    #: Probability the primary submovement overshoots and is corrected.
    overshoot_rate: float = Field(default=0.14, ge=0, le=0.6)
    #: Gain of the corrective submovement as a fraction of the overshoot.
    correction_gain: float = Field(default=0.72, ge=0.3, le=1.0)
    #: Optional fitted click button-down dwell range (ms); defaults to (64, 132).
    click_dwell_ms: tuple[float, float] | None = None

    # -- attention / fatigue ------------------------------------------------
    #: Fractional intensity lost per hour of continuous activity.
    fatigue_per_hour: float = Field(default=0.055, ge=0, le=0.3)
    #: Expected number of self-interruptions per active hour at zero fatigue.
    distraction_rate_per_hour: float = Field(default=2.4, ge=0, le=12)
    #: Attention span in minutes before a distractor may fire.
    attention_span_minutes: float = Field(default=23.0, gt=3, le=120)

    apps: tuple[AppProfile, ...] = DEFAULT_APPS
    social_contacts: tuple[str, ...] = ()

    @field_validator("work_days")
    @classmethod
    def _valid_days(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v:
            raise ValueError("work_days must not be empty")
        if any(d < 0 or d > 6 for d in v):
            raise ValueError("work_days entries must be 0..6")
        return v

    @field_validator("click_dwell_ms")
    @classmethod
    def _valid_click_dwell(cls, v: tuple[float, float] | None) -> tuple[float, float] | None:
        if v is None:
            return None
        lo, hi = v
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError("click_dwell_ms values must be finite")
        if lo < 10.0 or lo > 400.0 or hi < 10.0 or hi > 600.0 or lo > hi:
            raise ValueError(f"click_dwell_ms out of bounds or unordered: {v}")
        return (lo, hi)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def seed(self) -> int:
        """Stable 63-bit seed derived from the persona id."""
        digest = hashlib.blake2b(self.persona_id.encode(), digest_size=8).digest()
        return int.from_bytes(digest, "big") >> 1

    @computed_field  # type: ignore[prop-decorator]
    @property
    def mean_char_interval_ms(self) -> float:
        """Mean inter-keystroke interval implied by the WPM figure.

        Standard convention: one "word" is five characters, so
        ``chars_per_minute = wpm * 5``.
        """
        return 60_000.0 / (self.baseline_wpm * 5.0)

    def app_for(self, kind: AppKind) -> AppProfile | None:
        for app in self.apps:
            if app.kind is kind:
                return app
        return None

    def is_workday(self, day: date) -> bool:
        return day.weekday() in self.work_days


# --------------------------------------------------------------------------- #
# Deterministic pseudo-randomness
# --------------------------------------------------------------------------- #


class Seeded:
    """Small deterministic RNG helper wrapping ``random.Random``.

    Sub-streams are derived by name so that adding a new random draw to one
    module never shifts the sequence consumed by another.  That property is
    what makes runs reproducible for regression tests.
    """

    def __init__(self, seed: int) -> None:
        import random

        self._seed = seed
        self._rng = random.Random(seed)
        self._streams: dict[str, Any] = {}

    def stream(self, name: str) -> Any:
        s = self._streams.get(name)
        if s is None:
            import random

            salt = int.from_bytes(hashlib.blake2b(name.encode(), digest_size=6).digest(), "big")
            s = random.Random((self._seed ^ salt) & ((1 << 63) - 1))
            self._streams[name] = s
        return s


# --------------------------------------------------------------------------- #
# Planner / workflow graph
# --------------------------------------------------------------------------- #


class ActionKind(str, Enum):
    MOVE_POINTER = "move_pointer"
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    SCROLL = "scroll"
    TYPE_TEXT = "type_text"
    PRESS_KEY = "press_key"
    HOTKEY = "hotkey"
    LAUNCH_APP = "launch_app"
    FOCUS_WINDOW = "focus_window"
    READ = "read"
    WAIT = "wait"
    NOOP = "noop"


class ActionSpec(BaseModel):
    """One concrete, executable step.

    ``params`` is deliberately loose: the kinematics engine interprets it per
    ``kind`` (e.g. ``{"target": "button:submit", "region": [0.6, 0.4, 0.02, 0.01]}``).
    """

    model_config = ConfigDict(frozen=True)

    kind: ActionKind
    params: dict[str, Any] = Field(default_factory=dict)
    #: Human-readable description used in the timeline / UI.
    label: str = ""


class TaskNode(BaseModel):
    """A node in the task DAG."""

    model_config = ConfigDict(frozen=True)

    node_id: str
    label: str
    actions: tuple[ActionSpec, ...]
    #: ``{target_node_id: weight}``; empty means terminal.
    transitions: dict[str, float] = Field(default_factory=dict)
    #: Expected wall-clock duration in seconds, used by the scheduler.
    expected_seconds: float = Field(default=45.0, gt=0)
    app: AppKind | None = None

    def normalized_transitions(self) -> dict[str, float]:
        total = sum(self.transitions.values())
        if total <= 0:
            return {}
        return {k: v / total for k, v in self.transitions.items()}


class WorkflowTemplate(BaseModel):
    """A named DAG, e.g. ``invoice_processing`` or ``ticket_triage``."""

    model_config = ConfigDict(frozen=True)

    template_id: str
    name: str
    entry_nodes: tuple[str, ...]
    nodes: tuple[TaskNode, ...]
    #: Relative probability of the persona selecting this workflow.
    weight: float = Field(default=1.0, gt=0)
    roles: tuple[Role, ...] = ()

    def node_map(self) -> dict[str, TaskNode]:
        return {n.node_id: n for n in self.nodes}


# --------------------------------------------------------------------------- #
# Executed input timeline
# --------------------------------------------------------------------------- #


class InputKind(str, Enum):
    MOUSE_MOVE = "mouse_move"
    MOUSE_DOWN = "mouse_down"
    MOUSE_UP = "mouse_up"
    WHEEL = "wheel"
    KEY_DOWN = "key_down"
    KEY_UP = "key_up"
    APP_SWITCH = "app_switch"
    APP_LAUNCH = "app_launch"
    MARK = "mark"


class InputEvent(BaseModel):
    """One low-level input record in run-relative time.

    ``t_ms`` is milliseconds since the run started.  Coordinates are
    normalised to ``[0, 1]`` over the virtual desktop so the same plan replays
    on any resolution.
    """

    model_config = ConfigDict(frozen=True)

    t_ms: float = Field(ge=0)
    kind: InputKind
    x: float | None = None
    y: float | None = None
    key: str | None = None
    text: str | None = None
    button: Literal["left", "right", "middle"] | None = None
    wheel_delta: int | None = None
    app: str | None = None
    label: str | None = None


class TimelineEvent(BaseModel):
    """High-level annotation emitted alongside the raw input stream."""

    model_config = ConfigDict(frozen=True)

    t_ms: float
    kind: Literal[
        "session_start", "session_end", "task_start", "task_end",
        "app_launch", "app_focus", "distraction", "lunch", "typo",
        "correction", "fatigue_note", "idle_break", "reading",
    ]
    detail: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


class RunPlan(BaseModel):
    """The full artefact produced by the simulation core."""

    run_id: str
    persona_id: str
    started_at: datetime
    finished_at: datetime
    inputs: tuple[InputEvent, ...] = ()
    events: tuple[TimelineEvent, ...] = ()
    workflow_ids: tuple[str, ...] = ()
    seed: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def duration_s(self) -> float:
        return max(0.0, (self.finished_at - self.started_at).total_seconds())

    def event_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.inputs:
            out[e.kind.value] = out.get(e.kind.value, 0) + 1
        return out


# --------------------------------------------------------------------------- #
# Telemetry (ingested from the target host)
# --------------------------------------------------------------------------- #


class Channel(str, Enum):
    SYSMON = "sysmon"
    SECURITY = "security"
    POWERSHELL = "powershell"
    SHELL = "shell"
    SYNTHETIC = "synthetic"


class TelemetryEvent(BaseModel):
    """Normalised event-log record.

    The normaliser maps heterogeneous EVTX payloads onto this shape so the
    analytics layer never has to know about per-EventID field names.
    """

    model_config = ConfigDict(populate_by_name=True)

    ts: datetime
    channel: Channel
    event_id: int
    host: str = ""
    user: str = ""
    image: str = ""
    parent_image: str = ""
    command_line: str = ""
    process_id: int | None = None
    parent_process_id: int | None = None
    target: str = ""
    #: Free-form original fields, preserved for drill-down.
    raw: dict[str, Any] = Field(default_factory=dict)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def process_name(self) -> str:
        tail = self.image.replace("/", "\\").rsplit("\\", 1)[-1]
        return tail.lower()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def parent_name(self) -> str:
        tail = self.parent_image.replace("/", "\\").rsplit("\\", 1)[-1]
        return tail.lower()


# --------------------------------------------------------------------------- #
# Divergence metrics
# --------------------------------------------------------------------------- #


class Comparison(BaseModel):
    """Result of comparing two one-dimensional distributions."""

    feature: str
    n_reference: int
    n_candidate: int
    ks_statistic: float = Field(ge=0, le=1)
    ks_pvalue: float = Field(ge=0, le=1)
    wasserstein: float
    median_reference: float
    median_candidate: float
    #: Wasserstein normalised by the pooled inter-quartile range.
    wasserstein_scaled: float = 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def indistinguishable(self) -> bool:
        """A deliberately conservative joint criterion."""
        return self.ks_pvalue > 0.05 and self.wasserstein_scaled < 0.25


class ScoreReport(BaseModel):
    """Aggregate output of the closed-loop checker."""

    run_id: str
    generated_at: datetime
    baseline_source: str
    comparisons: tuple[Comparison, ...]
    #: 0..100, higher is more human-like.  Weighted mean of per-feature scores.
    turing_score: float = Field(ge=0, le=100)
    notes: tuple[str, ...] = ()

    def worst(self, n: int = 3) -> list[Comparison]:
        return sorted(self.comparisons, key=lambda c: c.ks_pvalue)[:n]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def haversine_px(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.dist(a, b)
