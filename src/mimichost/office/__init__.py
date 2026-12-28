"""Closed-loop structured office task execution.

The office package turns rows from CSV/Excel/ticket queues/email into grounded
UI actions.  It reuses the safety policy, human-kinematic pointer/keyboard
models and perception stack from the rest of MimicHost; it does not bypass
them.

* :mod:`mimichost.office.jobs` — structured job loaders and template rendering.
* :mod:`mimichost.office.workflow` — declarative JSON workflow definitions.
* :mod:`mimichost.office.runner` — observe/decide/act/verify execution loop.
"""

from __future__ import annotations

from mimichost.office.jobs import (
    JobBatch,
    JobInputError,
    JobRecord,
    TemplateRenderError,
    job_batch_from_records,
    load_jobs,
    render_template,
)
from mimichost.office.runner import (
    JobResult,
    Observation,
    OfficeTaskRunner,
    PaceConfig,
    PopupPolicy,
    RetryPolicy,
    RunReport,
    StepResult,
)
from mimichost.office.workflow import (
    ExpectationConfig,
    OfficeStep,
    OfficeWorkflow,
    StepKind,
    TargetConfig,
    load_workflow,
)

__all__ = [
    "ExpectationConfig",
    "JobBatch",
    "JobInputError",
    "JobRecord",
    "JobResult",
    "Observation",
    "OfficeStep",
    "OfficeTaskRunner",
    "OfficeWorkflow",
    "PaceConfig",
    "PopupPolicy",
    "RetryPolicy",
    "RunReport",
    "StepKind",
    "StepResult",
    "TargetConfig",
    "TemplateRenderError",
    "job_batch_from_records",
    "load_jobs",
    "load_workflow",
    "render_template",
]
