# Persona calibration

Persona calibration replaces MimicHost's synthetic default motor and behavioural
parameters (`PersonaFactory(seed=...)`) with values estimated from consented,
authorised telemetry captures.

> [!IMPORTANT]
> Calibration requires explicit consent metadata referencing
> [RESPONSIBLE_USE.md](RESPONSIBLE_USE.md). Both the CLI and the Python API
> refuse to run without it.

## Quick start (CLI)

Fit a versioned persona profile from one or more consented `RunPlan` JSON files
or normalised event-log captures (`.evtx`, `.csv`, `.jsonl`, or a directory):

```bash
mimichost fit-persona \
  --input session_train.json \
  --out runs/persona.json \
  --consent-ref "CONSENT-2026-042" \
  --acknowledge-consent
```

Simulate using the fitted profile instead of a synthetic seed:

```bash
mimichost simulate \
  --profile runs/persona.json \
  --hours 2 \
  --out runs/candidate.json
```

Score against a held-out reference session:

```bash
mimichost score \
  --run runs/candidate.json \
  --baseline session_heldout.json
```

Without `--consent-ref` and `--acknowledge-consent`, `mimichost fit-persona`
exits with code `2`. Incompatible profile `schema_version` values passed to
`--profile` also exit with code `2`.

## Python API

```python
from pathlib import Path
from mimichost import SimulationRunner, fit_persona_from_paths, load_profile, save_profile

profile = fit_persona_from_paths(
    [Path("session_train.json")],
    consent_ref="CONSENT-2026-042",
    acknowledge_consent=True,
    source_id="lab-cohort-01",
)
save_profile(profile, "runs/persona.json")

# Load into SimulationRunner directly (accepts PersonaProfile or file path).
plan = SimulationRunner(load_profile("runs/persona.json"), seed=42).run_hours(2.0)
# Or:
plan = SimulationRunner.from_profile("runs/persona.json", seed=42).run_hours(2.0)
```

For in-memory `RunPlan` objects or `list[TelemetryEvent]`, call
`mimichost.fit_persona(source, consent_ref=..., acknowledge_consent=True)`.

## What is fitted and fallback behaviour

| Group | Extracted features | Mapped model fields | Fallback on sparse/bad data |
| --- | --- | --- | --- |
| Keyboard | Layout-adjusted digraph intervals, WPM, typo & repair rates (or backspace runs) | `KeyboardModel` intercept (`keyboard_intercept_ms`), `digraph_sigma`, `baseline_wpm`, `typo_rate`, `typo_detection_rate` | `175 ms`, `0.26`, `52 WPM`, `0.017`, `0.82` |
| Pointer | Click dwell, speed, curvature, overshoot, Fitts `(D, T)`, FFT tremor | `PointerModel` `fitts_a_ms`, `fitts_b_ms`, `click_dwell_ms`, `overshoot_rate`; `TremorModel` `tremor_amplitude`, `tremor_frequency_hz` *(speed & curvature summaries in `profile.features` are diagnostic-only in v1)* | `118 ms`, `132 ms`, `(64, 132) ms`, `0.14`, `0.55 px`, `9.4 Hz` |
| Apps | Dwell per known `AppKind`, switch rate | `Persona.apps` weights and `dwell_seconds` | `DEFAULT_APPS` entries |
| Temporal | Active hours, 24h circadian curve, distraction rate, attention span | `chronotype`, `work_start`, `work_end`, `work_days` (only if ≥ 5 weekdays observed), `distraction_rate_per_hour`, `attention_span_minutes` | `intermediate`, `08:45–17:30`, Mon–Fri, `2.4/h`, `23 min` |
| Tasks *(diagnostic-only)* | Task duration summary quantiles | Informational v1 summary in `profile.features["task_duration_s"]` (not consumed by `SimulationRunner`) | `source_kind: "unavailable"` |
| Traffic *(diagnostic-only)* | Process/network inter-arrival times | Informational v1 summary in `profile.traffic` (`observed` for EVTX/CSV/JSONL, `projected` for `RunPlan`; not consumed by `SimulationRunner`, `plan_to_telemetry()`, or `export-telemetry`) | `source_kind: "unavailable"` |

> [!NOTE]
> **Timezone convention (v1):** Timezone-aware timestamps (including UTC-normalised
> EVTX/CSV/JSONL records) are converted to **UTC** before bucketing
> `circadian_curve_24h`, `work_start`, `work_end`, and `work_days`. Naive
> timestamps are bucketed using their wall clock as-is. Support for an explicit
> worker local-timezone option (`--tz`) is deferred to a follow-up issue.

Every fitted parameter is bounded to `CALIBRATION_BOUNDS` (aligned with
`models.Persona` validators). Non-finite values (`NaN`, `Inf`), negative
timestamps, extreme outliers (via MAD trimming), degenerate variance, and
low-SNR tremor bursts degrade safely to fallback defaults with a logged warning
and `confidence: 0.0` (never crashing).

## Privacy guarantees

* **Consent gate**: Calibration fails immediately with `ConsentRequiredError`
  (CLI exit code `2`) if `consent_ref` is missing/blank or
  `acknowledge_consent` is not `True`. The consent record is stored in
  `provenance.consent`.
* **Retained data**: Aggregate numeric timing/cadence distributions, fitted
  motor coefficients, known `AppKind` usage shares and dwell quantiles, 24-bin
  hourly intensity histograms, task duration quantiles, process/network
  inter-arrival statistics, sample counts, fit diagnostics, and an anonymised
  `source_id` (`sha256:<16 hex>` by default).
* **Excluded data (never persisted)**: Raw typed text, keystroke characters or
  bigrams, window titles, URLs/domains, command lines, usernames, hostnames,
  IP addresses, file paths, or unknown executable names. Key identities are
  processed strictly in memory to compute physical QWERTY reach distances and
  modifier/backspace counts, then discarded.
* **Schema enforcement**: Profile models use `extra="forbid"`, a semantic
  `schema_version` (`1.0.0`, incompatible majors rejected on load), and a
  recursive key check against `FORBIDDEN_CONTENT_KEYS` on both save and load.
