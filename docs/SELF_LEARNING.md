# Self-learning workflow loop

`mimichost learn` turns authorised session traces into a **champion/challenger
online learning loop** for workflow templates and UI target maps. It is
deterministic, explainable, and validation-gated: new patterns are staged only
if they explain held-out sessions better than the current model.

The loop learns **task structure and UI grounding** from traces. It does not
execute anything, train a neural network, or bypass the existing human
approval gate.

## Algorithm

Each call to `SelfLearningLoop.run_cycle(traces)` performs five stages.

### 1. Ingest and deduplicate

New traces must have `authorised: true`; if any trace in a batch is
unauthorised the whole cycle is refused before anything is written. Traces are
stored in `<workspace>/traces/` under a content hash so re-ingesting the same
session is a no-op.

By default (`redact_text=True`) each stored trace is redacted first:

* `type_text` payloads become `"{input_text}"`;
* runs of printable single-character `press_key` events are coalesced into one
  redacted `type_text` event;
* non-character keys (`enter`, hotkeys, …) are preserved.

Pass `--no-redact-text` only if your engagement permits retaining raw typed
content in the learning workspace.

### 2. Stable train/validation split

The accumulated trace library is split by a stable hash bucket per session:

```text
bucket(trace) = int.from_bytes(blake2b(trace_json)[:8]) mod 1000
validation    = bucket < validation_fraction * 1000
```

Sessions keep the same split across cycles, and the split is deterministic
regardless of ingestion order. At least one session is always kept on each side.
Fewer than `min_sessions` (default 2) sessions produces an
`insufficient_data` cycle and no model.

### 3. Candidate search

A small deterministic grid of `MiningConfig` values is evaluated on the
training split:

* idle gap (`15s`, `30s`, `60s`)
* cluster similarity (`0.40`, `0.55`)
* split-on-app (`false`, `true`)
* minimum workflow support (`1`, `2`)

Each candidate is mined from scratch with the existing deterministic miner from
`mining/miner.py`; all emitted artifacts remain drafts.

### 4. Held-out evaluation

Validation traces are segmented into task node sequences with the evaluation
config (default `MiningConfig()`). For every validation sequence `s` and
candidate template `t`:

```text
node_F1(s, t)  = F1(template node set, observed node set)
edge_F1(s, t)  = F1(template transition set, observed transition set)
entry_match    = 1 if first observed node is in t.entry_nodes else 0

match(s, t)    = 0.50 * node_F1 + 0.35 * edge_F1 + 0.15 * entry_match
```

The sequence and UI metrics are:

```text
sequence_coverage = mean over s of max over t of match(s, t)
target_coverage   = observed validation targets present in candidate ui_map
                    (1.0 if validation has no pointer targets)

model_size        = total template nodes + 0.5 * total template edges
complexity_penalty = min(0.10, 0.10 * model_size / max(1, validation_nodes))

score = 0.80 * sequence_coverage + 0.20 * target_coverage - complexity_penalty
```

The F1 terms penalise both missing structure (recall) and spurious structure
(precision), while the parsimony penalty prefers smaller models when coverage
is similar.

### 5. Promotion gate

A challenger is promoted to `<workspace>/current/` only when all conditions
hold:

1. It has at least one workflow and `score >= min_validation_score` (default
   `0.35`).
2. It is not identical to the current champion.
3. `candidate.score - champion.score >= min_improvement` (default `0.01`) and
   the gain is positive.
4. Neither `sequence_coverage` nor `target_coverage` regresses by more than
   `max_metric_regression` (default `0.05`).

Every cycle appends a `LearningCycleRecord` to `<workspace>/state.json` and
`<workspace>/history/cycle-XXXX.json`, including the chosen config, evaluation
metrics, digests, and the reason for the outcome (`promoted`, `kept_champion`,
`below_threshold`, `no_candidate`, or `insufficient_data`).

## Safety and privacy

* Promoted models are always written as `approval.status == "draft"`.
* Approval is **never inherited** from the previous model. If the previous
  champion was approved, the new model still needs an explicit
  `mimichost review-mined --path <workspace>/current --approve`.
* Before replacing `current/`, the previous bundle is archived under
  `<workspace>/archive/`, so human edits or an approved seed are not lost.
* `mimichost run-mined` / `load_mined_catalog()` refuse to execute the learned
  draft until it is approved. Live replay still requires `--live --arm` and an
  explicit executable allow-list.
* Traces are authorised-only and redacted by default before persistence. Window
  titles and UIA/OCR labels are still stored, so treat the learning workspace as
  sensitive data inside the engagement boundary.

## Workspace layout

```text
runs/learning/
  state.json                  cycle counter, current digest, append-only history
  traces/<session>-<hash>.json  redacted authorised trace library
  candidates/cycle-0001/      best challenger artifact for each cycle
  current/                    active learned model (always re-review after promotion)
  archive/cycle-0002-previous/ previous current model saved before replacement
  history/cycle-0001.json     per-cycle metrics and decision record
```

## CLI

```bash
# Cycle 1: ingest traces and stage the first draft if it passes validation
mimichost learn \
    --workspace runs/learning \
    --trace traces/monday.json \
    --trace traces/tuesday.json \
    --trace traces/wednesday.json \
    --trace traces/thursday.json

# Review before execution (still draft after every promotion)
mimichost review-mined --path runs/learning/current --approve --reviewer alice

# Simulate/replay the approved learned model exactly like any mined bundle
mimichost run-mined --artifacts runs/learning/current --hours 0.5 --out runs/learned_plan.json

# Capture an authorised trace from replay/office runs (with mouse moves & targets)
# and automatically ingest it into the redacted draft-only workspace
mimichost simulate --hours 0.5 --session-trace runs/sim.session.json \
    --learning-workspace runs/learning
mimichost run-job --workflow examples/office/invoice_workflow.json \
    --jobs examples/office/invoices.csv --learning-workspace runs/learning

# Or run the learner in loop mode to watch a directory of arriving traces
mimichost learn --watch runs/inbox --pattern "*.session.json" \
    --poll-seconds 2 --workspace runs/learning
```

Useful options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--watch` / `--watch-dir` | none | Loop mode: poll a directory and auto-ingest new authorised traces. |
| `--pattern` | `*.json` | Glob pattern used in `--watch` mode (skips `*.trace.jsonl`). |
| `--poll-seconds` | `2.0` | Delay between polls in `--watch` mode. |
| `--max-cycles` | unlimited | Optional upper bound on learning cycles in `--watch` mode. |
| `--baseline <bundle>` | none | Seed an empty workspace's `current/` with an existing bundle. |
| `--validation-fraction` | `0.25` | Held-out session fraction (0.1–0.5). |
| `--min-validation-score` | `0.35` | Absolute score floor for staging a challenger. |
| `--min-improvement` | `0.01` | Required score gain over the champion. |
| `--max-candidates` | `24` | Cap on mining configurations tried per cycle. |
| `--redact-text/--no-redact-text` | on | Redact typed content before storing traces. |

## Python API

```python
from mimichost.learning import SelfLearningLoop
from mimichost.mining import load_session_traces

traces = load_session_traces(["trace-a.json", "trace-b.json"])
loop = SelfLearningLoop("runs/learning")
record = loop.run_cycle(traces)
print(record.outcome, record.candidate_evaluation, record.notes)
```

To compare against an existing bundle, pass
`SelfLearningLoop("runs/learning", baseline_bundle="runs/mined")`; if the
baseline is approved, its approval remains attached to the archived baseline
only, never to a newly promoted challenger.

## Limits

* At least two unique authorised sessions are required before validation-based
  learning can run; the first cycle simply builds the trace library.
* The loop learns workflow/UI structure, not persona motor calibration. Refit
  persona profiles separately with `mimichost fit-persona`.
* Evaluation is sequence- and edge-based, not semantic; traces with very few
  repeated tasks may stay below the validation threshold and remain drafts.
* The workspace is single-writer; run one learning cycle at a time.
