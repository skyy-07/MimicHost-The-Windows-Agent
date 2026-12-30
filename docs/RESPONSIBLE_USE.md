# Responsible use

MimicHost is a **cyber-range and research tool**. It simulates the input
behaviour of a human knowledge worker so that defenders can generate realistic
telemetry, tune detections, and measure how easily synthetic activity is
separated from real activity.

It is not a general-purpose automation or evasion product. The project is
published under Apache-2.0, but the licence does not grant permission to use it
unlawfully.

## Authorised use

Use MimicHost only when **all** of the following are true:

1. You own the target host, or you have written authorisation from the owner.
2. The activity is inside a declared scope: a cyber range, a lab, a test
   virtual machine, or a red-team engagement with rules of engagement.
3. You have told the people operating the environment that synthetic input will
   be generated, and you have an agreed stop condition.
4. You comply with applicable law, including computer-misuse, privacy,
   employment, and data-protection law in your jurisdiction.

Typical legitimate uses:

* generating background activity for a detection-engineering range;
* building a labelled corpus of synthetic vs. real user behaviour;
* testing whether a UEBA or EDR product over- or under-triggers on normal work;
* teaching human-factors or telemetry-analysis courses;
* research on behavioural biometrics and anti-detection.

## Prohibited use

Do not use MimicHost to:

* access a system you do not own or are not authorised to test;
* impersonate a real named person without their consent;
* defeat a security control on a production system you do not own;
* manufacture evidence, falsify an audit trail, or mislead an investigation;
* automate account creation, credential stuffing, spam, or fraud;
* run on a host where the operator cannot see or stop the agent.

The engine deliberately does **not** implement and must not be extended to
implement:

* process injection, DLL hollowing, or reflective loading;
* credential theft, token theft, or LSASS access;
* disabling, uninstalling, or tampering with security products;
* log deletion, event-log clearing, or timestomping;
* network exploitation, lateral movement, or command-and-control;
* ransomware, persistence, or any destructive payload.

## Safety mechanisms in the code

MimicHost defaults to doing nothing:

| Control | Default | Effect |
| --- | --- | --- |
| Live replay | off | `--live` requires `--arm`; without it the CLI exits with code 2. |
| Process launch (Python) | denied | `SafetyPolicy.allow_launch` is `False`; only named allow-list entries pass. |
| Process launch (agent) | denied | The agent requires `--allow <exe>` or an explicit `--allow-launch`. |
| Bind address | loopback | The agent refuses a non-loopback bind without `--allow-remote`. |
| Agent handshake | optional token | `--token` makes every connection prove possession before any input. |
| Session length | bounded | Plans over `max_duration_s` are rejected; the agent has `--max-hours`. |
| Event count | bounded | Plans over `max_events` are rejected. |
| Kill switch | available | Set `SafetyPolicy.kill_switch` to a file path; replay aborts while it exists. |
| Recording | on for armed replay | `RecordingBackend` writes a JSONL command trace next to the plan. |
| Settings | non-sensitive only | TOML preferences (`~/.config/mimichost/config.toml` / `.mimichost.toml`) strictly reject secrets, tokens, `live`/`arm`, allow-lists, and consent/approval flags. |

The agent requires a token whenever it is not isolated to a single-user lab VM;
pass the same value with `--token` on the `simulate` command:

```powershell
MimicHost.Agent.exe --allow chrome.exe --token "long-random-secret"
```

```bash
mimichost simulate --live --arm --allow chrome.exe --token "long-random-secret"
```

## Parent-process spoofing

The agent has an opt-in `--spoof-parent` mode that creates a process with
`explorer.exe` as its parent using `PROC_THREAD_ATTRIBUTE_PARENT_PROCESS`. This
is a documented Windows process-creation facility, not an exploit. It exists
because process lineage is a legitimate feature for defenders to test, and
because launching an application from the shell context is what a real desk
worker does.

This mode is:

* off by default;
* logged by the agent;
* still subject to the executable allow-list;
* still blocked unless process launching is explicitly enabled.

Do not use it to misattribute activity to a real user or to conceal activity
from an investigation. If your rules of engagement forbid parent spoofing, leave
it off; the rest of the engine works without it.

## Data handling

Simulation artefacts (`runs/*.json`, traces, DuckDB files) can contain
persona names, email-like strings, and document content. The generator uses
fictional names and example.com addresses, but treat generated artefacts as
**potentially sensitive**:

* keep them inside the range boundary;
* do not commit them to public repositories (the supplied `.gitignore` excludes
  `runs/` and local databases);
* delete them according to your engagement's retention policy;
* do not mix them with real user telemetry without a documented label.

### Screenshots and OCR/vision processing

Perception features capture desktop screenshots via the Windows agent.  Local
OCR (`Windows.Media.Ocr` or Tesseract) keeps pixels on the host, but treat
captured screenshots, OCR text, and transition findings as sensitive artefacts:
they can contain customer records, email contents, credentials on screen, or
other personal data.  Store them only inside the range/engagement boundary.

`VisionEndpointClient` is **opt-in** and uploads every screenshot it is given
to the configured HTTP endpoint.  Keep it disabled unless the engagement
explicitly authorises that transfer; prefer a local model endpoint on
`127.0.0.1`; never send customer, personal, credential, or regulated data to a
third-party service.  Screenshot upload is a data egress path just like any
other network transfer and must be covered by your rules of engagement.

### Persona calibration and consent

`mimichost fit-persona` (and `mimichost.fit_persona` / `fit_persona_from_paths`)
requires explicit consent metadata before reading telemetry: a non-empty
`--consent-ref` identifier and `--acknowledge-consent` (`acknowledge_consent=True`
in Python).  Without both, calibration refuses to run (exit code `2` in the CLI,
`ConsentRequiredError` in Python).

Calibration retains **only aggregate timing and cadence statistics**, motor
coefficients, known `AppKind` usage shares/dwell quantiles, hourly activity
histograms, sample counts, and fit diagnostics.  It never persists raw typed
content, keystroke characters or bigrams, window titles, URLs, domains, command
lines, usernames, hostnames, IP addresses, or file paths.  When `--source-id` is
omitted, `provenance.source_id` stores an anonymised SHA-256 fingerprint instead
of the input path.  See [CALIBRATION.md](CALIBRATION.md) for the schema and
retained/excluded field summary.

### Session traces and workflow mining

`RecordingBackend` session traces record raw typed text, window titles, and
UIA/OCR target labels by default. Passing `--redact-text` to `mimichost mine`
replaces typed text in the exported mined workflow templates, but raw session
traces still retain everything observed during capture. Treat session traces
(and any unredacted mined JSON artifacts) under the same authorisation,
retention, and privacy rules as screenshots: keep them inside the
range/engagement boundary, never commit real session captures to shared or
public repositories, and delete them when no longer needed.

`mimichost learn` persists traces in `<workspace>/traces/` for multi-cycle
learning. By default it redacts typed text and coalesced character keystrokes to
`{input_text}` before storage, but window titles, UIA/OCR labels, app names, and
timings remain. Treat the entire learning workspace (including `state.json`,
`candidates/`, `current/`, and `archive/`) as sensitive and keep it inside the
range boundary. Use `--no-redact-text` only when retaining raw typed content is
explicitly authorised and covered by the engagement's retention policy.

Self-learning promotions only ever write draft artifacts. They never inherit
approval, never execute input, and still require explicit review via
`mimichost review-mined --approve` before `run-mined` can load them. See
[SELF_LEARNING.md](SELF_LEARNING.md) for the algorithm and safeguards.

## Detection and disclosure

If you are evaluating a defence product, tell the vendor or the defending team
that you are using synthetic input. A detection that only works because it has
seen MimicHost's exact RNG is not a useful detection. The scoring code is
explicit about this: it reports the worst features rather than hiding them
behind a single composite number.

If you find a way to make MimicHost evade a specific production control in a way
that is not covered by an authorised engagement, report it to the maintainers
rather than publishing it.

## Reporting misuse

If you believe this project is being used against a system without
authorisation, contact the maintainers and the relevant system owner. The
maintainers cannot investigate third-party hosts, but they can document the
issue and, where appropriate, restrict distribution.
