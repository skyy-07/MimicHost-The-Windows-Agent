# Actuation guide

The simulation core never touches the operating system. It produces a
`RunPlan`; a backend replays it. This separation keeps the behavioural models
testable on Linux and puts every dangerous primitive behind an explicit policy.

> **Authorised use only.** Armed replay sends real mouse and keyboard input.
> Read [RESPONSIBLE_USE.md](RESPONSIBLE_USE.md) before running the agent.

## 1. Backends

| Backend | Where | Behaviour |
| --- | --- | --- |
| `DryRunBackend` | Python | Records commands; changes nothing. Default for tests and CI. |
| `RecordingBackend` | Python | Wraps another backend and appends every command to JSONL. |
| `AgentBackend` | Python | Streams commands to the Windows agent over loopback TCP. |

```python
from mimichost.actuation import AgentBackend, RecordingBackend, SafetyPolicy, replay_plan

policy = SafetyPolicy(
    allowed_executables=frozenset({"chrome.exe", "outlook.exe"}),
    allow_launch=True,
    max_duration_s=4 * 3600,
    kill_switch=Path("/tmp/mimichost.stop"),
)

backend = AgentBackend(port=8787, token="long-random-secret")
with RecordingBackend(backend, "runs/live.trace.jsonl") as rec:
    stats = replay_plan(plan, rec, persona=persona, speed=1.0, policy=policy)
```

`replay_plan` paces events at `speed ×` real time. `speed <= 0` sends them as
fast as possible, which is only useful with the dry-run backend. If
`policy.kill_switch` exists, replay raises `KeyboardInterrupt` before the next
event.

## 2. Wire protocol

Newline-delimited JSON over loopback TCP, default port `8787`. Every request
carries a monotonically increasing `id`; every reply echoes it.

```json
{"id": 1, "op": "hello", "args": {"token": "secret", "version": 1}}
{"id": 1, "ok": true, "data": {"agent": "MimicHost.Agent", "protocol": 1, "...": "..."}}
```

A reply is `{"id": n, "ok": true, "data": {...}}` or
`{"id": n, "ok": false, "error": "message"}`.

### Operations

| Op | Arguments | Notes |
| --- | --- | --- |
| `hello` | `token`, `version` | Handshake. Required first when the agent has a token. |
| `capabilities` | — | Returns version, backend name, hardware-level flag, host, screen size. |
| `ping` | — | Liveness check. |
| `move` | `x`, `y` | Normalised `[0, 1]` over the virtual desktop. |
| `button` | `button`, `down`, optional `x`, `y` | `left`, `right`, `middle`. Optional move before the button event. |
| `wheel` | `delta` | Positive scrolls up; `120` is one notch. |
| `key` | `key`, `down` | Key name understood by the agent's `KeyMap`. |
| `text` | `text` | Convenience path for literal text (the replay engine normally emits individual key events). |
| `launch` | `executable`, `arguments` | Policy-checked on both sides. |
| `focus` | `match` | Brings the first visible window whose title contains `match` to the foreground. |
| `screenshot` | optional `x`, `y`, `width`, `height` | Captures the virtual desktop (or a region) as base64 PNG plus screen geometry. |
| `ui_tree` | optional `hwnd`, `max_depth`, `max_nodes`, `timeout_ms` | Returns a bounded UIA control tree (with time budget) for the foreground/selected window. |
| `ui_find` | `name`, `automation_id`, `control_type`, optional `hwnd`, `max_depth`, `max_results`, `max_nodes`, `timeout_ms` | Finds matching UIA controls within node/queue/time budgets, with bounding boxes and enabled/offscreen flags. |
| `ui_invoke` | selector fields | Invokes/toggles/selects a matching enabled UIA control via UIA patterns. |
| `ui_set_text` | `text` + selector fields | Sets text through `ValuePattern`; fails if the control is read-only. |
| `sleep` | `ms` | Agent-side wait, clamped to 60 s. |
| `abort` | — | Stops the agent loop. |

The Python client sets `TCP_NODELAY` on the loopback socket so small
interactive commands are not delayed by Nagle coalescing.  The agent enables
PerMonitorV2 DPI awareness at startup so screenshots, UIA rectangles and
`SendInput` all use physical pixels on high-DPI or mixed-monitor desktops.

Coordinates on the wire are normalised so a plan generated for 1920×1080
replays correctly on a 2560×1440 desktop. The agent converts them to absolute
pixels before calling `SendInput`.

## 3. Building the agent

Requires Windows 10/11 and the .NET 8 SDK.

```powershell
cd agent\MimicHost.Agent
dotnet build -c Release
```

The executable lands in `bin\Release\net8.0-windows\MimicHost.Agent.exe`.

### Options

```text
--bind <address>      interface to listen on (default 127.0.0.1)
--port <n>            TCP port (default 8787)
--backend <name>      sendinput (default) | interception
--allow <exe>         allow launching this executable (repeatable; enables launch)
--allow-launch        enable launching without an allow-list entry (not recommended)
--spoof-parent        create processes with explorer.exe as parent
--token <secret>      require this token in the hello handshake
--max-hours <n>       hard session limit (default 10)
--allow-remote        permit binding a non-loopback address
```

Examples:

```powershell
# Minimal, safest live setup: input only, no process launching.
MimicHost.Agent.exe --token "secret"

# Allow the two applications the persona needs (canonical full paths).
MimicHost.Agent.exe `
    --allow "C:\Program Files\Google\Chrome\Application\chrome.exe" `
    --allow "C:\Program Files\Microsoft Office\root\Office16\OUTLOOK.EXE" `
    --token "secret"

# Lab VM only: allow launching and ask the shell to create the process.
MimicHost.Agent.exe `
    --allow "C:\Program Files\Google\Chrome\Application\chrome.exe" `
    --spoof-parent --token "secret"
```

The agent refuses a non-loopback bind unless `--allow-remote` is supplied. Even
then, put it behind a host firewall and a token; the protocol is unencrypted and
is not designed for a hostile network.

## 4. Input backends

### SendInput (default)

Uses documented `SendInput` with `MOUSEEVENTF_ABSOLUTE` /
`MOUSEEVENTF_VIRTUALDESK` and Unicode/scan-code key events. It needs no driver
and works on any Windows desktop.

Trade-off: Windows marks these events as injected (`LLKHF_INJECTED` /
`LLMHF_INJECTED` in low-level hooks). That is honest and detectable by design.
If your range specifically evaluates injected-input flags, use Interception.

### Interception (optional)

`InterceptionBackend` P/Invokes the [Interception](https://github.com/oblitum/Interception)
driver (`interception.dll`). It requires:

* the Interception driver installed on the target;
* `interception.dll` next to the agent executable or on `PATH`;
* a keyboard and mouse device context.

If the DLL or driver is unavailable at startup, the agent logs the error and
you should fall back to `sendinput`. The project does not ship or install the
driver.

### Key mapping

`Input/KeyMap.cs` translates names such as `enter`, `tab`, `backspace`,
`ctrl`, `shift`, `alt`, `f5`, and printable characters into virtual-key or
Unicode input. Unsupported names raise a protocol error rather than silently
doing nothing.

## 5. Process launching and lineage

`launch` is the only operation that creates a process, and it is guarded three
times:

1. `SafetyPolicy.allow_launch` must be true and the canonical executable path
   must match the Python allow-list (UNC/device paths are always rejected, and
   `C:\Temp\notepad.exe` will not match `C:\Windows\System32\notepad.exe`).
2. The agent resolves the executable to an existing canonical full path (no
   UNC/device paths, no control characters in arguments), checks
   `AgentPolicy.AllowLaunch`, and verifies the resolved full path is in the
   agent allow-list.
3. The agent's session limit must not have expired.

By default the agent uses `Process.Start` with `UseShellExecute = true`. That
lets the Windows shell create the process in the interactive user's context,
which produces ordinary shell lineage.

`--spoof-parent` switches to `CreateProcess` with
`PROC_THREAD_ATTRIBUTE_PARENT_PROCESS` set to `explorer.exe`. This is a
documented Windows facility for controlling parentage; it is not injection and
does not hide the child from security telemetry. It is opt-in because process
lineage is exactly the kind of feature defenders should test deliberately, not
accidentally.

`ShellLauncher` (COM `Shell.Application.ShellExecute`) is preferred when
available; `ProcessLauncher` is the fallback. Both are logged.

## 6. Running a live session

```bash
# 1. Start the agent on the Windows host.
#    MimicHost.Agent.exe --allow chrome.exe --allow outlook.exe --token secret

# 2. On the simulation host, generate and replay.
mimichost simulate \
    --hours 2 \
    --live --arm \
    --speed 1 \
    --allow chrome.exe --allow outlook.exe \
    --port 8787 \
    --token "long-random-secret"
```

Without `--arm`:

```text
Refusing to drive a live host without --arm. This software sends real mouse
and keyboard input; use it only on systems you own or are explicitly authorised
to test.
```

That is exit code 2, not a warning you can click through.

A JSONL trace is written next to the plan (`runs/plan.trace.jsonl`) by the
`RecordingBackend`, so every command sent to the agent is auditable.

## 6.1 Perception, OCR and verified transitions

Replay can verify screen state at `APP_LAUNCH`, `APP_SWITCH` and `MARK`
boundaries when an `OcrEngine` and/or `VisionEndpointClient` is configured:

```python
from mimichost.perception import ScreenStateVerifier, create_default_ocr_engine

verifier = ScreenStateVerifier(ocr_engine=create_default_ocr_engine())
stats = replay_plan(
    plan,
    backend,
    persona=persona,
    speed=1.0,
    policy=policy,
    state_verifier=verifier,
    verify_screen_transitions=True,
)
```

Unexpected dialogs, error banners, loading timeouts and perception failures are
recorded in `backend.stats.errors` and raise `ScreenStateTransitionError` by
default so the next step is blocked (`abort_on_state_error=False` records and
continues).  OCR, target grounding and opt-in vision-endpoint privacy details
are in [PERCEPTION.md](PERCEPTION.md).

## 7. Kill switch and session limits

* Python: `SafetyPolicy.kill_switch` points at a file. While the file exists,
  replay aborts before the next event.
* Python: plans longer than `max_duration_s` or larger than `max_events` are
  rejected before replay starts.
* Agent: `--max-hours` stops the loop once the session limit is reached.
* Agent: `abort` stops the loop immediately.

For a range exercise, create the kill-switch file from a separate terminal:

```bash
touch /tmp/mimichost.stop
```

## 8. Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| `Connection refused` | Agent not running, wrong port, or bound to a different interface. |
| `handshake required` | Agent has `--token`; pass the same token to `AgentBackend`. |
| `process launching is disabled` | Missing `--arm` / `--allow` on the Python side, or missing `--allow` on the agent. |
| `'foo.exe' is not allow-listed` | Allow-lists match canonical full paths (case-insensitively) and reject UNC/device paths and basename-only spoofing. |
| Cursor lands on the wrong monitor | The plan was generated for a different virtual-desktop geometry; regenerate with the target desktop size. |
| `no visible window matching ...` | `focus` matches window titles; launch the app first or use a broader substring. |
| Agent exits immediately | Check that the port is free and that the bind address is loopback (or pass `--allow-remote` deliberately). |

## 9. What the agent does not do

The agent has no networking, persistence, credential, or file-system
capability beyond launching an allow-listed executable and focusing a window. It
does not inject into other processes, does not load unsigned drivers, does not
modify security products, and does not clear logs. Keep it that way: those
capabilities belong in a different threat model and would make the tool
unsuitable for the defensive work it is meant to support.
