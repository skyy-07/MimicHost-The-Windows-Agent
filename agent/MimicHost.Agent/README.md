# MimicHost.Agent

A minimal .NET 8 Windows actuation service. It executes input primitives sent by
the Python simulation core over loopback TCP. It contains no simulation logic,
no networking beyond the listener, and no persistence.

> **Authorised lab use only.** This process sends real mouse and keyboard input
> and can launch allow-listed programs. Use it only on systems you own or are
> explicitly authorised to test. See [../../docs/RESPONSIBLE_USE.md](../../docs/RESPONSIBLE_USE.md).

## Build

Requires Windows 10/11 and the .NET 8 SDK.

```powershell
dotnet build -c Release
```

Output: `bin\Release\net8.0-windows\MimicHost.Agent.exe`.

The project targets `net8.0-windows` and uses nullable reference types. It is
not built by the Linux CI job; a separate Windows job compiles it.

## Run

```powershell
# Input only, no process launching, token required.
.\MimicHost.Agent.exe --token "long-random-secret"

# Allow the applications a persona needs.
.\MimicHost.Agent.exe --allow chrome.exe --allow outlook.exe --token "long-random-secret"

# Lab VM: allow launching and create processes in the shell context.
.\MimicHost.Agent.exe --allow chrome.exe --spoof-parent --token "long-random-secret"
```

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--bind <addr>` | `127.0.0.1` | Listener interface. Non-loopback requires `--allow-remote`. |
| `--port <n>` | `8787` | Listener port. |
| `--backend <name>` | `sendinput` | `sendinput` or `interception`. |
| `--allow <exe>` | — | Allow-list entry; repeatable; also enables launch. |
| `--allow-launch` | off | Enable launching without an allow-list entry. Not recommended. |
| `--spoof-parent` | off | Create processes with `explorer.exe` as parent. |
| `--token <secret>` | none | Require this token in the `hello` handshake. |
| `--max-hours <n>` | `10` | Hard session limit. |
| `--allow-remote` | off | Permit binding a non-loopback address. |

## Protocol

Newline-delimited JSON over TCP. Requests carry an `id`; replies echo it.

```json
{"id": 1, "op": "hello", "args": {"token": "secret", "version": 1}}
{"id": 1, "ok": true, "data": {"agent": "MimicHost.Agent", "protocol": 1, "backend": "sendinput"}}
```

Operations: `hello`, `capabilities`, `ping`, `move`, `button`, `wheel`, `key`,
`text`, `launch`, `focus`, `sleep`, `abort`. See
[../../docs/ACTUATION.md](../../docs/ACTUATION.md) for arguments and semantics.

Coordinates are normalised `[0, 1]` over the virtual desktop. The agent converts
them to absolute pixels with `GetSystemMetrics(SM_XVIRTUALSCREEN, …)`.

## Safety model

* Loopback bind by default; remote bind requires an explicit flag.
* Optional token handshake; without it the first client is trusted.
* Process launch denied unless both the Python `SafetyPolicy` and the agent
  `AgentPolicy` allow the executable.
* Session limit (`--max-hours`) and `abort` op stop the loop.
* One client at a time; a second connection replaces the first.
* Every error is returned as `{"ok": false, "error": "..."}` rather than
  crashing the service.

The agent does not inject into other processes, load drivers, touch security
products, read credentials, or clear logs. Keep it that way.

## Layout

```
Program.cs              CLI parsing, policy wiring, Ctrl+C handling
AgentServer.cs          TCP listener, handshake, dispatch
AgentPolicy.cs          launch allow-list, token, session limit
Protocol/Messages.cs    request/reply DTOs and JSON helpers
Input/IInputBackend.cs  primitive interface
Input/SendInputBackend.cs   documented SendInput backend
Input/InterceptionBackend.cs optional Interception driver backend
Input/KeyMap.cs         key-name to virtual-key/Unicode mapping
Win/ProcessLauncher.cs  CreateProcess with optional parent attribute
Win/ShellLauncher.cs    Shell.Application COM launch
Win/WindowManager.cs    focus a visible window by title substring
app.manifest            requested execution level (asInvoker)
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `invalid --bind address` | Use a literal IPv4 address. |
| `refusing to bind a non-loopback address` | Add `--allow-remote` only on an isolated lab network. |
| `interception backend unavailable` | Install the driver and put `interception.dll` beside the exe, or use `--backend sendinput`. |
| `process launching is disabled` | Start with `--allow <exe>` or `--allow-launch`. |
| `handshake required` | Pass the same `--token` value to the Python client. |
| Window focus fails | Match a substring of the window title; launch the app first. |
