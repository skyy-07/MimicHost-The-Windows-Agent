"""Wire protocol between the Python core and the Windows actuation agent.

Transport is newline-delimited JSON over a loopback TCP socket.  Loopback
rather than a named pipe because it is trivially testable from Linux CI, and
the message format is identical if a pipe transport is added later.

Every request carries a monotonically increasing ``id``; every reply echoes
it, so a client can pipeline without confusion.  The protocol is deliberately
small: the agent knows how to move a cursor, press a key, focus a window and
launch a process, and nothing else.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "PROTOCOL_VERSION",
    "AgentError",
    "Ops",
    "Reply",
    "Request",
]

PROTOCOL_VERSION = 1

Ops = Literal[
    "hello",
    "capabilities",
    "ping",
    "move",
    "button",
    "wheel",
    "key",
    "text",
    "launch",
    "focus",
    "sleep",
    "abort",
]


class AgentError(RuntimeError):
    """Raised when the remote agent rejects or fails a command."""


@dataclass(frozen=True, slots=True)
class Request:
    id: int
    op: str
    args: dict[str, Any] = field(default_factory=dict)

    def encode(self) -> bytes:
        return (json.dumps({"id": self.id, "op": self.op, "args": self.args}) + "\n").encode()

    @staticmethod
    def decode(line: bytes | str) -> Request:
        payload = json.loads(line)
        if not isinstance(payload, dict) or "op" not in payload:
            raise AgentError(f"malformed request: {payload!r}")
        return Request(int(payload.get("id", 0)), str(payload["op"]), dict(payload.get("args") or {}))


@dataclass(frozen=True, slots=True)
class Reply:
    id: int
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @staticmethod
    def decode(line: bytes | str) -> Reply:
        payload = json.loads(line)
        return Reply(
            id=int(payload.get("id", 0)),
            ok=bool(payload.get("ok", False)),
            data=dict(payload.get("data") or {}),
            error=payload.get("error"),
        )

    def raise_for_status(self) -> dict[str, Any]:
        if not self.ok:
            raise AgentError(self.error or "agent reported failure")
        return self.data
