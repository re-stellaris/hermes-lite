"""Append-only JSONL audit log, one file per UTC day.

Every tool call records: tool, args digest + redacted preview, risk, approval
decision, duration, ok/error, and a short result preview. This is the "trace
any tool call back to its input and output" requirement from Step 8.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .redact import redact_text


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()[:16]


class AuditLog:
    def __init__(self, directory: Path, *, session_id: str = "", echo: bool = False):
        self.directory = Path(directory)
        self.session_id = session_id
        self.echo = echo
        self._lock = threading.Lock()

    def _path(self, now: datetime) -> Path:
        return self.directory / f"{now.strftime('%Y-%m-%d')}.jsonl"

    def record(self, event: str, **fields: Any) -> dict[str, Any]:
        now = _utcnow()
        entry: dict[str, Any] = {
            "ts": now.isoformat(timespec="milliseconds"),
            "event": event,
            "session": self.session_id,
        }
        entry.update(fields)
        line = json.dumps(entry, ensure_ascii=False, default=str, sort_keys=True)
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            with self._path(now).open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")
        if self.echo:
            print(f"[audit] {line}", flush=True)
        return entry

    def tool_call(
        self,
        *,
        tool: str,
        args: dict[str, Any],
        risk: str,
        decision: str,
        ok: bool,
        duration_ms: float,
        reason: str = "",
        result: str = "",
        turn: int = 0,
        iteration: int = 0,
    ) -> dict[str, Any]:
        preview = json.dumps(args, ensure_ascii=False, default=str)
        return self.record(
            "tool_call",
            tool=tool,
            turn=turn,
            iteration=iteration,
            args_digest=digest(preview),
            args_preview=redact_text(preview[:600]),
            risk=risk,
            decision=decision,
            reason=reason,
            ok=ok,
            duration_ms=round(duration_ms, 1),
            result_preview=redact_text((result or "")[:600]),
        )

    def read(self, *, days: int = 1, limit: int = 200) -> list[dict[str, Any]]:
        if not self.directory.is_dir():
            return []
        files = sorted(self.directory.glob("*.jsonl"))[-max(1, days) :]
        out: list[dict[str, Any]] = []
        for path in files:
            try:
                for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if line:
                        try:
                            out.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
            except OSError:
                continue
        return out[-limit:]

    def read_session(self, session_id: str, *, limit: int = 500) -> list[dict[str, Any]]:
        return [e for e in self.read(days=14, limit=10_000) if e.get("session") == session_id][-limit:]
