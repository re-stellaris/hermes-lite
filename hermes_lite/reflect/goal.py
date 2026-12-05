"""Goal loop: a cross-turn objective with a small judge.

The judge is deliberately a separate, cheap call. It never touches the system
prompt or the toolset, so the prefix cache stays warm. Judge failures fail
open (keep going) and the round cap is the backstop.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..llm.base import Provider
from ..llm.types import Message

JUDGE_SYSTEM = """You are a strict completion judge for an autonomous agent.

Decide whether the goal is satisfied, based only on evidence in the transcript.
Do not be generous: "probably done", "looks like it will work", or "the agent says
it is done" are NOT evidence. Tests passing, files observed, command output, or
explicit user confirmation are evidence.

Reply with JSON only, no prose:
{"satisfied": true, "reason": "one sentence citing the evidence"}
or
{"satisfied": false, "reason": "what is still missing"}
"""


@dataclass
class Goal:
    objective: str
    done_criteria: str
    rounds: int = 0
    max_rounds: int = 20
    active: bool = True
    created_at: str = ""
    updated_at: str = ""
    last_verdict: str = ""
    last_reason: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def new(cls, objective: str, done_criteria: str, max_rounds: int = 20) -> "Goal":
        now = _now()
        return cls(objective=objective, done_criteria=done_criteria, max_rounds=max_rounds, created_at=now, updated_at=now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "done_criteria": self.done_criteria,
            "rounds": self.rounds,
            "max_rounds": self.max_rounds,
            "active": self.active,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_verdict": self.last_verdict,
            "last_reason": self.last_reason,
            "history": self.history[-20:],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Goal":
        return cls(
            objective=str(data.get("objective") or ""),
            done_criteria=str(data.get("done_criteria") or ""),
            rounds=int(data.get("rounds") or 0),
            max_rounds=int(data.get("max_rounds") or 20),
            active=bool(data.get("active", True)),
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
            last_verdict=str(data.get("last_verdict") or ""),
            last_reason=str(data.get("last_reason") or ""),
            history=list(data.get("history") or []),
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class GoalStore:
    def __init__(self, path: Path, *, max_rounds: int = 20):
        self.path = Path(path)
        self.max_rounds = max_rounds

    def load(self) -> Goal | None:
        if not self.path.is_file():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._backup()
            return None
        payload = data.get("goal") if isinstance(data, dict) else None
        if not isinstance(payload, dict):
            return None
        return Goal.from_dict(payload)

    def current(self) -> Goal | None:
        goal = self.load()
        return goal if goal and goal.active else None

    def set_goal(self, objective: str, done_criteria: str) -> Goal:
        goal = Goal.new(objective.strip(), done_criteria.strip(), self.max_rounds)
        self._save(goal)
        return goal

    def record_round(self, satisfied: bool, reason: str) -> Goal | None:
        goal = self.current()
        if goal is None:
            return None
        goal.rounds += 1
        goal.last_verdict = "satisfied" if satisfied else "continue"
        goal.last_reason = reason
        goal.updated_at = _now()
        goal.history.append({"round": goal.rounds, "satisfied": satisfied, "reason": reason, "ts": goal.updated_at})
        if satisfied:
            goal.active = False
        self._save(goal)
        return goal

    def complete(self, reason: str = "judge satisfied") -> Goal | None:
        goal = self.load()
        if goal is None:
            return None
        goal.active = False
        goal.last_verdict = "satisfied"
        goal.last_reason = reason
        goal.updated_at = _now()
        self._save(goal)
        return goal

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()

    def _save(self, goal: Goal) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".goal-{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps({"goal": goal.to_dict()}, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def _backup(self) -> None:
        try:
            self.path.replace(self.path.with_suffix(".json.bak"))
        except OSError:
            pass


class GoalJudge:
    def __init__(self, provider: Provider, *, model: str | None = None):
        self.provider = provider
        self.model = model

    def judge(self, goal: Goal, transcript: list[Message]) -> tuple[bool, str]:
        if self.provider.name == "offline":
            # No real judge brain offline: stop after one round instead of
            # spinning 20 fake rounds.
            return True, "offline mode: no judge model available; stopping after one round"
        lines: list[str] = []
        budget = 6000
        for message in reversed(transcript[-12:]):
            text = (message.content or "").strip()
            if not text and message.tool_calls:
                text = "tool_calls: " + ", ".join(tc.name for tc in message.tool_calls)
            if not text:
                continue
            block = f"[{message.role}] {text[:800]}"
            if sum(len(x) for x in lines) + len(block) > budget:
                break
            lines.append(block)
        body = (
            f"Goal: {goal.objective}\n\nDone criteria: {goal.done_criteria}\n\n"
            f"Round: {goal.rounds + 1}/{goal.max_rounds}\n\n"
            "Transcript (oldest to newest):\n" + "\n\n".join(reversed(lines))
        )
        try:
            response = self.provider.complete(
                [Message(role="user", content=body)],
                system=JUDGE_SYSTEM,
                temperature=0.0,
                max_tokens=300,
                stream=False,
            )
        except Exception as exc:  # noqa: BLE001 - fail open per design
            return False, f"judge error ({type(exc).__name__}: {exc}); continuing"
        satisfied, reason = _parse_verdict(response.content or "")
        return satisfied, reason


def _parse_verdict(text: str) -> tuple[bool, str]:
    if not text.strip():
        return False, "judge returned empty response; continuing"
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start : end + 1])
            satisfied = bool(data.get("satisfied"))
            return satisfied, str(data.get("reason") or "")
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    lowered = text.strip().lower()
    if lowered.startswith("true") or '"satisfied": true' in lowered:
        return True, text.strip()[:300]
    return False, "judge response was not parseable as JSON; continuing"
