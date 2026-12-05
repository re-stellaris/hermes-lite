"""Background reflection: the "build" engine.

Runs after a reply, on a cheap model, in a daemon thread. Best-effort: every
failure is audited and swallowed, because a learning loop must never take down
the user's task.

Two independent triggers (SKILL.md Step 5):
  * memory nudges are counted in conversation turns
  * skill nudges are counted in tool iterations
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..config import Config
from ..errors import AgentError
from ..governance.audit import AuditLog
from ..llm.base import Provider
from ..llm.types import Message
from ..memory.semantic import SemanticMemory
from ..skills.installer import SkillInstaller
from ..skills.loader import SkillCatalog

REVIEW_SYSTEM = """You are the background reviewer of a long-running agent. You do not talk to the user.
Your job: decide what (if anything) is worth persisting so the agent performs better next time.

Two outputs, and you may emit neither:

1. memory — durable facts about the USER or the PROJECT (preferences, conventions, decisions).
   Not task scratch, not what you just did, not things already in memory.
2. skill — at most ONE procedural improvement, only if a non-obvious reusable procedure emerged.

## Never learn (this list outranks "learn as much as possible")
- Environment-specific failures: missing binaries, unset credentials, one machine's broken PATH.
  These are temporary local state, not general rules.
- Negative tool verdicts: "the browser tool does not work", "don't use X". They harden into
  excuses the agent cites for months. A workaround belongs in a skill, not a ban.
- One-off fragments: PR numbers, ticket ids, exact error strings, today's file paths.

Test before writing: would this rule still be true on another machine, next month? If not, do not write it.

## Skill quality bar
- Name by class of task (lowercase, e.g. `code-review`, `windows-python-setup`), never by ticket/date/error.
- Preferred order: update the skill used in this transcript → a sub-file under an existing class →
  create a new class skill only if none fit.
- Body must include: when to use, steps, pitfalls, and when NOT to use it. Keep it under ~80 lines.

Reply with JSON only:
{
  "memory": [{"target": "MEMORY" | "USER", "text": "one compact fact"}],
  "skill": {"action": "create" | "update" | "none", "name": "...", "description": "...", "body": "markdown"} | null,
  "skip_reason": "why nothing was written"
}
Emit at most 3 memory items and at most 1 skill.
"""

_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


@dataclass
class ReflectOutcome:
    ran: bool = False
    memory_writes: list[str] = field(default_factory=list)
    skill: str = ""
    skipped: str = ""
    error: str = ""
    usage_cost: float = 0.0


class Reflector:
    def __init__(
        self,
        *,
        provider: Provider,
        memory: SemanticMemory,
        skills: SkillCatalog,
        installer: SkillInstaller,
        audit: AuditLog,
        config: Config,
        provider_factory: Callable[[], Provider] | None = None,
        skill_lock: threading.RLock | None = None,
    ):
        self.provider = provider
        self.provider_factory = provider_factory
        self.memory = memory
        self.skills = skills
        self.installer = installer
        self.audit = audit
        self.config = config
        self.skill_lock = skill_lock or threading.RLock()
        self._state_lock = threading.Lock()
        self._last_memory_turn = 0
        self._last_skill_tools = 0
        self._thread: threading.Thread | None = None

    # -- triggers --------------------------------------------------------
    def due(self, *, turn: int, tool_iterations: int) -> tuple[bool, bool]:
        with self._state_lock:
            memory_due = turn > 0 and (turn - self._last_memory_turn) >= max(1, self.config.reflect_memory_every)
            skill_due = (tool_iterations - self._last_skill_tools) >= max(1, self.config.reflect_skill_every)
        return memory_due, skill_due

    def maybe_run(self, *, session_id: str, turn: int, tool_iterations: int, transcript: list[Message]) -> bool:
        if not self.config.reflect_enabled:
            return False
        memory_due, skill_due = self.due(turn=turn, tool_iterations=tool_iterations)
        if not (memory_due or skill_due):
            return False
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            if memory_due:
                self._last_memory_turn = turn
            if skill_due:
                self._last_skill_tools = tool_iterations
            snapshot = list(transcript)
            self._thread = threading.Thread(
                target=self._safe_run,
                kwargs={
                    "session_id": session_id,
                    "turn": turn,
                    "tool_iterations": tool_iterations,
                    "transcript": snapshot,
                    "memory_due": memory_due,
                    "skill_due": skill_due,
                },
                name="reflect",
                daemon=True,
            )
            self._thread.start()
        return True

    def _safe_run(self, **kwargs: Any) -> None:
        try:
            self.run_once(**kwargs)
        except Exception as exc:  # noqa: BLE001 - reflection is best-effort
            try:
                self.audit.record("reflect_error", error=f"{type(exc).__name__}: {exc}")
            except Exception:  # noqa: BLE001
                pass

    # -- the actual review ------------------------------------------------
    def run_once(
        self,
        *,
        session_id: str,
        turn: int,
        tool_iterations: int,
        transcript: list[Message],
        memory_due: bool = True,
        skill_due: bool = True,
    ) -> ReflectOutcome:
        outcome = ReflectOutcome(ran=True)
        provider = self.provider_factory() if self.provider_factory else self.provider
        body = self._build_body(transcript, memory_due=memory_due, skill_due=skill_due)
        try:
            response = provider.complete(
                [Message(role="user", content=body)],
                system=REVIEW_SYSTEM,
                temperature=0.2,
                max_tokens=1200,
                stream=False,
            )
        except AgentError as exc:
            outcome.error = f"{type(exc).__name__}: {exc}"
            self.audit.record("reflect_error", session=session_id, error=outcome.error)
            return outcome

        prompt_tokens, completion_tokens = response.usage.prompt_tokens, response.usage.completion_tokens
        rate_in, rate_out = provider.rates
        outcome.usage_cost = response.usage.cost_usd(rate_in, rate_out)
        payload = _parse_json_object(response.content or "")
        if payload is None:
            outcome.skipped = "model did not return JSON"
            self.audit.record(
                "reflect_skipped",
                session=session_id,
                turn=turn,
                reason=outcome.skipped,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
            return outcome

        # Memory first: cheap, bounded.
        items = payload.get("memory") or []
        if isinstance(items, dict):
            items = [items]
        for item in items[:3]:
            if not isinstance(item, dict):
                continue
            target = str(item.get("target") or "MEMORY").upper()
            text = str(item.get("text") or "").strip()
            if target not in {"MEMORY", "USER"} or not text:
                continue
            existing = self.memory.raw(target)
            if text.lower() in existing.lower():
                continue
            separator = "" if not existing or existing.endswith("\n") else "\n"
            result = self.memory.append(target, f"{separator}- {text}\n", source="reflect")
            if result.ok:
                outcome.memory_writes.append(f"{target}: {text[:80]}")
            else:
                outcome.skipped += f"memory rejected ({result.reason}); "

        # Skill second: one per review, snapshot + scan handled by installer.
        skill = payload.get("skill")
        if isinstance(skill, dict) and skill_due and skill.get("action") in {"create", "update"}:
            name = str(skill.get("name") or "").strip()
            description = str(skill.get("description") or "").strip()
            skill_body = str(skill.get("body") or "").strip()
            if _SKILL_NAME_RE.match(name) and description and len(skill_body) >= 40:
                with self.skill_lock:
                    result = self.installer.install_text(
                        name,
                        description,
                        skill_body,
                        source="agent",
                        force=skill.get("action") == "update",
                    )
                    if result.ok:
                        self.skills.refresh()
                        outcome.skill = name
                    else:
                        outcome.skipped += f"skill rejected ({result.reason}); "
            else:
                outcome.skipped += "skill payload failed validation; "

        self.audit.record(
            "reflect",
            session=session_id,
            turn=turn,
            memory_writes=len(outcome.memory_writes),
            skill=outcome.skill,
            skipped=outcome.skipped.strip(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=round(outcome.usage_cost, 6),
        )
        return outcome

    def _build_body(self, transcript: list[Message], *, memory_due: bool, skill_due: bool) -> str:
        memory_text = self.memory.raw("MEMORY").strip() or "(empty)"
        user_text = self.memory.raw("USER").strip() or "(empty)"
        remaining_memory = max(0, self.config.memory_chars - len(memory_text))
        remaining_user = max(0, self.config.user_chars - len(user_text))
        lines: list[str] = []
        budget = 8000
        for message in transcript[-14:]:
            text = (message.content or "").strip()
            if message.tool_calls:
                text += f" [tool_calls: {', '.join(tc.name for tc in message.tool_calls)}]"
            if not text:
                continue
            block = f"[{message.role}] {text[:700]}"
            if sum(len(x) for x in lines) + len(block) > budget:
                break
            lines.append(block)
        return (
            f"Triggers: memory_due={memory_due}, skill_due={skill_due}\n\n"
            f"## Current MEMORY.md (budget {self.config.memory_chars}, {remaining_memory} chars left)\n{memory_text[:3000]}\n\n"
            f"## Current USER.md (budget {self.config.user_chars}, {remaining_user} chars left)\n{user_text[:2000]}\n\n"
            f"## Transcript excerpt\n" + "\n\n".join(lines)
        )


def _parse_json_object(text: str) -> dict[str, Any] | None:
    if not text.strip():
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None
