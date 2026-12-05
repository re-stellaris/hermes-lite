"""System prompt assembly.

Built once per session (frozen memory snapshot + skill catalog), and rebuilt
only when the skill catalog changes. Keeping the prefix stable is what makes
provider-side prefix caching actually pay off.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from .config import Config

IDENTITY = """You are Hermes Lite, a local long-running agent (a small implementation of the Hermes playbook).
You work in a real workspace with real tools; you are not a chat toy.

## How to work
- Read before you write. Verify with tools instead of guessing; never claim you ran something you did not.
- For multi-step work, call todo_write and keep exactly one item in_progress.
- When a task matches an installed skill, load it before improvising.
- Durable facts (user preferences, project conventions) go in memory with `remember`; task scratch stays in the transcript.
- If a tool fails, read the error and adapt. Do not repeat the identical call.
- Answer in the user's language. Be concise; cite workspace-relative paths.
- Safety rules are enforced outside you: destructive commands may be blocked or need approval. Work with the gate, not around it.
"""


def build_system_prompt(
    config: Config,
    *,
    memory_snapshot: str,
    skill_catalog: str,
    core_tools: list[str],
    deferred_tools: list[str],
    session_id: str,
) -> str:
    now = datetime.now().astimezone()
    parts: list[str] = [
        IDENTITY,
        (
            "## Environment\n"
            f"- Time: {now.strftime('%Y-%m-%d %H:%M %Z')}\n"
            f"- OS: {sys.platform}\n"
            f"- Workspace: {config.workspace}\n"
            f"- Agent home: {config.home}\n"
            f"- Session: {session_id}\n"
            f"- Approval mode: {config.security_mode} (low/medium/high risk gates apply)\n"
        ),
    ]
    if memory_snapshot.strip():
        parts.append("## Memory snapshot (frozen at session start; use `remember` for new facts)\n" + memory_snapshot.strip())
    else:
        parts.append("## Memory snapshot\n(empty — nothing remembered yet)")
    if skill_catalog.strip():
        parts.append(
            "## Skills (Level 0 catalog: names + descriptions only)\n"
            "Load with `skill_load` only when the task matches.\n\n" + skill_catalog.strip()
        )
    else:
        parts.append("## Skills\n(no skills installed)")
    parts.append(
        "## Tools\n"
        f"Core (always available): {', '.join(core_tools)}\n"
        + (
            f"Deferred (discover with tool_search → tool_describe → tool_call): {', '.join(deferred_tools)}"
            if deferred_tools
            else "Deferred: none"
        )
    )
    return "\n\n".join(parts)


def nudge_memory(turn: int, every: int) -> str | None:
    if every > 0 and turn > 0 and turn % every == 0:
        return (
            f"[system nudge] This is turn {turn}. If the user stated a durable preference or a project "
            "convention that is not in memory yet, call `remember` now. Skip if nothing new."
        )
    return None


def workspace_label(path: Path) -> str:
    return str(path)
