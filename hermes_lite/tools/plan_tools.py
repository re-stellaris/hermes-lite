"""Planning tools: a small todo list and goal setting."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from ..risk import Risk
from .spec import ToolContext, ToolResult, ToolSpec, object_schema

VALID_STATUS = {"pending", "in_progress", "completed"}
MARKS = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}


def _todos_path(ctx: ToolContext) -> Path:
    return ctx.home / "state" / "todos.json"


def todo_write(args: dict, ctx: ToolContext) -> ToolResult:
    raw = args.get("todos")
    if not isinstance(raw, list) or not raw:
        return ToolResult.failure("todos must be a non-empty array")
    if len(raw) > 50:
        return ToolResult.failure("at most 50 todos")
    items: list[dict] = []
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            return ToolResult.failure(f"todos[{i}] must be an object")
        content = str(entry.get("content") or "").strip()
        status = str(entry.get("status") or "pending")
        if not content:
            return ToolResult.failure(f"todos[{i}].content must not be empty")
        if status not in VALID_STATUS:
            return ToolResult.failure(f"todos[{i}].status must be one of {sorted(VALID_STATUS)}")
        items.append({"content": content, "status": status})
    path = _todos_path(ctx)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".todos.tmp-{uuid.uuid4().hex[:8]}")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    rendered = "\n".join(f"- {MARKS[item['status']]} {item['content']}" for item in items)
    done = sum(1 for item in items if item["status"] == "completed")
    return ToolResult.success(f"# todos ({done}/{len(items)} done)\n{rendered}")


def goal_set(args: dict, ctx: ToolContext) -> ToolResult:
    if ctx.goal_store is None:
        raise RuntimeError("goal store is not available")
    objective = str(args.get("objective") or "").strip()
    criteria = str(args.get("done_criteria") or "").strip()
    if not objective or not criteria:
        return ToolResult.failure("objective and done_criteria are both required")
    goal = ctx.goal_store.set_goal(objective, criteria)
    return ToolResult.success(
        f"goal set: {goal.objective}\n完成判据: {goal.done_criteria}\n"
        f"我会在每轮结束后自检，最多续跑 {ctx.config.goal_max_rounds} 轮；你随时可以打断。"
    )


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="todo_write",
            description=(
                "Replace the session todo list. Use for multi-step tasks (3+ steps); "
                "exactly one item should be in_progress. Skip it for single-step work."
            ),
            parameters=object_schema(
                {
                    "todos": {
                        "type": "array",
                        "maxItems": 50,
                        "items": {
                            "type": "object",
                            "properties": {
                                "content": {"type": "string"},
                                "status": {"type": "string", "enum": sorted(VALID_STATUS)},
                            },
                            "required": ["content"],
                        },
                    }
                },
                ["todos"],
            ),
            handler=todo_write,
            risk=Risk.LOW,
            toolset="plan",
        ),
        ToolSpec(
            name="goal_set",
            description=(
                "Set a cross-turn goal. A judge checks the done_criteria after each turn and continues "
                "the session automatically until it is met or the round cap is hit. "
                "Write concrete, evidence-checkable criteria ('tests pass and git status is clean'), not vibes."
            ),
            parameters=object_schema(
                {
                    "objective": {"type": "string"},
                    "done_criteria": {"type": "string"},
                },
                ["objective", "done_criteria"],
            ),
            handler=goal_set,
            risk=Risk.LOW,
            toolset="plan",
        ),
    ]
