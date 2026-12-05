"""Progressive disclosure: tool_search / tool_describe / tool_call.

Core tools are always visible; everything else is discovered on demand so the
per-turn schema stays small. ``tool_call`` routes through the agent's guarded
execution path, so approval and audit still apply.
"""

from __future__ import annotations

from typing import Any

from ..risk import Risk
from .spec import ToolContext, ToolResult, ToolSpec, object_schema

META_TOOLS = {"tool_search", "tool_describe", "tool_call"}
MAX_BATCH = 10


def _registry(ctx: ToolContext):
    if ctx.registry is None:
        raise RuntimeError("tool registry is not available")
    return ctx.registry


def tool_search(args: dict, ctx: ToolContext) -> ToolResult:
    registry = _registry(ctx)
    query = str(args.get("query") or "").strip()
    limit = max(1, min(20, int(args.get("limit") or 8)))
    matches = registry.search(query, limit=limit)
    if not matches:
        return ToolResult.success(
            f"no deferred tools match {query!r}. Deferred tools: " + ", ".join(s.name for s in registry.deferred())
        )
    lines = [f"# {len(matches)} tool(s) matching {query!r}"]
    for spec in matches:
        lines.append(f"- {spec.name} ({spec.toolset}, risk={spec.effective_risk().label}): {spec.description}")
    lines.append("\nUse tool_describe for the full schema, then tool_call to run them (batch up to 10).")
    return ToolResult.success("\n".join(lines))


def tool_describe(args: dict, ctx: ToolContext) -> ToolResult:
    registry = _registry(ctx)
    raw = args.get("names") or args.get("name") or []
    names = [raw] if isinstance(raw, str) else [str(n) for n in raw]
    if not names:
        return ToolResult.failure("names must be a non-empty string or array")
    blocks: list[str] = []
    for name in names:
        spec = registry.get(name)
        if spec is None:
            blocks.append(f"## {name}\n(unknown tool)")
            continue
        schema = spec.parameters
        blocks.append(
            f"## {name} ({spec.toolset}, risk={spec.effective_risk().label}, deferred={spec.deferred})\n"
            f"{spec.description}\n```json\n{_pretty(schema)}\n```"
        )
    return ToolResult.success("\n\n".join(blocks))


def tool_call(args: dict, ctx: ToolContext) -> ToolResult:
    registry = _registry(ctx)
    calls = args.get("calls")
    if not isinstance(calls, list) or not calls:
        return ToolResult.failure("calls must be a non-empty array of {name, arguments}")
    if len(calls) > MAX_BATCH:
        return ToolResult.failure(f"at most {MAX_BATCH} calls per batch")
    if ctx.execute_tool is None:
        return ToolResult.failure("tool_call is unavailable in this session")
    blocks: list[str] = []
    for index, call in enumerate(calls, 1):
        if not isinstance(call, dict):
            blocks.append(f"## {index}. (invalid call)\nERROR: call must be an object")
            continue
        name = str(call.get("name") or "").strip()
        arguments = call.get("arguments") or {}
        if name in META_TOOLS:
            blocks.append(f"## {index}. {name}\nERROR: nested disclosure calls are not allowed")
            continue
        if not isinstance(arguments, dict):
            blocks.append(f"## {index}. {name}\nERROR: arguments must be an object")
            continue
        spec = registry.get(name)
        if spec is None:
            blocks.append(f"## {index}. {name}\nERROR: unknown tool; use tool_search")
            continue
        result = ctx.execute_tool(name, arguments)
        blocks.append(f"## {index}. {name} → {'ok' if result.ok else 'error'}\n{result.to_model_text()}")
    return ToolResult.success("\n\n".join(blocks))


def _pretty(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, indent=2)


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="tool_search",
            description="Search deferred tools (network, git read-only, skill authoring). Core tools are always visible and need no search.",
            parameters=object_schema(
                {"query": {"type": "string", "description": "Keywords, e.g. 'http' or 'git log'"}, "limit": {"type": "integer"}},
                ["query"],
            ),
            handler=tool_search,
            risk=Risk.LOW,
            toolset="discovery",
        ),
        ToolSpec(
            name="tool_describe",
            description="Show the full JSON schema and risk level of one or more tools before calling them.",
            parameters=object_schema(
                {
                    "names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 10,
                    }
                },
                ["names"],
            ),
            handler=tool_describe,
            risk=Risk.LOW,
            toolset="discovery",
        ),
        ToolSpec(
            name="tool_call",
            description="Execute up to 10 tool calls by name (for deferred tools). Same approval and audit rules as direct calls.",
            parameters=object_schema(
                {
                    "calls": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": MAX_BATCH,
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "arguments": {"type": "object"},
                            },
                            "required": ["name"],
                        },
                    }
                },
                ["calls"],
            ),
            handler=tool_call,
            risk=Risk.MEDIUM,
            toolset="discovery",
        ),
    ]
