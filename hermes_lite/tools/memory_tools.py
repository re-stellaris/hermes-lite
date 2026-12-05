"""Memory tools: semantic write/read and episodic search (FTS5, zero LLM)."""

from __future__ import annotations

from ..errors import ToolError
from ..governance.threats import ThreatScanner
from ..risk import Risk
from .spec import ToolContext, ToolResult, ToolSpec, object_schema

# Recall is a prompt-injection choke point: sanitise on the way out, even though
# writes are already scanned. Old rows may predate a stricter rule set.
_RECALL_SCANNER = ThreatScanner(scope="context")


def _sanitize(text: str) -> str:
    return _RECALL_SCANNER.scan(text).sanitize()


def _memory(ctx: ToolContext):
    if ctx.memory is None:
        raise ToolError("memory layer is not available in this session")
    return ctx.memory


def remember(args: dict, ctx: ToolContext) -> ToolResult:
    memory = _memory(ctx)
    target = str(args.get("target") or "memory").upper()
    if target not in {"MEMORY", "USER"}:
        return ToolResult.failure("target must be 'memory' or 'user'")
    text = str(args.get("text") or "").strip()
    if not text:
        return ToolResult.failure("text must not be empty")
    mode = str(args.get("mode") or "append")
    if mode == "replace":
        result = memory.write(target, text, source="agent")
    else:
        existing = memory.raw(target)
        separator = "" if not existing or existing.endswith("\n") else "\n"
        bullet = f"{separator}- {text}\n"
        result = memory.append(target, bullet, source="agent")
    if not result.ok:
        return ToolResult.failure(
            f"memory write rejected ({result.reason}); currently {result.chars}/{result.limit} chars. "
            "Trim or merge older facts, or write a shorter note."
        )
    return ToolResult.success(f"remembered in {target} ({result.chars}/{result.limit} chars)")


def memory_read(args: dict, ctx: ToolContext) -> ToolResult:
    memory = _memory(ctx)
    target = str(args.get("target") or "both").lower()
    blocks: list[str] = []
    if target in {"both", "memory"}:
        blocks.append(f"## MEMORY.md\n{_sanitize(memory.raw('MEMORY')).strip() or '(empty)'}")
    if target in {"both", "user"}:
        blocks.append(f"## USER.md\n{_sanitize(memory.raw('USER')).strip() or '(empty)'}")
    return ToolResult.success("\n\n".join(blocks))


def memory_search(args: dict, ctx: ToolContext) -> ToolResult:
    if ctx.episodic is None:
        raise ToolError("episodic store is not available")
    query = str(args.get("query") or "").strip()
    if not query:
        return ToolResult.failure("query must not be empty")
    limit = max(1, min(20, int(args.get("limit") or 5)))
    session_id = args.get("session_id") or None
    hits = ctx.episodic.search(query, session_id=session_id, limit=limit)
    if not hits:
        return ToolResult.success(f"no episodic matches for {query!r}")
    blocks: list[str] = [f"# {len(hits)} match(es) for {query!r}"]
    for i, hit in enumerate(hits, 1):
        blocks.append(f"\n## {i}. [{hit.ts}] {hit.role} · session {hit.session_id[:8]} · score {hit.score:.2f}")
        for segment in hit.segments:
            blocks.append(_sanitize(segment))
    return ToolResult.success("\n".join(blocks))


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="remember",
            description=(
                "Persist a durable fact about the user or the project. Append by default. "
                "Use for stable preferences/conventions, not for task scratch notes. "
                "Writes are budgeted and scanned; when rejected, merge instead of retrying verbatim."
            ),
            parameters=object_schema(
                {
                    "text": {"type": "string", "description": "One compact fact, e.g. 'User prefers Chinese replies'"},
                    "target": {"type": "string", "enum": ["memory", "user"], "description": "memory=agent notes, user=profile"},
                    "mode": {"type": "string", "enum": ["append", "replace"]},
                },
                ["text"],
            ),
            handler=remember,
            risk=Risk.LOW,
            toolset="memory",
        ),
        ToolSpec(
            name="memory_read",
            description="Read the current semantic memory files (MEMORY.md / USER.md). Not needed every turn; the snapshot is already in your system prompt.",
            parameters=object_schema(
                {"target": {"type": "string", "enum": ["both", "memory", "user"]}}
            ),
            handler=memory_read,
            risk=Risk.LOW,
            toolset="memory",
        ),
        ToolSpec(
            name="memory_search",
            description=(
                "Search past conversation by keyword (SQLite FTS5, returns verbatim excerpts, no model call). "
                "Use when the user refers to something discussed earlier."
            ),
            parameters=object_schema(
                {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                    "session_id": {"type": "string", "description": "Optional: restrict to one session"},
                },
                ["query"],
            ),
            handler=memory_search,
            risk=Risk.LOW,
            toolset="memory",
        ),
    ]
