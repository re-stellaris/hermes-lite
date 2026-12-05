"""Tool registry: the only place that knows every tool.

Design rules from SKILL.md Step 2:
  * a new tool = one file + one ``register`` call; no core edits
  * tools whose ``check_fn`` fails never reach the model's schema
  * the catalog is rebuilt every turn (no session-level cache, so drift can't
    make tools silently disappear)
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any

from ..errors import ToolError
from ..governance.redact import redact_text
from .spec import ToolContext, ToolResult, ToolSpec, normalize_result, truncate_middle, validate_arguments


class ToolRegistry:
    def __init__(self, *, max_result_chars: int = 12000):
        self._tools: dict[str, ToolSpec] = {}
        self.max_result_chars = max_result_chars

    # -- registration ----------------------------------------------------
    def register(self, spec: ToolSpec) -> None:
        if not spec.name:
            raise ToolError("tool name must not be empty")
        self._tools[spec.name] = spec

    def register_many(self, specs: list[ToolSpec]) -> None:
        for spec in specs:
            self.register(spec)

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def all(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def names(self) -> list[str]:
        return sorted(self._tools)

    # -- exposure --------------------------------------------------------
    def visible(self, *, include_deferred: bool = False) -> list[ToolSpec]:
        out = []
        for spec in self._tools.values():
            if spec.deferred and not include_deferred:
                continue
            if not spec.available():
                continue
            out.append(spec)
        return sorted(out, key=lambda s: (s.toolset, s.name))

    def openai_tools(self, *, include_deferred: bool = False) -> list[dict[str, Any]]:
        return [spec.to_openai() for spec in self.visible(include_deferred=include_deferred)]

    def deferred(self) -> list[ToolSpec]:
        return [s for s in self._tools.values() if s.deferred and s.available()]

    def search(self, query: str, *, limit: int = 8) -> list[ToolSpec]:
        """Rank deferred tools by name/description hit; empty query lists all."""
        terms = [t for t in (query or "").lower().split() if t]
        scored: list[tuple[int, ToolSpec]] = []
        for spec in self.deferred():
            haystack = f"{spec.name} {spec.toolset} {spec.description}".lower()
            if not terms:
                scored.append((0, spec))
                continue
            score = 0
            for term in terms:
                if term in spec.name.lower():
                    score += 5
                if term in spec.description.lower():
                    score += 2
                if term in spec.toolset.lower():
                    score += 1
            if score:
                scored.append((score, spec))
        scored.sort(key=lambda pair: (-pair[0], pair[1].name))
        return [spec for _, spec in scored[: max(1, limit)]]

    def definition_tokens(self, *, include_deferred: bool = False) -> int:
        payload = json.dumps(self.openai_tools(include_deferred=include_deferred), ensure_ascii=False)
        return len(payload) // 4

    # -- execution -------------------------------------------------------
    def execute(self, name: str, args: dict[str, Any], ctx: ToolContext, *, timeout_s: float | None = None) -> ToolResult:
        spec = self.get(name)
        if spec is None:
            return ToolResult.failure(f"unknown tool {name!r}; use tool_search to discover tools")
        errors = validate_arguments(spec.parameters, args)
        if errors:
            return ToolResult.failure("invalid arguments: " + "; ".join(errors))

        started = time.monotonic()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"tool-{name}")
        future = executor.submit(spec.handler, args, ctx)
        try:
            result = normalize_result(future.result(timeout=timeout_s or spec.timeout_s))
        except FutureTimeout:
            result = ToolResult.failure(f"tool {name!r} timed out after {timeout_s or spec.timeout_s:.0f}s")
        except Exception as exc:  # noqa: BLE001 - tool bugs become tool errors
            result = ToolResult.failure(f"{type(exc).__name__}: {exc}")
        finally:
            executor.shutdown(wait=False)
        result.duration_ms = (time.monotonic() - started) * 1000

        limit = spec.max_result_chars or self.max_result_chars
        if result.ok:
            text, truncated = truncate_middle(result.content, limit)
            result.content = redact_text(text)
            result.truncated = result.truncated or truncated
        else:
            result.error = redact_text(result.error)
        return result
