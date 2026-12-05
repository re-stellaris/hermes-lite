"""Offline providers: scripted (tests) and rule-based (demo without an API key).

The mock provider is a first-class citizen: it lets the whole loop, approval
gate, memory, and skill machinery run in CI with zero network and zero keys.
"""

from __future__ import annotations

import threading
from typing import Any, Callable

from ..errors import Cancelled
from ..llm.base import Provider
from ..llm.types import LLMResponse, Message, ToolCall, Usage

Handler = Callable[[list[Message], list[dict[str, Any]] | None], LLMResponse | dict[str, Any]]


def _estimate(messages: list[Message], response: LLMResponse) -> Usage:
    prompt = sum(len(str(m.content or "")) for m in messages) // 4
    completion = max(1, len(response.content or "") // 4 + 20 * len(response.tool_calls))
    return Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion, estimated=True)


def normalize(response: LLMResponse | dict[str, Any]) -> LLMResponse:
    if isinstance(response, LLMResponse):
        return response
    calls: list[ToolCall] = []
    for i, raw in enumerate(response.get("tool_calls") or []):
        if isinstance(raw, ToolCall):
            calls.append(raw)
            continue
        fn = raw.get("function", raw)
        calls.append(
            ToolCall(
                id=str(raw.get("id") or f"call_{i + 1}"),
                name=str(fn.get("name") or ""),
                arguments=dict(fn.get("arguments") or {}),
            )
        )
    return LLMResponse(
        content=str(response.get("content") or ""),
        tool_calls=calls,
        finish_reason=str(response.get("finish_reason") or ("tool_calls" if calls else "stop")),
        model=str(response.get("model") or "mock"),
    )


class MockProvider(Provider):
    """Replays a script, or delegates to a handler. Records every call."""

    def __init__(
        self,
        script: list[LLMResponse | dict[str, Any]] | None = None,
        handler: Handler | None = None,
        *,
        model: str = "mock",
        name: str = "mock",
    ):
        self.script = list(script or [])
        self.handler = handler
        self.model = model
        self.name = name
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stream: bool = False,
        on_delta: Callable[[str], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> LLMResponse:
        if cancel is not None and cancel.is_set():
            raise Cancelled("mock cancelled")
        self.calls.append({"messages": list(messages), "tools": tools, "system": system, "stream": stream})
        if self.handler is not None:
            response = normalize(self.handler(messages, tools))
        elif self.script:
            response = normalize(self.script.pop(0))
        else:
            response = LLMResponse(content="(mock provider: script exhausted)", model=self.model)
        if response.usage.total_tokens == 0:
            response.usage = _estimate(messages, response)
        response.model = response.model or self.model
        if stream and on_delta is not None:
            for chunk in _chunks(response.content or "", 40):
                on_delta(chunk)
        return response

    def queue(self, *responses: LLMResponse | dict[str, Any]) -> "MockProvider":
        self.script.extend(responses)
        return self


def _chunks(text: str, size: int):
    for i in range(0, len(text), size):
        yield text[i : i + size]


class OfflineProvider(MockProvider):
    """Rule-based demo brain used when no API key is configured.

    It exercises the real loop: one tool call when asked for a demo, then a
    final answer built from the actual tool result. Everything else gets an
    honest explanation of offline mode.
    """

    def __init__(self, model: str = "offline") -> None:
        super().__init__(handler=self._respond, model=model, name="offline")

    def _respond(self, messages: list[Message], tools: list[dict[str, Any]] | None) -> LLMResponse:
        last_tool = next((m for m in reversed(messages) if m.role == "tool"), None)
        last_user = next((m for m in reversed(messages) if m.role == "user"), None)
        if last_tool is not None and (last_user is None or messages.index(last_tool) > messages.index(last_user)):
            body = (last_tool.content or "").strip()
            snippet = body[:1200] + ("\n…(truncated)" if len(body) > 1200 else "")
            return LLMResponse(
                content=(
                    "离线 mock 模式：我已按你的请求调用工具并拿到真实结果。\n\n"
                    f"```\n{snippet}\n```\n\n"
                    "这不是模型推理，只是规则回放。配置 DEEPSEEK_API_KEY 后即可与真实模型对话。"
                )
            )
        text = (last_user.content if last_user else "") or ""
        lowered = text.lower()
        if any(k in lowered for k in ("demo", "演示", "跑一下", "test the loop")):
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="call_offline_1",
                        name="read_file",
                        arguments={"path": "AGENT_BRIEF.md", "offset": 1, "limit": 25},
                    )
                ]
            )
        return LLMResponse(
            content=(
                "当前是**离线 mock 模式**（未检测到 API key），不能做真实推理。\n\n"
                "想验证完整循环，输入 `demo`：我会真实调用 `read_file` 并把结果回灌。\n"
                "要接真实模型：复制 `.env.example` 为 `.env`，填入 `DEEPSEEK_API_KEY` 后重启。\n"
                f"（本轮可见工具：{', '.join(t['function']['name'] for t in (tools or [])[:8]) or '无'}）"
            )
        )
