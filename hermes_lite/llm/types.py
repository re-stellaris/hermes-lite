"""Provider-agnostic message/usage types."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""

    def to_openai(self) -> dict[str, Any]:
        args = self.raw_arguments or json.dumps(self.arguments, ensure_ascii=False)
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": args},
        }

    @classmethod
    def from_openai(cls, obj: dict[str, Any]) -> "ToolCall":
        fn = obj.get("function") or {}
        raw = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except json.JSONDecodeError:
            args = {}
        if not isinstance(args, dict):
            args = {}
        return cls(id=str(obj.get("id") or ""), name=str(fn.get("name") or ""), arguments=args, raw_arguments=raw if isinstance(raw, str) else "")


@dataclass
class Message:
    role: str
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def to_openai(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role}
        if self.role == "tool":
            out["content"] = self.content or ""
            out["tool_call_id"] = self.tool_call_id or ""
            return out
        if self.tool_calls:
            out["content"] = self.content or ""
            out["tool_calls"] = [tc.to_openai() for tc in self.tool_calls]
        else:
            out["content"] = self.content or ""
        if self.name:
            out["name"] = self.name
        return out

    @classmethod
    def from_openai(cls, obj: dict[str, Any]) -> "Message":
        calls = [ToolCall.from_openai(tc) for tc in obj.get("tool_calls") or []]
        return cls(
            role=str(obj.get("role") or "assistant"),
            content=obj.get("content"),
            tool_calls=calls,
            tool_call_id=obj.get("tool_call_id"),
            name=obj.get("name"),
        )


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False

    def add(self, other: "Usage") -> "Usage":
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            estimated=self.estimated or other.estimated,
        )

    def cost_usd(self, input_per_mtok: float, output_per_mtok: float) -> float:
        return (
            self.prompt_tokens / 1_000_000 * input_per_mtok
            + self.completion_tokens / 1_000_000 * output_per_mtok
        )

    @classmethod
    def from_openai(cls, obj: dict[str, Any] | None) -> "Usage":
        if not obj:
            return Usage(estimated=True)
        prompt = int(obj.get("prompt_tokens") or 0)
        completion = int(obj.get("completion_tokens") or 0)
        total = int(obj.get("total_tokens") or (prompt + completion))
        cached = int(obj.get("prompt_tokens_details", {}).get("cached_tokens") or 0) if isinstance(obj.get("prompt_tokens_details"), dict) else 0
        return Usage(prompt_tokens=prompt, completion_tokens=completion, cached_tokens=cached, total_tokens=total)


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "stop"
    model: str = ""
    raw: dict[str, Any] | None = None

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)
