"""Provider interface.

Providers are stateless with respect to conversation state: the loop owns
messages. ``complete`` must be cancellable via ``cancel`` and must raise
``Cancelled`` promptly when it is set.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import Any, Callable

from ..llm.types import LLMResponse, Message

DeltaHandler = Callable[[str], None]


class Provider(ABC):
    name: str = "base"
    model: str = ""

    @abstractmethod
    def complete(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stream: bool = False,
        on_delta: DeltaHandler | None = None,
        cancel: threading.Event | None = None,
    ) -> LLMResponse:
        """Run one model call and return the assistant response."""

    def complete_text(self, messages: list[Message], *, system: str | None = None, **kwargs: Any) -> str:
        return self.complete(messages, system=system, **kwargs).content

    @property
    def rates(self) -> tuple[float, float]:
        return (0.0, 0.0)


def assemble_messages(system: str | None, messages: list[Message]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    if system:
        payload.append({"role": "system", "content": system})
    payload.extend(m.to_openai() for m in messages)
    return payload
