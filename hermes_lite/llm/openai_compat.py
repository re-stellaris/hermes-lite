"""OpenAI-compatible chat-completions provider.

Works with DeepSeek, OpenAI, and most local gateways (vLLM/Ollama's /v1).
Zero third-party dependencies: urllib + json only.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from ..config import ProviderConfig
from ..errors import Cancelled, ProviderError, ProviderTimeout
from ..llm.base import Provider, assemble_messages
from ..llm.types import LLMResponse, Message, ToolCall, Usage


class OpenAICompatProvider(Provider):
    def __init__(self, config: ProviderConfig, *, name: str | None = None, model: str | None = None):
        self.cfg = config
        self.name = name or config.name
        self.model = model or config.model

    @property
    def rates(self) -> tuple[float, float]:
        return (self.cfg.input_price_per_mtok, self.cfg.output_price_per_mtok)

    # -- public ----------------------------------------------------------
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
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": assemble_messages(system, messages),
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": self.cfg.max_tokens if max_tokens is None else max_tokens,
            "stream": bool(stream),
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if stream:
            payload["stream_options"] = {"include_usage": True}

        attempts = max(0, self.cfg.max_retries) + 1
        last: ProviderError | None = None
        for attempt in range(attempts):
            if cancel is not None and cancel.is_set():
                raise Cancelled("cancelled before request")
            try:
                if stream:
                    return self._stream(payload, on_delta=on_delta, cancel=cancel)
                return self._once(payload, cancel=cancel)
            except ProviderError as exc:
                last = exc
                if not exc.retryable or attempt >= attempts - 1:
                    raise
                self._sleep(2**attempt, cancel)
        raise last or ProviderError("provider failed")

    # -- internals -------------------------------------------------------
    @property
    def _endpoint(self) -> str:
        base = self.cfg.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    def _headers(self, stream: bool) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": "hermes-lite/0.1",
        }
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        return headers

    def _open(self, payload: dict[str, Any]) -> Any:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self._endpoint, data=data, headers=self._headers(payload["stream"]), method="POST")
        try:
            return urllib.request.urlopen(req, timeout=self.cfg.timeout_s)
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")[:2000]
            except OSError:
                pass
            retryable = exc.code in (408, 409, 425, 429) or exc.code >= 500
            if exc.code in (401, 403):
                raise ProviderError(
                    f"provider rejected credentials (HTTP {exc.code}). Check {self.cfg.api_key_env} / --offline.",
                    status=exc.code,
                ) from exc
            raise ProviderError(f"provider HTTP {exc.code}: {body or exc.reason}", retryable=retryable, status=exc.code) from exc
        except (socket.timeout, TimeoutError) as exc:
            raise ProviderTimeout(f"provider timed out after {self.cfg.timeout_s:.0f}s") from exc
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", exc)
            retryable = isinstance(reason, (socket.timeout, TimeoutError, ConnectionError, OSError))
            raise ProviderError(f"provider connection failed: {reason}", retryable=retryable) from exc

    def _once(self, payload: dict[str, Any], *, cancel: threading.Event | None) -> LLMResponse:
        with self._open(payload) as resp:
            raw = resp.read()
        if cancel is not None and cancel.is_set():
            raise Cancelled("cancelled")
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(f"provider returned non-JSON body: {raw[:200]!r}") from exc
        response = self._parse_response(data)
        if response.usage.total_tokens == 0:
            prompt = max(1, sum(len(str(m.get("content") or "")) for m in payload["messages"]) // 4)
            completion = max(1, len(response.content) // 4 + 20 * len(response.tool_calls))
            response.usage = Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion, estimated=True)
        return response

    def _parse_response(self, data: dict[str, Any]) -> LLMResponse:
        if "error" in data and isinstance(data["error"], dict):
            raise ProviderError(f"provider error: {data['error'].get('message', data['error'])}", retryable=False)
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("provider returned no choices")
        choice = choices[0]
        message = choice.get("message") or {}
        calls = [ToolCall.from_openai(tc) for tc in message.get("tool_calls") or []]
        return LLMResponse(
            content=message.get("content") or "",
            tool_calls=calls,
            usage=Usage.from_openai(data.get("usage")),
            finish_reason=str(choice.get("finish_reason") or "stop"),
            model=str(data.get("model") or self.model),
            raw=data,
        )

    def _stream(
        self,
        payload: dict[str, Any],
        *,
        on_delta: Callable[[str], None] | None,
        cancel: threading.Event | None,
    ) -> LLMResponse:
        content_parts: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        usage = Usage(estimated=True)
        finish = "stop"
        model = self.model

        with self._open(payload) as resp:
            for raw_line in resp:
                if cancel is not None and cancel.is_set():
                    raise Cancelled("cancelled during stream")
                line = raw_line.strip()
                if not line or not line.startswith(b"data:"):
                    continue
                chunk = line[len(b"data:") :].strip()
                if chunk == b"[DONE]":
                    break
                try:
                    obj = json.loads(chunk.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if obj.get("error"):
                    raise ProviderError(f"provider stream error: {obj['error']}", retryable=False)
                usage = Usage.from_openai(obj.get("usage")) if obj.get("usage") else usage
                model = str(obj.get("model") or model)
                for choice in obj.get("choices") or []:
                    if choice.get("finish_reason"):
                        finish = str(choice["finish_reason"])
                    delta = choice.get("delta") or {}
                    text = delta.get("content")
                    if text:
                        content_parts.append(text)
                        if on_delta is not None:
                            on_delta(text)
                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index") or 0)
                        slot = calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] = fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
                    if choice.get("message") and not delta:
                        # Some gateways ignore stream=True and send a full message.
                        msg = choice["message"]
                        if msg.get("content"):
                            content_parts.append(msg["content"])
                        for tc in msg.get("tool_calls") or []:
                            slot = calls.setdefault(int(tc.get("index") or 0), {"id": "", "name": "", "arguments": ""})
                            slot["id"] = tc.get("id", slot["id"])
                            fn = tc.get("function") or {}
                            slot["name"] = fn.get("name", slot["name"])
                            slot["arguments"] += fn.get("arguments") or ""

        tool_calls: list[ToolCall] = []
        for idx in sorted(calls):
            slot = calls[idx]
            if not slot["name"]:
                continue
            raw_args = slot["arguments"] or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}
            tool_calls.append(
                ToolCall(id=slot["id"] or f"call_{idx}", name=slot["name"], arguments=args if isinstance(args, dict) else {}, raw_arguments=raw_args)
            )
        content = "".join(content_parts)
        if usage.estimated:
            usage = Usage(
                prompt_tokens=max(1, sum(len(str(m.get("content") or "")) for m in payload["messages"]) // 4),
                completion_tokens=max(1, len(content) // 4),
                total_tokens=0,
                estimated=True,
            )
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=finish,
            model=model,
        )

    @staticmethod
    def _sleep(seconds: float, cancel: threading.Event | None) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if cancel is not None and cancel.is_set():
                raise Cancelled("cancelled during retry backoff")
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
