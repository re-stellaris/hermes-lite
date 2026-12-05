"""Provider layer: OpenAI-compatible parsing/streaming/retry + mock/offline brains."""

from __future__ import annotations

import json
import threading
import unittest

from hermes_lite.config import ProviderConfig
from hermes_lite.errors import Cancelled, ProviderError
from hermes_lite.llm.mock import MockProvider, OfflineProvider
from hermes_lite.llm.openai_compat import OpenAICompatProvider
from hermes_lite.llm.types import LLMResponse, Message, Usage


class FakeResponse:
    """Minimal stand-in for the object returned by urllib.urlopen."""

    def __init__(self, lines: list[bytes] | bytes, status: int = 200):
        self._lines = lines.splitlines(keepends=True) if isinstance(lines, bytes) else lines
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def __iter__(self):
        return iter(self._lines)

    def read(self) -> bytes:
        return b"".join(self._lines)


def provider(**overrides) -> OpenAICompatProvider:
    config = ProviderConfig(api_key="sk-test", base_url="https://example.test/v1", model="test-model", **overrides)
    return OpenAICompatProvider(config)


class ParseTests(unittest.TestCase):
    def test_endpoint_building(self) -> None:
        self.assertEqual(provider()._endpoint, "https://example.test/v1/chat/completions")
        config = ProviderConfig(api_key="x", base_url="https://example.test/v1/chat/completions", model="m")
        self.assertEqual(OpenAICompatProvider(config)._endpoint, "https://example.test/v1/chat/completions")

    def test_parse_non_stream_response(self) -> None:
        data = {
            "model": "test-model",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "let me look",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }
        response = provider()._parse_response(data)
        self.assertEqual(response.content, "let me look")
        self.assertEqual(response.tool_calls[0].name, "read_file")
        self.assertEqual(response.tool_calls[0].arguments, {"path": "a.py"})
        self.assertEqual(response.usage.total_tokens, 18)

    def test_provider_error_payload(self) -> None:
        with self.assertRaises(ProviderError):
            provider()._parse_response({"error": {"message": "bad request"}})


class StreamingTests(unittest.TestCase):
    def _sse(self, *objects: dict) -> list[bytes]:
        return [b"data: " + json.dumps(obj).encode("utf-8") + b"\n" for obj in objects] + [b"data: [DONE]\n"]

    def test_stream_accumulates_text_and_tool_calls(self) -> None:
        lines = self._sse(
            {"model": "test-model", "choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}}]},
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "function": {"name": "read_file", "arguments": '{"path": '},
                                }
                            ]
                        }
                    }
                ]
            },
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"a.py"}'}}]}, "finish_reason": "tool_calls"}]},
            {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
        )
        instance = provider()
        instance._open = lambda payload: FakeResponse(lines)  # type: ignore[method-assign]
        deltas: list[str] = []
        response = instance.complete([Message(role="user", content="hi")], stream=True, on_delta=deltas.append)
        self.assertEqual(response.content, "Hello")
        self.assertEqual(deltas, ["Hel", "lo"])
        self.assertEqual(response.tool_calls[0].name, "read_file")
        self.assertEqual(response.tool_calls[0].arguments, {"path": "a.py"})
        self.assertEqual(response.usage.total_tokens, 15)
        self.assertFalse(response.usage.estimated)
        self.assertEqual(response.finish_reason, "tool_calls")

    def test_stream_cancel(self) -> None:
        cancel = threading.Event()
        lines = self._sse({"choices": [{"delta": {"content": "a"}}]}, {"choices": [{"delta": {"content": "b"}}]})
        instance = provider()
        instance._open = lambda payload: FakeResponse(lines)  # type: ignore[method-assign]
        cancel.set()
        with self.assertRaises(Cancelled):
            instance.complete([Message(role="user", content="hi")], stream=True, cancel=cancel)

    def test_non_stream_usage_estimated_when_missing(self) -> None:
        instance = provider()
        instance._open = lambda payload: FakeResponse(  # type: ignore[method-assign]
            b'{"choices":[{"message":{"content":"ok"}}]}'
        )
        response = instance.complete([Message(role="user", content="hi")])
        self.assertTrue(response.usage.estimated)
        self.assertGreater(response.usage.prompt_tokens, 0)


class RetryTests(unittest.TestCase):
    def test_retryable_error_is_retried(self) -> None:
        instance = provider(max_retries=2)
        calls = {"n": 0}

        def fake_open(payload):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ProviderError("rate limited", retryable=True, status=429)
            return FakeResponse(b'{"choices":[{"message":{"content":"recovered"}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}')

        instance._open = fake_open  # type: ignore[method-assign]
        instance._sleep = lambda seconds, cancel: None  # type: ignore[method-assign]
        response = instance.complete([Message(role="user", content="hi")])
        self.assertEqual(response.content, "recovered")
        self.assertEqual(calls["n"], 2)

    def test_non_retryable_error_is_raised_once(self) -> None:
        instance = provider(max_retries=3)
        calls = {"n": 0}

        def fake_open(payload):
            calls["n"] += 1
            raise ProviderError("unauthorized", retryable=False, status=401)

        instance._open = fake_open  # type: ignore[method-assign]
        with self.assertRaises(ProviderError):
            instance.complete([Message(role="user", content="hi")])
        self.assertEqual(calls["n"], 1)


class MockBrainTests(unittest.TestCase):
    def test_script_replay_and_estimation(self) -> None:
        instance = MockProvider([{"content": "one"}, {"tool_calls": [{"name": "list_dir", "arguments": {"path": "."}}]}])
        first = instance.complete([Message(role="user", content="hi")])
        second = instance.complete([Message(role="user", content="hi")])
        self.assertEqual(first.content, "one")
        self.assertEqual(second.tool_calls[0].name, "list_dir")
        self.assertTrue(first.usage.estimated)
        self.assertEqual(len(instance.calls), 2)

    def test_offline_demo_calls_a_real_tool_then_answers(self) -> None:
        offline = OfflineProvider()
        first = offline.complete([Message(role="user", content="demo please")])
        self.assertEqual(first.tool_calls[0].name, "read_file")
        second = offline.complete(
            [
                Message(role="user", content="demo please"),
                Message(role="assistant", content="", tool_calls=first.tool_calls),
                Message(role="tool", content="file body", tool_call_id=first.tool_calls[0].id),
            ]
        )
        self.assertIn("离线 mock", second.content)
        self.assertIn("file body", second.content)


class UsageTests(unittest.TestCase):
    def test_cost(self) -> None:
        usage = Usage(prompt_tokens=1_000_000, completion_tokens=1_000_000)
        self.assertAlmostEqual(usage.cost_usd(0.27, 1.10), 1.37)
        self.assertEqual(usage.add(Usage(prompt_tokens=1)).prompt_tokens, 1_000_001)


if __name__ == "__main__":
    unittest.main()
