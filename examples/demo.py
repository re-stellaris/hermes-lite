"""Offline demo of the real loop — no API key required.

    python examples/demo.py            # read → edit → run unittest → report
    python examples/demo.py --goal     # goal loop: judge says "continue", then "done"

It uses the real tools, real approval gate, real audit log, and a scripted
provider, so it proves the machinery rather than a canned transcript.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hermes_lite.agent import Agent  # noqa: E402
from hermes_lite.config import load_config  # noqa: E402
from hermes_lite.llm.mock import MockProvider  # noqa: E402

CALC = "def add(a, b):\n    return a - b\n"
TEST = (
    "import unittest\nfrom calc import add\n\n"
    "class CalcTest(unittest.TestCase):\n"
    "    def test_add(self):\n"
    "        self.assertEqual(add(2, 3), 5)\n"
)


def run_loop_demo() -> int:
    with tempfile.TemporaryDirectory(prefix="hermes-demo-") as tmp:
        root = Path(tmp)
        ws = root / "workspace"
        ws.mkdir()
        (ws / "calc.py").write_text(CALC, encoding="utf-8")
        (ws / "test_calc.py").write_text(TEST, encoding="utf-8")
        config = load_config(workspace=ws, home=root / "home", env={"HERMES_LITE_API_KEY": "", "OPENAI_API_KEY": ""})
        command = f'"{sys.executable}" -m unittest test_calc.py -q'
        provider = MockProvider(
            [
                {"content": "先读一下实现。", "tool_calls": [{"name": "read_file", "arguments": {"path": "calc.py"}}]},
                {"tool_calls": [{"name": "edit_file", "arguments": {"path": "calc.py", "old_string": "return a - b", "new_string": "return a + b"}}]},
                {"content": "改完跑测试。", "tool_calls": [{"name": "run_command", "arguments": {"command": command}}]},
                {"content": "修好了：`add` 把减号写成了加号；已改为加法，`unittest` 回归通过。"},
            ]
        )
        agent = Agent(config, provider=provider, stream=False, on_event=_print_event)
        try:
            print("=" * 70)
            print("Turn: 修一下 calc.py 的 bug 并跑测试")
            print("=" * 70)
            result = agent.run("修一下 calc.py 的 bug 并跑测试")
        finally:
            agent.close()
        print(f"\nFINAL: {result.content}")
        print(f"iterations={result.iterations} tokens={result.usage.total_tokens} cost=${result.cost_usd:.4f}")
        audit = [e for e in agent.audit.read_session(agent.session_id) if e.get("event") == "tool_call"]
        print("\nAUDIT (every call traceable):")
        for entry in audit:
            print(f"- {entry['tool']:14s} risk={entry['risk']:6s} decision={entry['decision']:5s} ok={entry['ok']} {entry['duration_ms']}ms")
        return 0


def run_goal_demo() -> int:
    with tempfile.TemporaryDirectory(prefix="hermes-goal-") as tmp:
        root = Path(tmp)
        ws = root / "workspace"
        ws.mkdir()
        config = load_config(workspace=ws, home=root / "home", env={"HERMES_LITE_API_KEY": "", "OPENAI_API_KEY": ""})
        provider = MockProvider(
            [
                {"content": "第一步完成：草稿写好了。"},
                {"content": '{"satisfied": false, "reason": "还缺验证步骤"}'},
                {"content": "第二步完成：验证也做了，测试全绿。"},
                {"content": '{"satisfied": true, "reason": "草稿与验证都完成了"}'},
            ]
        )
        agent = Agent(config, provider=provider, stream=False, on_event=_print_event)
        try:
            agent.goal_store.set_goal("把功能做完并验证", "草稿完成且验证通过")
            result = agent.run("开始做")
        finally:
            agent.close()
        print(f"\nFINAL: {result.content}")
        return 0


def _print_event(event: dict) -> None:
    kind = event.get("type")
    if kind == "tool_call":
        print(f"  [{event['decision']:5s}] {event['name']} risk={event['risk']} args={event['arguments']}")
    elif kind == "tool_result":
        preview = (event.get("content") or event.get("error") or "").strip().replace("\n", " ")[:120]
        print(f"          ↳ {'ok' if event['ok'] else 'ERR'} {preview}")
    elif kind == "goal_verdict":
        verdict = "satisfied" if event["satisfied"] else "continue"
        print(f"  [goal round {event['round']}] {verdict} — {event['reason']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--goal", action="store_true", help="Run the goal-loop demo instead")
    args = parser.parse_args()
    raise SystemExit(run_goal_demo() if args.goal else run_loop_demo())
