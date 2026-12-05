"""Tool layer: registry, schema validation, atomic fs writes, shell scrubbing."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from hermes_lite.config import load_config
from hermes_lite.risk import Risk
from hermes_lite.tools import build_registry
from hermes_lite.tools.spec import ToolContext, ToolResult, ToolSpec, object_schema, validate_arguments


class ToolTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.workspace = self.root / "ws"
        self.home = self.root / "home"
        self.workspace.mkdir()
        self.config = load_config(workspace=self.workspace, home=self.home, env={})
        self.config.ensure_dirs()
        self.registry = build_registry(self.config)
        self.ctx = ToolContext(
            config=self.config,
            workspace=self.workspace,
            home=self.home,
            session_id="test-session",
            registry=self.registry,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_tool(self, name: str, **args):
        return self.registry.execute(name, args, self.ctx)


class FsToolTests(ToolTestBase):
    def test_write_read_edit_roundtrip(self) -> None:
        result = self.run_tool("write_file", path="pkg/calc.py", content="def add(a, b):\n    return a - b\n")
        self.assertTrue(result.ok, result.error)
        self.assertTrue((self.workspace / "pkg" / "calc.py").is_file())

        read = self.run_tool("read_file", path="pkg/calc.py")
        self.assertTrue(read.ok)
        self.assertIn("return a - b", read.content)
        self.assertIn("1\t", read.content.splitlines()[1] + "\t")

        edit = self.run_tool("edit_file", path="pkg/calc.py", old_string="return a - b", new_string="return a + b")
        self.assertTrue(edit.ok, edit.error)
        self.assertIn("return a + b", (self.workspace / "pkg" / "calc.py").read_text(encoding="utf-8"))

    def test_edit_requires_unique_match(self) -> None:
        self.run_tool("write_file", path="dupes.txt", content="a\na\n")
        result = self.run_tool("edit_file", path="dupes.txt", old_string="a", new_string="b")
        self.assertFalse(result.ok)
        self.assertIn("2 times", result.error)
        self.assertEqual((self.workspace / "dupes.txt").read_text(encoding="utf-8"), "a\na\n")

        all_result = self.run_tool("edit_file", path="dupes.txt", old_string="a", new_string="b", replace_all=True)
        self.assertTrue(all_result.ok)
        self.assertEqual((self.workspace / "dupes.txt").read_text(encoding="utf-8"), "b\nb\n")

    def test_no_temp_files_left_behind(self) -> None:
        self.run_tool("write_file", path="atomic.txt", content="hello")
        leftovers = list(self.workspace.glob(".*.tmp-*"))
        self.assertEqual(leftovers, [])

    def test_path_escape_rejected(self) -> None:
        result = self.run_tool("write_file", path="../outside.txt", content="nope")
        self.assertFalse(result.ok)
        self.assertIn("escapes workspace", result.error)
        self.assertFalse((self.root / "outside.txt").exists())

        read = self.run_tool("read_file", path="../../etc/passwd")
        self.assertFalse(read.ok)

    def test_binary_file_refused(self) -> None:
        (self.workspace / "blob.bin").write_bytes(b"\x00\x01\x02")
        result = self.run_tool("read_file", path="blob.bin")
        self.assertFalse(result.ok)
        self.assertIn("binary", result.error)

    def test_list_dir_skips_hidden(self) -> None:
        (self.workspace / "visible.txt").write_text("x", encoding="utf-8")
        (self.workspace / ".hidden").write_text("x", encoding="utf-8")
        result = self.run_tool("list_dir", path=".")
        self.assertTrue(result.ok)
        self.assertIn("visible.txt", result.content)
        self.assertNotIn(".hidden", result.content)

    def test_schema_validation(self) -> None:
        bad_type = self.run_tool("read_file", path="x.txt", offset="not-an-int")
        self.assertFalse(bad_type.ok)
        self.assertIn("must be integer", bad_type.error)

        extra = self.run_tool("read_file", path="x.txt", bogus=True)
        self.assertFalse(extra.ok)
        self.assertIn("unexpected argument", extra.error)

        self.assertEqual(validate_arguments(object_schema({"a": {"type": "integer", "minimum": 3}}, ["a"]), {"a": 1}), ["argument 'a' must be >= 3"])
        self.assertEqual(validate_arguments(object_schema({"m": {"type": "string", "enum": ["x"]}}, ["m"]), {"m": "y"}), ["argument 'm' must be one of ['x']"])


class RegistryTests(ToolTestBase):
    def test_core_tools_visible_and_deferred_hidden(self) -> None:
        visible = {spec.name for spec in self.registry.visible()}
        self.assertIn("read_file", visible)
        self.assertIn("run_command", visible)
        self.assertNotIn("http_get", visible)
        self.assertIn("http_get", {spec.name for spec in self.registry.deferred()})
        self.assertLess(self.registry.definition_tokens(), 2500)

    def test_check_fn_hides_tool(self) -> None:
        self.registry.register(
            ToolSpec(
                name="broken",
                description="hidden",
                parameters=object_schema({}),
                handler=lambda a, c: "never",
                check_fn=lambda: False,
            )
        )
        self.assertNotIn("broken", {spec.name for spec in self.registry.visible()})

    def test_tool_timeout(self) -> None:
        self.registry.register(
            ToolSpec(
                name="slow",
                description="slow",
                parameters=object_schema({}),
                handler=lambda a, c: time.sleep(1),
                timeout_s=0.2,
            )
        )
        result = self.run_tool("slow")
        self.assertFalse(result.ok)
        self.assertIn("timed out", result.error)

    def test_unknown_tool(self) -> None:
        result = self.run_tool("nope")
        self.assertFalse(result.ok)
        self.assertIn("unknown tool", result.error)

    def test_tool_search_and_describe(self) -> None:
        search = self.run_tool("tool_search", query="http")
        self.assertTrue(search.ok)
        self.assertIn("http_get", search.content)

        describe = self.run_tool("tool_describe", names=["http_get"])
        self.assertTrue(describe.ok)
        self.assertIn('"url"', describe.content)

    def test_tool_call_routes_through_guarded_executor(self) -> None:
        calls: list[tuple[str, dict]] = []

        def fake_execute(name: str, args: dict) -> ToolResult:
            calls.append((name, args))
            return ToolResult.success("executed")

        self.ctx.execute_tool = fake_execute
        result = self.run_tool(
            "tool_call",
            calls=[{"name": "http_get", "arguments": {"url": "https://example.com"}}],
        )
        self.assertTrue(result.ok, result.error)
        self.assertIn("executed", result.content)
        self.assertEqual(calls[0][0], "http_get")

    def test_tool_call_blocks_nested_meta(self) -> None:
        self.ctx.execute_tool = lambda name, args: ToolResult.success("should not run")
        result = self.run_tool("tool_call", calls=[{"name": "tool_call", "arguments": {}}])
        self.assertIn("not allowed", result.content)

    def test_tool_call_batch_limit(self) -> None:
        self.ctx.execute_tool = lambda name, args: ToolResult.success("ok")
        result = self.run_tool("tool_call", calls=[{"name": "http_get", "arguments": {}}] * 11)
        self.assertFalse(result.ok)
        self.assertIn("at most 10", result.error)


class ShellToolTests(ToolTestBase):
    def test_run_command_basic(self) -> None:
        result = self.run_tool("run_command", command="echo hermes-lite")
        self.assertTrue(result.ok, result.error)
        self.assertIn("hermes-lite", result.content)
        self.assertIn("exit=0", result.content)

    def test_env_is_scrubbed_for_child(self) -> None:
        command = f'"{sys.executable}" -c "import os; print(os.environ.get(\'DEEPSEEK_API_KEY\', \'missing\'))"'
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "sk-super-secret"}):
            result = self.run_tool("run_command", command=command)
        self.assertTrue(result.ok, result.error)
        self.assertIn("missing", result.content)
        self.assertNotIn("sk-super-secret", result.content)

    def test_run_command_timeout_kills_tree(self) -> None:
        command = f'"{sys.executable}" -c "import time; time.sleep(10)"'
        result = self.run_tool("run_command", command=command, timeout_s=1)
        self.assertFalse(result.ok)
        self.assertIn("timed out", result.error)

    def test_run_command_cwd_confined(self) -> None:
        sub = self.workspace / "sub"
        sub.mkdir()
        result = self.run_tool("run_command", command="echo ok", cwd="sub")
        self.assertTrue(result.ok)
        self.assertIn("cwd=sub", result.content)

        bad = self.run_tool("run_command", command="echo ok", cwd="..")
        self.assertFalse(bad.ok)
        self.assertIn("escapes workspace", bad.error)


if __name__ == "__main__":
    unittest.main()
