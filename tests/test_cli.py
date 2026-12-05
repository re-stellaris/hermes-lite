"""CLI smoke tests: offline one-shot, doctor, skills/curator/memory subcommands."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from hermes_lite.cli import main


class CliTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name) / "home"
        self.workspace = Path(self._tmp.name) / "ws"
        self.workspace.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()


class CliTests(CliTestBase):
    def test_doctor_offline_is_ok(self) -> None:
        code, out, _ = self.run_cli(["--home", str(self.home), "--workspace", str(self.workspace), "doctor"])
        self.assertEqual(code, 0)
        self.assertIn("fts5", out)
        self.assertIn("warn provider key", out)

    def test_offline_oneshot_demo_calls_a_real_tool(self) -> None:
        code, out, _ = self.run_cli(
            [
                "--home",
                str(self.home),
                "--workspace",
                str(Path(__file__).resolve().parent.parent),
                "--offline",
                "--no-stream",
                "-p",
                "demo",
            ]
        )
        self.assertEqual(code, 0, out)
        self.assertIn("离线 mock", out)
        self.assertIn("read_file", out)
        self.assertIn("AGENT_BRIEF.md", out)

    def test_skills_list_shows_builtins(self) -> None:
        code, out, _ = self.run_cli(["--home", str(self.home), "--workspace", str(self.workspace), "skills", "list"])
        self.assertEqual(code, 0)
        self.assertIn("code-review", out)
        self.assertIn("windows-python-setup", out)

    def test_memory_show(self) -> None:
        self.home.mkdir(parents=True)
        (self.home / "MEMORY.md").write_text("- 项目约定：测试用 unittest\n", encoding="utf-8")
        code, out, _ = self.run_cli(["--home", str(self.home), "--workspace", str(self.workspace), "memory", "show"])
        self.assertEqual(code, 0)
        self.assertIn("测试用 unittest", out)

    def test_curator_dry_run_touches_nothing(self) -> None:
        code, out, _ = self.run_cli(
            ["--home", str(self.home), "--workspace", str(self.workspace), "curator", "tick", "--force"]
        )
        self.assertEqual(code, 0)
        self.assertIn("dry-run", out)
        self.assertFalse((self.home / "skills" / ".archive").exists())

    def test_json_event_stream(self) -> None:
        code, out, _ = self.run_cli(
            [
                "--home",
                str(self.home),
                "--workspace",
                str(Path(__file__).resolve().parent.parent),
                "--offline",
                "--no-stream",
                "--json",
                "-p",
                "demo",
            ]
        )
        self.assertEqual(code, 0, out)
        self.assertIn('"type": "final"', out)
        self.assertIn('"type": "tool_call"', out)

    def test_continue_resumes_latest_session(self) -> None:
        workspace = str(Path(__file__).resolve().parent.parent)
        code, first_out, _ = self.run_cli(
            ["--home", str(self.home), "--workspace", workspace, "--offline", "--no-stream", "-p", "hello"]
        )
        self.assertEqual(code, 0, first_out)
        code, out, _ = self.run_cli(
            ["--home", str(self.home), "--workspace", workspace, "--offline", "--no-stream", "--continue", "-p", "again"]
        )
        self.assertEqual(code, 0, out)
        self.assertIn("resumed session", out)


if __name__ == "__main__":
    unittest.main()
