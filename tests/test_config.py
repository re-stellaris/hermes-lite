"""Config precedence, .env parsing, and the frozen security mode."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from hermes_lite.config import load_config, parse_dotenv
from hermes_lite.errors import ConfigError


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.workspace = self.root / "ws"
        self.home = self.root / "home"
        self.workspace.mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_dotenv_parsing(self) -> None:
        env_file = self.workspace / ".env"
        env_file.write_text(
            "# comment\nDEEPSEEK_API_KEY='sk-test'\nexport FOO=bar\nQUOTED=\"a b\"\n",
            encoding="utf-8",
        )
        parsed = parse_dotenv(env_file)
        self.assertEqual(parsed["DEEPSEEK_API_KEY"], "sk-test")
        self.assertEqual(parsed["FOO"], "bar")
        self.assertEqual(parsed["QUOTED"], "a b")

    def test_env_overrides_env_file(self) -> None:
        (self.workspace / ".env").write_text("HERMES_LITE_MODEL=from-dotenv\n", encoding="utf-8")
        config = load_config(workspace=self.workspace, home=self.home, env={"HERMES_LITE_MODEL": "from-env"})
        self.assertEqual(config.provider.model, "from-env")

    def test_toml_and_defaults(self) -> None:
        self.home.mkdir(parents=True)
        (self.home / "config.toml").write_text(
            '[provider]\nmodel = "toml-model"\nbase_url = "https://example.test/v1"\n'
            "[agent]\nmax_turns = 7\n"
            "[memory]\nmemory_chars = 500\n",
            encoding="utf-8",
        )
        config = load_config(workspace=self.workspace, home=self.home, env={"HERMES_LITE_API_KEY": "", "OPENAI_API_KEY": ""})
        self.assertEqual(config.provider.model, "toml-model")
        self.assertEqual(config.provider.base_url, "https://example.test/v1")
        self.assertEqual(config.max_turns, 7)
        self.assertEqual(config.memory_chars, 500)

    def test_security_mode_frozen_and_validated(self) -> None:
        config = load_config(workspace=self.workspace, home=self.home, env={"HERMES_LITE_SECURITY_MODE": "yolo"})
        self.assertEqual(config.security_mode, "yolo")
        with self.assertRaises(ConfigError):
            config.with_security_mode("attended")
        self.assertEqual(config.security_mode, "yolo")  # immutable

    def test_ensure_dirs_creates_memory_files(self) -> None:
        config = load_config(workspace=self.workspace, home=self.home, env={})
        config.ensure_dirs()
        self.assertTrue(config.memory_file.is_file())
        self.assertTrue(config.user_file.is_file())
        self.assertTrue(config.skills_dir.is_dir())
        self.assertTrue(config.audit_dir.is_dir())

    def test_home_defaults_under_workspace(self) -> None:
        config = load_config(workspace=self.workspace, home=None, env={"HERMES_LITE_HOME": ""})
        self.assertEqual(config.home, (self.workspace / ".hermes-lite").resolve())


if __name__ == "__main__":
    unittest.main()
