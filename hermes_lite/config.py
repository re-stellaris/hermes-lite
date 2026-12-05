"""Configuration.

Precedence: environment > .env > config.toml > defaults.

Security note: ``security_mode`` (approval policy) is frozen into an immutable
dataclass at process start. Nothing in the agent can flip YOLO on at runtime by
mutating an environment variable, because we never re-read it per turn.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .errors import ConfigError

DEFAULT_HOME_DIRNAME = ".hermes-lite"
VALID_SECURITY_MODES = ("in_loop", "on_loop", "yolo", "unattended")


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def parse_dotenv(path: Path) -> dict[str, str]:
    """Minimal .env parser: KEY=VALUE, # comments, optional quotes."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            out[key] = value
    return out


@dataclass(frozen=True)
class ProviderConfig:
    name: str = "deepseek"
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    fast_model: str = "deepseek-chat"
    api_key_env: str = "DEEPSEEK_API_KEY"
    api_key: str = ""
    timeout_s: float = 120.0
    max_retries: int = 2
    temperature: float = 0.2
    max_tokens: int = 4096
    stream: bool = True
    # Rough list prices, USD per million tokens. Edit to match your contract.
    input_price_per_mtok: float = 0.27
    output_price_per_mtok: float = 1.10

    @property
    def has_key(self) -> bool:
        return bool(self.api_key.strip())


@dataclass(frozen=True)
class Config:
    home: Path
    workspace: Path
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    max_turns: int = 50
    max_tool_iterations: int = 60
    memory_chars: int = 2200
    user_chars: int = 1375
    memory_nudge_every: int = 10
    skill_nudge_every: int = 10
    skill_catalog_chars: int = 6000
    security_mode: str = "on_loop"
    approval_timeout_s: float = 300.0
    reflect_enabled: bool = True
    reflect_memory_every: int = 10
    reflect_skill_every: int = 10
    goal_max_rounds: int = 20
    resume_messages: int = 20
    max_tool_result_chars: int = 12000
    max_context_chars: int = 400_000
    builtin_skills: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "skills")

    # --- paths -----------------------------------------------------------
    @property
    def memory_file(self) -> Path:
        return self.home / "MEMORY.md"

    @property
    def user_file(self) -> Path:
        return self.home / "USER.md"

    @property
    def db_path(self) -> Path:
        return self.home / "sessions.db"

    @property
    def skills_dir(self) -> Path:
        return self.home / "skills"

    @property
    def audit_dir(self) -> Path:
        return self.home / "audit"

    @property
    def state_dir(self) -> Path:
        return self.home / "state"

    def ensure_dirs(self) -> None:
        for path in (self.home, self.skills_dir, self.audit_dir, self.state_dir):
            path.mkdir(parents=True, exist_ok=True)
        if not self.memory_file.exists():
            self.memory_file.write_text("", encoding="utf-8")
        if not self.user_file.exists():
            self.user_file.write_text("", encoding="utf-8")

    def with_security_mode(self, mode: str) -> "Config":
        if mode not in VALID_SECURITY_MODES:
            raise ConfigError(f"unknown security mode {mode!r}; expected one of {VALID_SECURITY_MODES}")
        return replace(self, security_mode=mode)


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as fh:
            return tomllib.load(fh)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"cannot parse {path}: {exc}") from exc


def _pick(env: dict[str, str], key: str, default: Any) -> Any:
    return env.get(key, default)


def load_config(
    *,
    home: str | Path | None = None,
    workspace: str | Path | None = None,
    config_file: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> Config:
    workspace_path = Path(workspace or os.getcwd()).expanduser().resolve()
    dotenv: dict[str, str] = {}
    dotenv.update(parse_dotenv(workspace_path / ".env"))

    env_overlay: dict[str, str] = {}
    env_overlay.update(os.environ)
    if env:
        env_overlay.update(env)

    home_value = (
        home
        or env_overlay.get("HERMES_LITE_HOME")
        or dotenv.get("HERMES_LITE_HOME")
        or DEFAULT_HOME_DIRNAME
    )
    home_path = Path(home_value)
    if not home_path.is_absolute():
        home_path = (workspace_path / home_path).resolve()
    dotenv.update(parse_dotenv(home_path / ".env"))

    merged_env: dict[str, str] = {}
    merged_env.update(dotenv)
    merged_env.update(env_overlay)

    cfg_file = Path(config_file) if config_file else home_path / "config.toml"
    raw = _read_toml(cfg_file)
    provider_raw = raw.get("provider", {})
    agent_raw = raw.get("agent", {})
    mem_raw = raw.get("memory", {})
    skills_raw = raw.get("skills", {})
    sec_raw = raw.get("security", {})
    reflect_raw = raw.get("reflect", {})
    goal_raw = raw.get("goal", {})

    api_key_env = str(
        _pick(merged_env, "HERMES_LITE_API_KEY_ENV", provider_raw.get("api_key_env", "DEEPSEEK_API_KEY"))
    )
    api_key = str(
        merged_env.get("HERMES_LITE_API_KEY")
        or merged_env.get(api_key_env)
        or merged_env.get("OPENAI_API_KEY")
        or ""
    )
    base_url = str(
        merged_env.get("HERMES_LITE_BASE_URL")
        or provider_raw.get("base_url", "https://api.deepseek.com")
    ).rstrip("/")
    model = str(_pick(merged_env, "HERMES_LITE_MODEL", provider_raw.get("model", "deepseek-chat")))
    provider = ProviderConfig(
        name=str(provider_raw.get("name", "deepseek")),
        base_url=base_url,
        model=model,
        fast_model=str(provider_raw.get("fast_model", model)),
        api_key_env=api_key_env,
        api_key=api_key,
        timeout_s=_as_float(provider_raw.get("timeout_s"), 120.0),
        max_retries=_as_int(provider_raw.get("max_retries"), 2),
        temperature=_as_float(provider_raw.get("temperature"), 0.2),
        max_tokens=_as_int(provider_raw.get("max_tokens"), 4096),
        stream=_as_bool(provider_raw.get("stream"), True),
        input_price_per_mtok=_as_float(provider_raw.get("input_price_per_mtok"), 0.27),
        output_price_per_mtok=_as_float(provider_raw.get("output_price_per_mtok"), 1.10),
    )

    security_mode = str(
        merged_env.get("HERMES_LITE_SECURITY_MODE")
        or sec_raw.get("mode", "on_loop")
    ).strip().lower()
    if security_mode not in VALID_SECURITY_MODES:
        raise ConfigError(f"invalid security mode {security_mode!r}; expected one of {VALID_SECURITY_MODES}")

    home_resolved = home_path
    builtin = Path(str(raw.get("skills", {}).get("builtin_dir") or (Path(__file__).resolve().parent.parent / "skills")))
    cfg = Config(
        home=home_resolved,
        workspace=workspace_path,
        provider=provider,
        max_turns=_as_int(_pick(merged_env, "HERMES_LITE_MAX_TURNS", agent_raw.get("max_turns")), 50),
        max_tool_iterations=_as_int(agent_raw.get("max_tool_iterations"), 60),
        memory_chars=_as_int(mem_raw.get("memory_chars"), 2200),
        user_chars=_as_int(mem_raw.get("user_chars"), 1375),
        memory_nudge_every=_as_int(mem_raw.get("nudge_every"), 10),
        skill_nudge_every=_as_int(skills_raw.get("nudge_every"), 10),
        skill_catalog_chars=_as_int(skills_raw.get("catalog_chars"), 6000),
        security_mode=security_mode,
        approval_timeout_s=_as_float(sec_raw.get("approval_timeout_s"), 300.0),
        reflect_enabled=_as_bool(_pick(merged_env, "HERMES_LITE_REFLECT", reflect_raw.get("enabled")), True),
        reflect_memory_every=_as_int(reflect_raw.get("memory_every_turns"), 10),
        reflect_skill_every=_as_int(reflect_raw.get("skill_every_tool_calls"), 10),
        goal_max_rounds=_as_int(goal_raw.get("max_rounds"), 20),
        resume_messages=_as_int(agent_raw.get("resume_messages"), 20),
        max_tool_result_chars=_as_int(agent_raw.get("max_tool_result_chars"), 12000),
        max_context_chars=_as_int(agent_raw.get("max_context_chars"), 400_000),
        builtin_skills=builtin,
    )
    return cfg
