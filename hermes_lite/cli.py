"""Command line interface.

  hermes-lite                        interactive chat
  hermes-lite -p "..."               one-shot
  hermes-lite skills list            inspect the skill catalog
  hermes-lite curator tick --apply   maintenance pass
  hermes-lite memory show            semantic memory
  hermes-lite audit tail             recent tool calls
  hermes-lite goal show|clear        goal loop state
  hermes-lite doctor                 environment check
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .agent import Agent
from .config import Config, load_config
from .errors import AgentError, BudgetExceeded, ConfigError, ProviderError
from .governance.approvals import ApprovalRequest
from .governance.threats import ThreatScanner
from .llm import build_provider
from .memory.episodic import EpisodicStore
from .memory.semantic import SemanticMemory
from .reflect import GoalStore
from .skills.curator import Curator
from .skills.installer import SkillInstaller
from .skills.loader import SkillCatalog

BANNER = f"""Hermes Lite v{__version__} — 本地长期运行 agent（on the loop）
"""

HELP_TEXT = """命令：
  /help              显示帮助
  /memory            查看 MEMORY.md / USER.md
  /skills            列出已安装 skill
  /load <name>       加载一个 skill 全文
  /goal <目标>::<判据>  设置跨轮目标（也可 /goal 查看、/goal off 取消）
  /cost              本次会话 token / 成本 / 工具定义开销
  /audit [n]         最近 n 条工具审计
  /mode              当前审批模式
  /clear             清空当前上下文（保留记忆）
  /quit              退出（Ctrl-D 同）
其余输入按普通消息发送。Ctrl-C 可随时打断当前回答。"""


def _reconfigure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


class Printer:
    """Console event renderer. ``--json`` emits one JSON object per line."""

    def __init__(self, *, json_mode: bool = False, quiet: bool = False):
        self.json_mode = json_mode
        self.quiet = quiet
        self.streamed = False
        self.color = _colors()

    def _style(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def event(self, event: dict[str, Any]) -> None:
        if self.json_mode:
            print(json.dumps(event, ensure_ascii=False, default=str), flush=True)
            return
        if self.quiet:
            return
        kind = event.get("type")
        if kind == "turn_start":
            print(self._style("2", f"── turn {event.get('turn')} ──"))
        elif kind == "tool_call":
            self._newline()
            icon = {"allow": "✓", "ask": "?", "deny": "✗"}.get(str(event.get("decision")), "·")
            print(f"  {icon} {event.get('name')} (risk={event.get('risk')}, {event.get('decision')})")
            args = json.dumps(event.get("arguments") or {}, ensure_ascii=False, default=str)
            if args not in {"{}", "null"}:
                print("    " + args[:240])
        elif kind == "tool_result":
            status = "ok" if event.get("ok") else "error"
            preview = (event.get("content") or event.get("error") or "").strip().replace("\n", " ")
            print(f"    ↳ {status} {event.get('duration_ms')}ms · {preview[:200]}")
        elif kind == "assistant_tool_calls":
            self._newline()
        elif kind == "turn_end":
            tokens = event.get("tokens") or 0
            cost = event.get("cost_usd") or 0
            print(self._style("2", f"[{event.get('iterations')} calls · {tokens} tokens · ${cost:.4f}]"))
        elif kind == "budget_exceeded":
            self._newline()
            print(self._style("31", f"预算用尽：{event.get('error')}"))
        elif kind == "cancelled":
            self._newline()
            print("[已中断]")
        elif kind == "goal_verdict":
            verdict = "满足" if event.get("satisfied") else "继续"
            print(self._style("2", f"[goal 第 {event.get('round')} 轮：{verdict} — {event.get('reason')}]"))
        elif kind == "goal_cap":
            print(self._style("33", f"[goal 达到轮次上限 {event.get('rounds')}，停止续跑]"))
        elif kind == "context_trim":
            print(self._style("2", f"[上下文裁剪：移除 {event.get('dropped')} 条旧消息]"))

    def delta(self, text: str) -> None:
        if self.quiet:
            return
        if self.json_mode:
            print(json.dumps({"type": "assistant_delta", "text": text}, ensure_ascii=False), flush=True)
            return
        self.streamed = True
        sys.stdout.write(text)
        sys.stdout.flush()

    def final(self, content: str) -> None:
        if self.json_mode:
            print(json.dumps({"type": "final", "content": content}, ensure_ascii=False), flush=True)
            return
        if self.quiet:
            print(content)
            return
        if not self.streamed and content:
            print(content)
        elif content:
            print()
        self.streamed = False

    def _newline(self) -> None:
        if self.streamed:
            print()
            self.streamed = False


def _colors() -> bool:
    return sys.stdout.isatty() and sys.platform != "win32"


def _load(args: argparse.Namespace) -> Config:
    config = load_config(home=args.home, workspace=args.workspace)
    if args.mode:
        config = config.with_security_mode(args.mode)
    if getattr(args, "yolo", False):
        config = config.with_security_mode("yolo")
    if getattr(args, "max_turns", None):
        from dataclasses import replace

        config = replace(config, max_turns=args.max_turns)
    return config


def _approver(config: Config):
    def approve(request: ApprovalRequest) -> bool:
        print("\n" + "!" * 60)
        print(f"需要审批：{request.tool} · 风险 {request.risk.label} · {request.reason}")
        print(f"参数：{request.summary}")
        print(f"（{config.approval_timeout_s:.0f}s 内未确认将拒绝）")
        try:
            answer = input("批准执行？[y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return answer in {"y", "yes", "是", "同意"}

    return approve


def _make_agent(args: argparse.Namespace, *, interactive: bool, printer: Printer) -> Agent:
    config = _load(args)
    provider = build_provider(config.provider, offline=args.offline)
    session_id = getattr(args, "session", None)
    if getattr(args, "continue_", False):
        store = EpisodicStore(config.db_path)
        sessions = store.sessions()
        store.close()
        if sessions:
            session_id = sessions[0]["session_id"]
    agent = Agent(
        config,
        provider=provider,
        approver=_approver(config) if interactive else None,
        offline=args.offline,
        session_id=session_id,
        on_event=printer.event,
        on_delta=None if args.no_stream else printer.delta,
        stream=not args.no_stream,
    )
    if getattr(args, "continue_", False):
        loaded = agent.hydrate(session_id)
        if loaded:
            print(f"[resumed session {agent.session_id}, {loaded} messages]")
    return agent


def _print_offline_warning(agent: Agent) -> None:
    if agent.provider.name == "offline":
        message = (
            "[offline] 未检测到 API key：使用离线 mock（可输入 demo 验证工具循环）。"
            "配置 .env 中的 DEEPSEEK_API_KEY 后即可接真实模型。"
        )
        print(f"\033[33m{message}\033[0m" if sys.stdout.isatty() else message)


def run_chat(args: argparse.Namespace) -> int:
    printer = Printer(json_mode=args.json, quiet=False)
    try:
        agent = _make_agent(args, interactive=sys.stdin.isatty() and not args.prompt, printer=printer)
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"文件系统错误：{exc}", file=sys.stderr)
        return 2
    if not args.json:
        print(BANNER)
        _print_offline_warning(agent)
        print(f"  model={agent.provider.model} · mode={agent.config.security_mode} · home={agent.config.home}")
        print(f"  session={agent.session_id} · tools={len(agent.registry.visible())}+{len(agent.registry.deferred())} deferred")
        print("  输入 /help 查看命令，Ctrl-D 退出\n")

    if args.prompt:
        return _run_once(agent, args.prompt, printer, args)
    if getattr(args, "goal", None):
        if not args.criteria:
            print("--goal 需要同时提供 --criteria", file=sys.stderr)
            return 2
        agent.goal_store.set_goal(args.goal, args.criteria)
        print(f"goal set: {args.goal}")

    if args.json:
        return _interactive(agent, printer, args)
    return _interactive(agent, printer, args)

def _run_once(agent: Agent, prompt: str, printer: Printer, args: argparse.Namespace) -> int:
    try:
        if getattr(args, "goal", None):
            if not args.criteria:
                print("--goal requires --criteria", file=sys.stderr)
                return 2
            agent.goal_store.set_goal(args.goal, args.criteria)
        result = agent.run(prompt)
        printer.final(result.content)
    except BudgetExceeded as exc:
        print(f"\n预算用尽：{exc}", file=sys.stderr)
        return 2
    except ProviderError as exc:
        print(f"\n模型调用失败：{exc}", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("\n[已中断]", file=sys.stderr)
        return 130
    except AgentError as exc:
        print(f"\n运行错误：{exc}", file=sys.stderr)
        return 4
    finally:
        agent.close()
    return 0


def _interactive(agent: Agent, printer: Printer, args: argparse.Namespace) -> int:
    while True:
        try:
            raw = input("\n\033[36m›\033[0m " if _colors() else "\n> ")
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            agent.close()
            return 0
        line = raw.strip()
        if not line:
            continue
        if line in {"/quit", "/exit", "quit", "exit"}:
            agent.close()
            return 0
        if line.startswith("/"):
            outcome = _handle_command(agent, line, printer)
            if outcome == "quit":
                agent.close()
                return 0
            continue
        try:
            result = agent.run(line)
            printer.final(result.content)
        except BudgetExceeded as exc:
            printer.event({"type": "budget_exceeded", "error": str(exc)})
        except ProviderError as exc:
            print(f"\n模型调用失败：{exc}")
        except AgentError as exc:
            print(f"\n运行错误：{exc}")


def _handle_command(agent: Agent, line: str, printer: Printer) -> str | None:
    parts = line.split(maxsplit=1)
    command = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""
    if command == "/help":
        print(HELP_TEXT)
    elif command == "/memory":
        print(agent.memory.snapshot() or "(empty)")
    elif command == "/skills":
        metas = agent.skills.list()
        if not metas:
            print("(no skills)")
        for meta in metas:
            print(f"- {meta.name} [{meta.provenance}]: {meta.description}")
    elif command == "/load":
        if not rest:
            print("用法：/load <skill-name>")
            return None
        try:
            content = agent.skills.load(rest)
            print(f"# {content.meta.name}\n{content.meta.description}\n\n{content.body}")
            if content.references:
                print("\nreferences: " + ", ".join(content.references))
        except AgentError as exc:
            print(f"加载失败：{exc}")
    elif command == "/goal":
        if not rest:
            goal = agent.goal_store.current()
            if goal:
                print(f"goal: {goal.objective}\n判据: {goal.done_criteria}\n轮次: {goal.rounds}/{goal.max_rounds}\n最近判定: {goal.last_verdict} {goal.last_reason}")
            else:
                print("(no active goal)")
        elif rest.lower() in {"off", "clear", "stop"}:
            agent.goal_store.clear()
            print("goal cleared")
        elif "::" in rest:
            objective, criteria = [part.strip() for part in rest.split("::", 1)]
            goal = agent.goal_store.set_goal(objective, criteria)
            print(f"goal set: {goal.objective} (max {goal.max_rounds} rounds)")
        else:
            print("用法：/goal 查看 · /goal <目标>::<完成判据> · /goal off")
    elif command == "/cost":
        stats = agent.stats()
        print(
            f"turns={stats['turns']} tool_iterations={stats['tool_iterations']} "
            f"tokens={stats['prompt_tokens']}+{stats['completion_tokens']} "
            f"cost=${stats['cost_usd']:.4f} tool_defs≈{stats['tool_definition_tokens']} tokens"
        )
    elif command == "/audit":
        count = int(rest) if rest.isdigit() else 10
        entries = agent.audit.read_session(agent.session_id, limit=count)
        for entry in entries:
            if entry.get("event") == "tool_call":
                print(
                    f"[{entry.get('ts')}] {entry.get('tool')} risk={entry.get('risk')} "
                    f"decision={entry.get('decision')} ok={entry.get('ok')} {entry.get('duration_ms')}ms"
                )
    elif command == "/mode":
        print(agent.config.security_mode)
    elif command == "/clear":
        agent.messages = []
        print("上下文已清空（记忆与 skill 保留）")
    else:
        print("未知命令，/help 查看")
    return None


# ---------------------------------------------------------------- subcommands
def _catalog(config: Config) -> SkillCatalog:
    catalog = SkillCatalog(
        [config.builtin_skills, config.skills_dir],
        scanner=ThreatScanner(scope="strict"),
        catalog_char_budget=config.skill_catalog_chars,
        environment=sys.platform,
    )
    catalog.refresh()
    return catalog


def cmd_skills(args: argparse.Namespace) -> int:
    config = _load(args)
    catalog = _catalog(config)
    if args.skills_cmd == "list":
        metas = catalog.list(include_hidden=True)
        if not metas:
            print("(no skills)")
        for meta in metas:
            hidden = "" if meta.scanned else " [unscanned/hidden]"
            print(f"- {meta.name} [{meta.provenance}, {meta.status}]{hidden}: {meta.description}")
        return 0
    if args.skills_cmd == "show":
        content = catalog.load(args.name)
        print(f"# {content.meta.name}\n{content.meta.description}\n\n{content.body}")
        if content.references:
            print("\nreferences:")
            for ref in content.references:
                print(f"- {ref}")
        return 0
    if args.skills_cmd == "install":
        installer = SkillInstaller(
            config.skills_dir,
            scanner=ThreatScanner(scope="strict"),
            snapshot_dir=config.state_dir / "snapshots",
            quarantine_root=config.skills_dir / ".quarantine",
        )
        path = Path(args.path).expanduser()
        if not path.is_absolute():
            path = (config.workspace / path).resolve()
        result = installer.install_dir(path, source=args.source) if path.is_dir() else installer.install_file(path, source=args.source)
        if result.ok:
            print(f"installed {result.name} → {result.path}")
            return 0
        print(f"rejected: {result.reason}" + (f" findings={result.findings}" if result.findings else ""), file=sys.stderr)
        if result.quarantined:
            print(f"quarantined at {result.quarantined}", file=sys.stderr)
        return 1
    print("用法：skills list|show <name>|install <path> [--source community]", file=sys.stderr)
    return 2


def cmd_curator(args: argparse.Namespace) -> int:
    if not getattr(args, "curator_cmd", None):
        print("用法：curator tick [--apply] [--force] | curator restore <name>", file=sys.stderr)
        return 2
    config = _load(args)
    catalog = _catalog(config)
    curator = Curator(
        catalog,
        state_file=config.state_dir / "skills_state.json",
        archive_root=config.skills_dir / ".archive",
        snapshot_dir=config.state_dir / "snapshots",
    )
    if args.curator_cmd == "restore":
        if curator.restore(args.name):
            print(f"restored {args.name}")
            return 0
        print(f"no archived skill named {args.name!r}", file=sys.stderr)
        return 1
    if not args.force:
        should, reason = curator.should_run()
        if not should:
            print(f"curator skipped: {reason}")
            return 0
    report = curator.tick(dry_run=not args.apply)
    mode = "dry-run" if report.dry_run else "applied"
    print(f"curator {mode}: scanned={report.scanned} stale={report.stale} archived={report.archived} restored={report.restored}")
    if report.snapshot:
        print(f"snapshot: {report.snapshot}")
    for note in report.notes:
        print(f"note: {note}")
    return 0


def cmd_memory(args: argparse.Namespace) -> int:
    config = _load(args)
    memory = SemanticMemory(config.memory_file, config.user_file, memory_limit=config.memory_chars, user_limit=config.user_chars)
    memory.begin_session()
    print(memory.snapshot() or "(empty)")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    config = _load(args)
    store = EpisodicStore(config.db_path)
    sessions = store.sessions()
    session = sessions[0]["session_id"] if sessions else None
    store.close()
    from .governance.audit import AuditLog

    log = AuditLog(config.audit_dir, session_id=session or "")
    entries = log.read(days=2, limit=args.limit)
    for entry in entries:
        if entry.get("event") == "tool_call":
            print(
                f"[{entry.get('ts')}] {entry.get('tool'):16s} risk={entry.get('risk'):6s} "
                f"decision={entry.get('decision'):7s} ok={entry.get('ok')} {entry.get('duration_ms')}ms"
            )
    return 0


def cmd_goal(args: argparse.Namespace) -> int:
    config = _load(args)
    store = GoalStore(config.state_dir / "goal.json", max_rounds=config.goal_max_rounds)
    if args.goal_cmd == "clear":
        store.clear()
        print("goal cleared")
        return 0
    goal = store.load()
    if goal is None:
        print("(no goal)")
        return 0
    print(f"objective: {goal.objective}\ncriteria: {goal.done_criteria}\nrounds: {goal.rounds}/{goal.max_rounds}\nactive: {goal.active}")
    print(f"last: {goal.last_verdict} — {goal.last_reason}")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    config = _load(args)
    print(f"Hermes Lite {__version__}")
    print(f"python      {sys.version.split()[0]}")
    print(f"sqlite      {sqlite3.sqlite_version}")
    checks: list[tuple[str, bool, str, bool]] = []
    fts = True
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        conn.close()
    except Exception as exc:  # noqa: BLE001
        fts = False
        detail = str(exc)
    checks.append(("fts5", fts, "" if fts else "SQLite lacks FTS5", True))
    checks.append(("provider key", config.provider.has_key, config.provider.api_key_env if not config.provider.has_key else "set", False))
    checks.append(("home writable", _writable(config.home), str(config.home), True))
    checks.append(("workspace", config.workspace.is_dir(), str(config.workspace), True))
    print(f"mode        {config.security_mode}")
    print(f"model       {config.provider.model} @ {config.provider.base_url}")
    for name, ok, detail, critical in checks:
        label = "ok  " if ok else ("FAIL" if critical else "warn")
        print(f"{label} {name:14s} {detail}")
    return 0 if all(ok for _, ok, _, critical in checks if critical) else 1


def _writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write-probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- entrypoint
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hermes-lite", description="A long-running local AI agent (Hermes Lite).")
    parser.add_argument("--version", action="version", version=f"hermes-lite {__version__}")
    parser.add_argument("--home", help="Agent data directory (default <workspace>/.hermes-lite)")
    parser.add_argument("--workspace", help="Working directory the agent may touch (default cwd)")
    parser.add_argument("--offline", action="store_true", help="Force the offline mock provider")
    parser.add_argument("--yolo", action="store_true", help="Skip approvals (hardline blocks still apply)")
    parser.add_argument("--mode", choices=["in_loop", "on_loop", "yolo", "unattended"])
    parser.add_argument("--json", action="store_true", help="Emit JSONL events")
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--max-turns", type=int)
    parser.add_argument("-p", "--print", dest="prompt", help="One-shot prompt")
    parser.add_argument("--session")
    parser.add_argument("--continue", dest="continue_", action="store_true", help="Resume the most recent session")
    parser.add_argument("--goal")
    parser.add_argument("--criteria")

    sub = parser.add_subparsers(dest="command")

    chat = sub.add_parser("chat", help="Interactive chat (default)")
    chat.set_defaults(func=run_chat)

    skills = sub.add_parser("skills", help="Skill catalog")
    skills_sub = skills.add_subparsers(dest="skills_cmd")
    skills_sub.add_parser("list")
    show = skills_sub.add_parser("show")
    show.add_argument("name")
    install = skills_sub.add_parser("install")
    install.add_argument("path")
    install.add_argument("--source", default="community")
    skills.set_defaults(func=cmd_skills)

    curator = sub.add_parser("curator", help="Skill maintenance (archive-only)")
    curator_sub = curator.add_subparsers(dest="curator_cmd")
    tick = curator_sub.add_parser("tick")
    tick.add_argument("--apply", action="store_true", help="Actually archive (default dry-run)")
    tick.add_argument("--force", action="store_true", help="Ignore the 7-day/idle gate")
    restore = curator_sub.add_parser("restore", help="Move an archived skill back")
    restore.add_argument("name")
    curator.set_defaults(func=cmd_curator)

    memory = sub.add_parser("memory", help="Semantic memory")
    memory_sub = memory.add_subparsers(dest="memory_cmd")
    memory_sub.add_parser("show")
    memory.set_defaults(func=cmd_memory)

    audit = sub.add_parser("audit", help="Audit log")
    audit_sub = audit.add_subparsers(dest="audit_cmd")
    tail = audit_sub.add_parser("tail")
    tail.add_argument("-n", "--limit", type=int, default=20)
    audit.set_defaults(func=cmd_audit)

    goal = sub.add_parser("goal", help="Goal loop state")
    goal_sub = goal.add_subparsers(dest="goal_cmd")
    goal_sub.add_parser("show")
    goal_sub.add_parser("clear")
    goal.set_defaults(func=cmd_goal)

    doctor = sub.add_parser("doctor", help="Environment check")
    doctor.set_defaults(func=cmd_doctor)
    return parser


def main(argv: list[str] | None = None) -> int:
    _reconfigure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        return run_chat(args)
    try:
        return int(func(args))
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"文件系统错误：{exc}", file=sys.stderr)
        return 2
    except AgentError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[已中断]", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
