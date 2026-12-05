"""Shell and VCS tools.

The shell tool is the sharpest edge in the toolset, so it is also the most
gated: hardline patterns are denied before execution (see governance), the
child gets a scrubbed environment, cwd is confined to the workspace, and a
timeout kills the whole process tree.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

from ..errors import ToolError
from ..governance.dangerous import classify_command
from ..governance.redact import scrub_env
from ..risk import Risk
from .fs_tools import _decode, resolve_in_workspace
from .spec import ToolContext, ToolResult, ToolSpec, object_schema, truncate_middle

IS_WINDOWS = sys.platform.startswith("win")
MAX_TIMEOUT = 600.0


def _kill_tree(pid: int) -> None:
    try:
        if IS_WINDOWS:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
        else:
            os.killpg(os.getpgid(pid), 9)
    except (OSError, subprocess.SubprocessError):
        pass


def _child_env() -> dict[str, str]:
    env = scrub_env()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["NO_COLOR"] = "1"
    return env


def run_command(args: dict, ctx: ToolContext) -> ToolResult:
    command = str(args.get("command") or "").strip()
    if not command:
        return ToolResult.failure("command must not be empty")
    cwd = resolve_in_workspace(ctx, args.get("cwd") or ".")
    if not cwd.is_dir():
        return ToolResult.failure(f"cwd is not a directory: {cwd}")
    timeout = min(MAX_TIMEOUT, max(1.0, float(args.get("timeout_s") or 60)))

    popen_kwargs: dict = {
        "shell": True,
        "cwd": str(cwd),
        "env": _child_env(),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
    }
    if IS_WINDOWS:
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    started = time.monotonic()
    proc = subprocess.Popen(command, **popen_kwargs)
    timed_out = False
    try:
        raw, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc.pid)
        try:
            raw, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            raw = b""
    duration = time.monotonic() - started
    output = _decode(raw or b"").rstrip()
    output, truncated = truncate_middle(output, ctx.config.max_tool_result_chars)
    header = f"$ {command}\nexit={proc.returncode} · {duration:.0f}ms · cwd={cwd.name or cwd}"
    body = f"{header}\n{output}" if output else header
    if truncated:
        body += "\n[output truncated]"
    if timed_out:
        return ToolResult.failure(f"command timed out after {timeout:.0f}s (process tree killed)", content=body)
    if proc.returncode != 0:
        return ToolResult.failure(f"exit code {proc.returncode}", content=body)
    return ToolResult.success(body)


def git(args: dict, ctx: ToolContext) -> ToolResult:
    subcommand = str(args.get("subcommand") or "status")
    allowed = {"status", "diff", "log", "show", "branch", "rev-parse"}
    if subcommand not in allowed:
        return ToolResult.failure(f"read-only git subcommands only: {', '.join(sorted(allowed))}")
    extra = [str(a) for a in (args.get("args") or [])]
    cwd = resolve_in_workspace(ctx, args.get("cwd") or ".")
    command = ["git", subcommand, *extra]
    try:
        proc = subprocess.run(
            command,
            cwd=str(cwd),
            env=_child_env(),
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return ToolResult.failure(f"git failed: {exc}")
    output = _decode(proc.stdout + proc.stderr).rstrip()
    output, truncated = truncate_middle(output, ctx.config.max_tool_result_chars)
    if proc.returncode != 0:
        return ToolResult.failure(f"git {subcommand} exited {proc.returncode}", content=output)
    return ToolResult.success(output or "(no output)")


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="run_command",
            description=(
                "Run a shell command in the workspace and return combined output. "
                "Use for tests/builds and inspection. Destructive commands are blocked or need approval. "
                "Do not use it to read files (use read_file) or to fetch URLs (use http_get)."
            ),
            parameters=object_schema(
                {
                    "command": {"type": "string", "description": "Shell command line"},
                    "cwd": {"type": "string", "description": "Workspace-relative working directory"},
                    "timeout_s": {"type": "number", "minimum": 1, "maximum": 600, "description": "Default 60"},
                },
                ["command"],
            ),
            handler=run_command,
            risk=lambda args: classify_command(str(args.get("command") or "")),
            timeout_s=120.0,
            toolset="shell",
        ),
        ToolSpec(
            name="git",
            description=(
                "Read-only git inspection (status/diff/log/show/branch/rev-parse). "
                "For commits or pushes use run_command; those go through approval."
            ),
            parameters=object_schema(
                {
                    "subcommand": {"type": "string", "enum": ["status", "diff", "log", "show", "branch", "rev-parse"]},
                    "args": {"type": "array", "items": {"type": "string"}, "description": "Extra arguments"},
                    "cwd": {"type": "string"},
                },
                ["subcommand"],
            ),
            handler=git,
            risk=Risk.LOW,
            toolset="vcs",
            deferred=True,
            timeout_s=40.0,
        ),
    ]
