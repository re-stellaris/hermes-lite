"""Filesystem tools: read, write, edit, list.

All paths are confined to the session workspace. Writes are atomic
(tmp + os.replace) so Ctrl-C can never leave a half-written file.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from ..errors import ToolError
from ..risk import Risk
from .spec import ToolContext, ToolResult, ToolSpec, object_schema

MAX_READ_BYTES = 2 * 1024 * 1024
MAX_WRITE_CHARS = 1_500_000
MAX_LIST_ENTRIES = 400


def resolve_in_workspace(ctx: ToolContext, path: str) -> Path:
    raw = Path(str(path or ".")).expanduser()
    candidate = raw if raw.is_absolute() else ctx.workspace / raw
    resolved = candidate.resolve()
    root = ctx.workspace.resolve()
    if resolved != root and not resolved.is_relative_to(root):
        raise ToolError(f"path escapes workspace: {path!r}")
    return resolved


def _relative(ctx: ToolContext, path: Path) -> str:
    try:
        return path.relative_to(ctx.workspace.resolve()).as_posix() or "."
    except ValueError:
        return str(path)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("gbk", errors="replace")


def read_file(args: dict, ctx: ToolContext) -> ToolResult:
    path = resolve_in_workspace(ctx, args.get("path", ""))
    if not path.exists():
        return ToolResult.failure(f"file not found: {_relative(ctx, path)}")
    if not path.is_file():
        return ToolResult.failure(f"not a file: {_relative(ctx, path)}")
    size = path.stat().st_size
    with path.open("rb") as fh:
        data = fh.read(MAX_READ_BYTES + 1)
    truncated_bytes = len(data) > MAX_READ_BYTES
    if b"\x00" in data[:8192]:
        return ToolResult.failure(f"binary file (refusing to print): {_relative(ctx, path)} ({size} bytes)")
    text = _decode(data[:MAX_READ_BYTES])
    lines = text.splitlines()
    total = len(lines)
    offset = max(1, int(args.get("offset") or 1))
    limit = min(2000, max(1, int(args.get("limit") or 400)))
    start = min(offset, max(1, total))
    end = min(total, start + limit - 1)
    numbered = "\n".join(f"{i:6d}\t{lines[i - 1]}" for i in range(start, end + 1))
    header = f"# {_relative(ctx, path)} — {total} lines, showing {start}-{end}"
    if truncated_bytes:
        header += f" (file larger than {MAX_READ_BYTES} bytes, tail not read)"
    footer = "" if end >= total else f"\n... ({total - end} more lines, use offset={end + 1})"
    return ToolResult.success(f"{header}\n{numbered}{footer}")


def write_file(args: dict, ctx: ToolContext) -> ToolResult:
    path = resolve_in_workspace(ctx, args.get("path", ""))
    content = str(args.get("content") or "")
    if len(content) > MAX_WRITE_CHARS:
        return ToolResult.failure(f"content too large ({len(content)} chars > {MAX_WRITE_CHARS})")
    if path.is_dir():
        return ToolResult.failure(f"path is a directory: {_relative(ctx, path)}")
    _atomic_write(path, content)
    return ToolResult.success(f"wrote {len(content)} chars ({content.count(chr(10)) + 1} lines) to {_relative(ctx, path)}")


def edit_file(args: dict, ctx: ToolContext) -> ToolResult:
    path = resolve_in_workspace(ctx, args.get("path", ""))
    if not path.is_file():
        return ToolResult.failure(f"file not found: {_relative(ctx, path)}")
    old = str(args.get("old_string") or "")
    new = str(args.get("new_string") or "")
    replace_all = bool(args.get("replace_all"))
    if not old:
        return ToolResult.failure("old_string must not be empty")
    text = path.read_text(encoding="utf-8", errors="replace")
    count = text.count(old)
    if count == 0:
        return ToolResult.failure(
            f"old_string not found in {_relative(ctx, path)}. Read the file first and copy the exact text "
            "(including indentation)."
        )
    if count > 1 and not replace_all:
        return ToolResult.failure(
            f"old_string appears {count} times in {_relative(ctx, path)}; add surrounding context or pass replace_all=true"
        )
    updated = text.replace(old, new, -1 if replace_all else 1)
    _atomic_write(path, updated)
    replaced = count if replace_all else 1
    line_no = text[: text.index(old)].count("\n") + 1
    return ToolResult.success(f"replaced {replaced} occurrence(s) at line {line_no} in {_relative(ctx, path)}")


def list_dir(args: dict, ctx: ToolContext) -> ToolResult:
    path = resolve_in_workspace(ctx, args.get("path", "."))
    if not path.is_dir():
        return ToolResult.failure(f"not a directory: {_relative(ctx, path)}")
    depth = min(3, max(1, int(args.get("depth") or 1)))
    include_hidden = bool(args.get("include_hidden"))
    base = path
    entries: list[str] = []
    count = 0

    def walk(current: Path, level: int) -> None:
        nonlocal count
        try:
            children = sorted(current.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except OSError as exc:
            entries.append(f"{'  ' * level}[error: {exc}]")
            return
        for child in children:
            if not include_hidden and child.name.startswith("."):
                continue
            if count >= MAX_LIST_ENTRIES:
                return
            count += 1
            rel = child.relative_to(base).as_posix()
            if child.is_dir():
                entries.append(f"{'  ' * level}{rel}/")
                if level < depth:
                    walk(child, level + 1)
            else:
                try:
                    size = child.stat().st_size
                except OSError:
                    size = -1
                entries.append(f"{'  ' * level}{rel} ({size} bytes)")
        return

    walk(path, 0)
    if not entries:
        return ToolResult.success(f"# {_relative(ctx, path)}/\n(empty)")
    more = "\n… (truncated, too many entries)" if count >= MAX_LIST_ENTRIES else ""
    return ToolResult.success(f"# {_relative(ctx, path)}/\n" + "\n".join(entries) + more)


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="read_file",
            description=(
                "Read a UTF-8 text file inside the workspace, with line numbers. "
                "Use offset/limit for big files. Not for binaries."
            ),
            parameters=object_schema(
                {
                    "path": {"type": "string", "description": "Workspace-relative path, e.g. src/app.py"},
                    "offset": {"type": "integer", "minimum": 1, "description": "First line (1-based), default 1"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 2000, "description": "Max lines, default 400"},
                },
                ["path"],
            ),
            handler=read_file,
            risk=Risk.LOW,
            toolset="fs",
        ),
        ToolSpec(
            name="write_file",
            description=(
                "Create or overwrite a file atomically. Prefer edit_file for changing an existing file; "
                "write_file replaces the whole file."
            ),
            parameters=object_schema(
                {
                    "path": {"type": "string", "description": "Workspace-relative path"},
                    "content": {"type": "string", "description": "Full new file content"},
                },
                ["path", "content"],
            ),
            handler=write_file,
            risk=Risk.LOW,
            toolset="fs",
        ),
        ToolSpec(
            name="edit_file",
            description=(
                "Replace an exact literal string in a file. old_string must match exactly once unless "
                "replace_all=true. Read the file first; do not guess whitespace."
            ),
            parameters=object_schema(
                {
                    "path": {"type": "string"},
                    "old_string": {"type": "string", "minLength": 1},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean", "description": "Replace every occurrence"},
                },
                ["path", "old_string", "new_string"],
            ),
            handler=edit_file,
            risk=Risk.LOW,
            toolset="fs",
        ),
        ToolSpec(
            name="list_dir",
            description="List files under a workspace directory, up to 3 levels deep. Skips dotfiles unless asked.",
            parameters=object_schema(
                {
                    "path": {"type": "string", "description": "Directory, default '.'"},
                    "depth": {"type": "integer", "minimum": 1, "maximum": 3},
                    "include_hidden": {"type": "boolean"},
                }
            ),
            handler=list_dir,
            risk=Risk.LOW,
            toolset="fs",
        ),
    ]
