"""Skill tools: Level 0/1/2 loading, plus agent-authored and installed skills."""

from __future__ import annotations

from ..errors import AgentError, SkillError, ToolError
from ..risk import Risk
from .fs_tools import resolve_in_workspace
from .spec import ToolContext, ToolResult, ToolSpec, object_schema


def _skills(ctx: ToolContext):
    if ctx.skills is None:
        raise ToolError("skill catalog is not available")
    return ctx.skills


def skill_list(args: dict, ctx: ToolContext) -> ToolResult:
    skills = _skills(ctx)
    metas = skills.list()
    if not metas:
        return ToolResult.success("no skills installed")
    lines = [f"# {len(metas)} skill(s)"]
    for meta in metas:
        flags = f"{meta.provenance}" + (f", {meta.status}" if meta.status != "active" else "")
        lines.append(f"- {meta.name} [{flags}]: {meta.description}")
    return ToolResult.success("\n".join(lines))


def skill_load(args: dict, ctx: ToolContext) -> ToolResult:
    skills = _skills(ctx)
    name = str(args.get("name") or "").strip()
    if not name:
        return ToolResult.failure("name must not be empty")
    try:
        content = skills.load(name)
    except (SkillError, AgentError) as exc:
        return ToolResult.failure(str(exc))
    if ctx.curator is not None:
        try:
            ctx.curator.mark_used(name)
        except Exception:  # noqa: BLE001 - usage tracking must not block loading
            pass
    body = content.body
    if len(body) > 24000:
        body = body[:24000] + "\n\n… (skill body truncated; read references for detail)"
    refs = "\n".join(f"- {ref}" for ref in content.references) or "(none)"
    return ToolResult.success(
        f"# Skill: {content.meta.name}\n{content.meta.description}\n\n{body}\n\n## References (read with skill_reference)\n{refs}"
    )


def skill_reference(args: dict, ctx: ToolContext) -> ToolResult:
    skills = _skills(ctx)
    name = str(args.get("name") or "").strip()
    rel_path = str(args.get("path") or "").strip()
    if not name or not rel_path:
        return ToolResult.failure("name and path are required")
    try:
        text = skills.read_reference(name, rel_path)
    except (SkillError, AgentError) as exc:
        return ToolResult.failure(str(exc))
    return ToolResult.success(f"# {name}/{rel_path}\n\n{text}")


def skill_create(args: dict, ctx: ToolContext) -> ToolResult:
    if ctx.installer is None:
        raise ToolError("skill installer is not available")
    name = str(args.get("name") or "").strip()
    description = str(args.get("description") or "").strip()
    body = str(args.get("body") or "").strip()
    if not name or not description or not body:
        return ToolResult.failure("name, description and body are required")
    result = ctx.installer.install_text(name, description, body, source="agent")
    if not result.ok:
        return ToolResult.failure(f"skill not installed: {result.reason}" + (f" findings={result.findings}" if result.findings else ""))
    if ctx.skills is not None:
        ctx.skills.refresh()
    return ToolResult.success(f"installed skill {name} at {result.path} (source=agent, scanned)")


def skill_install_path(args: dict, ctx: ToolContext) -> ToolResult:
    if ctx.installer is None:
        raise ToolError("skill installer is not available")
    path = resolve_in_workspace(ctx, args.get("path", ""))
    source = str(args.get("source") or "community")
    if path.is_dir():
        result = ctx.installer.install_dir(path, source=source)
    elif path.is_file():
        result = ctx.installer.install_file(path, source=source)
    else:
        return ToolResult.failure(f"path not found: {path}")
    if not result.ok:
        return ToolResult.failure(f"skill not installed: {result.reason}")
    if ctx.skills is not None:
        ctx.skills.refresh()
    return ToolResult.success(f"installed skill {result.name} from {path} (source={source}, scanned)")


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="skill_list",
            description="List installed skills (name + description + provenance). The catalog is already in your system prompt; use this when you need freshness.",
            parameters=object_schema({}),
            handler=skill_list,
            risk=Risk.LOW,
            toolset="skills",
        ),
        ToolSpec(
            name="skill_load",
            description=(
                "Load a skill's full instructions. Load it when the task matches its description, "
                "before improvising a procedure. Do not load skills just to pad context."
            ),
            parameters=object_schema(
                {"name": {"type": "string", "description": "Skill name from the catalog"}},
                ["name"],
            ),
            handler=skill_load,
            risk=Risk.LOW,
            toolset="skills",
        ),
        ToolSpec(
            name="skill_reference",
            description="Read a reference file that a loaded skill points to (Level 2 on-demand loading).",
            parameters=object_schema(
                {"name": {"type": "string"}, "path": {"type": "string", "description": "Relative path inside the skill directory"}},
                ["name", "path"],
            ),
            handler=skill_reference,
            risk=Risk.LOW,
            toolset="skills",
        ),
        ToolSpec(
            name="skill_create",
            description=(
                "Create or update an agent-authored skill after learning a reusable procedure. "
                "Name skills by class of task, never by ticket/error id. "
                "Do not encode environment-specific failures or negative 'tool X never works' rules."
            ),
            parameters=object_schema(
                {
                    "name": {"type": "string"},
                    "description": {"type": "string", "description": "When to use it, one sentence"},
                    "body": {"type": "string", "description": "Markdown instructions, including pitfalls and when NOT to use it"},
                },
                ["name", "description", "body"],
            ),
            handler=skill_create,
            risk=Risk.MEDIUM,
            toolset="skills",
            deferred=True,
        ),
        ToolSpec(
            name="skill_install_path",
            description="Install a third-party skill from a workspace path. It is scanned first and quarantined if it looks malicious.",
            parameters=object_schema(
                {
                    "path": {"type": "string", "description": "Directory or SKILL.md inside the workspace"},
                    "source": {"type": "string", "enum": ["community", "trusted", "user"]},
                },
                ["path"],
            ),
            handler=skill_install_path,
            risk=Risk.HIGH,
            toolset="skills",
            deferred=True,
        ),
    ]
