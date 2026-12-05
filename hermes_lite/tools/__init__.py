"""Built-in tool set. Adding a tool = one module + one register line here."""

from __future__ import annotations

from ..config import Config
from . import disclosure, fs_tools, memory_tools, net_tools, plan_tools, shell_tools, skill_tools
from .registry import ToolRegistry

__all__ = ["ToolRegistry", "build_registry", "fs_tools", "shell_tools", "memory_tools", "skill_tools", "plan_tools", "net_tools", "disclosure"]


def build_registry(config: Config) -> ToolRegistry:
    registry = ToolRegistry(max_result_chars=config.max_tool_result_chars)
    registry.register_many(fs_tools.tools())
    registry.register_many(shell_tools.tools())
    registry.register_many(memory_tools.tools())
    registry.register_many(skill_tools.tools())
    registry.register_many(plan_tools.tools())
    registry.register_many(net_tools.tools())
    registry.register_many(disclosure.tools())
    return registry
