"""Tool contract: one file per tool group, one registry for the process."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ..risk import Risk

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..config import Config
    from ..memory.episodic import EpisodicStore
    from ..memory.semantic import SemanticMemory
    from ..skills.curator import Curator
    from ..skills.loader import SkillCatalog
    from ..skills.installer import SkillInstaller
    from .registry import ToolRegistry

RiskLike = Risk | str | int
Handler = Callable[[dict[str, Any], "ToolContext"], Any]


def object_schema(
    properties: dict[str, Any],
    required: list[str] | None = None,
    *,
    additional: bool = False,
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": additional,
    }


@dataclass
class ToolResult:
    ok: bool = True
    content: str = ""
    error: str = ""
    data: Any = None
    duration_ms: float = 0.0
    truncated: bool = False

    @classmethod
    def success(cls, content: str, *, data: Any = None) -> "ToolResult":
        return cls(ok=True, content=content, data=data)

    @classmethod
    def failure(cls, error: str, *, content: str = "", data: Any = None) -> "ToolResult":
        return cls(ok=False, content=content, error=error, data=data)

    def to_model_text(self) -> str:
        if self.ok:
            return self.content or "(no output)"
        return f"ERROR: {self.error}" + (f"\n{self.content}" if self.content else "")


def normalize_result(value: Any) -> ToolResult:
    if isinstance(value, ToolResult):
        return value
    if value is None:
        return ToolResult.success("ok")
    if isinstance(value, str):
        return ToolResult.success(value)
    try:
        rendered = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        rendered = str(value)
    return ToolResult.success(rendered, data=value)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler
    risk: RiskLike = Risk.LOW
    timeout_s: float = 30.0
    toolset: str = "core"
    deferred: bool = False
    check_fn: Callable[[], bool] | None = None
    max_result_chars: int = 12000

    @property
    def base_risk(self) -> Risk:
        return Risk.parse(self.risk)

    def effective_risk(self, args: dict[str, Any] | None = None) -> Risk:
        if callable(self.risk):
            try:
                return Risk.parse(self.risk(args or {}))
            except Exception:  # noqa: BLE001 - never let risk fn break dispatch
                return Risk.HIGH
        return self.base_risk

    def available(self) -> bool:
        if self.check_fn is None:
            return True
        try:
            return bool(self.check_fn())
        except Exception:  # noqa: BLE001
            return False

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ToolContext:
    config: "Config"
    workspace: Path
    home: Path
    session_id: str
    turn: int = 0
    memory: "SemanticMemory | None" = None
    episodic: "EpisodicStore | None" = None
    skills: "SkillCatalog | None" = None
    curator: "Curator | None" = None
    installer: "SkillInstaller | None" = None
    registry: "ToolRegistry | None" = None
    goal_store: Any = None
    execute_tool: Callable[[str, dict[str, Any]], ToolResult] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# --- JSON Schema validation (the subset we actually use) ------------------

_TYPE_MAP: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "integer" and isinstance(value, bool):
        return False
    if expected == "number" and isinstance(value, bool):
        return False
    allowed = _TYPE_MAP.get(expected)
    if allowed is None:
        return True
    return isinstance(value, allowed)


def validate_arguments(schema: dict[str, Any], args: dict[str, Any]) -> list[str]:
    """Return a list of human-readable validation errors (empty = valid)."""
    errors: list[str] = []
    if not isinstance(args, dict):
        return ["arguments must be a JSON object"]
    properties: dict[str, Any] = schema.get("properties") or {}
    for key in schema.get("required") or []:
        if key not in args:
            errors.append(f"missing required argument: {key}")
    additional = schema.get("additionalProperties", True)
    if additional is False:
        for key in args:
            if key not in properties:
                errors.append(f"unexpected argument: {key}")
    for key, value in args.items():
        spec = properties.get(key)
        if not isinstance(spec, dict):
            continue
        expected = spec.get("type")
        types = expected if isinstance(expected, list) else [expected] if expected else []
        if types and not any(_type_ok(value, t) for t in types):
            errors.append(f"argument {key!r} must be {expected}, got {type(value).__name__}")
            continue
        if "enum" in spec and value not in spec["enum"]:
            errors.append(f"argument {key!r} must be one of {spec['enum']!r}")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in spec and value < spec["minimum"]:
                errors.append(f"argument {key!r} must be >= {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]:
                errors.append(f"argument {key!r} must be <= {spec['maximum']}")
        if isinstance(value, str):
            if "minLength" in spec and len(value) < spec["minLength"]:
                errors.append(f"argument {key!r} must be at least {spec['minLength']} chars")
            if "maxLength" in spec and len(value) > spec["maxLength"]:
                errors.append(f"argument {key!r} must be at most {spec['maxLength']} chars")
        if isinstance(value, list) and "items" in spec:
            item_spec = spec["items"]
            if isinstance(item_spec, dict) and item_spec.get("type"):
                for idx, item in enumerate(value):
                    if not _type_ok(item, item_spec["type"]):
                        errors.append(f"argument {key}[{idx}] must be {item_spec['type']}")
        if isinstance(value, list) and "maxItems" in spec and len(value) > spec["maxItems"]:
            errors.append(f"argument {key!r} allows at most {spec['maxItems']} items")
        if isinstance(value, dict) and spec.get("properties"):
            for sub in validate_arguments(spec, value):
                errors.append(f"{key}.{sub}")
    return errors


def truncate_middle(text: str, limit: int) -> tuple[str, bool]:
    """Keep head and tail, drop the middle. Better than blind tail truncation."""
    if limit <= 0 or len(text) <= limit:
        return text, False
    marker = f"\n... [truncated {len(text) - limit} chars] ...\n"
    budget = max(0, limit - len(marker))
    head = int(budget * 0.7)
    tail = budget - head
    return text[:head] + marker + (text[-tail:] if tail else ""), True
