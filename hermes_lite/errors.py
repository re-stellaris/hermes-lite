"""Error taxonomy.

Every failure the loop can hit has a named error so the CLI can print a clear
message instead of silently truncating or crashing.
"""

from __future__ import annotations


class AgentError(Exception):
    """Base class for all agent errors."""


class ConfigError(AgentError):
    """Bad/missing configuration."""


class ProviderError(AgentError):
    """Provider request failed."""

    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class ProviderTimeout(ProviderError):
    """Provider timed out."""


class BudgetExceeded(AgentError):
    """A turn/session budget was exhausted."""


class Cancelled(AgentError):
    """The user cancelled the current run (Ctrl-C or cancel event)."""


class ToolError(AgentError):
    """Tool execution failed in an expected way."""


class ApprovalDenied(ToolError):
    """The approval gate denied a tool call."""


class MemoryError_(AgentError):
    """Memory write rejected (budget, injection, parse failure)."""


class SkillError(AgentError):
    """Skill load/install/scan error."""


class ThreatDetected(AgentError):
    """A threat scanner matched on content about to be persisted."""

    def __init__(self, message: str, findings: list[str] | None = None):
        super().__init__(message)
        self.findings = findings or []
