"""Secret handling: environment stripping for child processes, text redaction."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping

# Environment variables a tool subprocess may keep. Everything else that looks
# like a credential is dropped before spawn.
SAFE_ENV_KEYS = {
    "PATH",
    "PATHEXT",
    "COMSPEC",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "TEMP",
    "TMP",
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMDATA",
    "OS",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "PROCESSOR_IDENTIFIER",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "SHELL",
    "PWD",
    "PYTHONIOENCODING",
    "PYTHONUTF8",
    "VIRTUAL_ENV",
    "USERNAME",
    "USERDOMAIN",
    "LOGNAME",
    "COLORTERM",
    "NO_COLOR",
}

SAFE_ENV_PREFIXES = ("LC_",)

SENSITIVE_ENV_RE = re.compile(
    r"(api[_-]?key|secret|token|passw|credential|private[_-]?key|auth|session|cookie|bearer)",
    re.I,
)

# Never pass these even if someone allowlists them by prefix.
HARD_DENY_ENV_RE = re.compile(r"^(?:HERMES_LITE_|DSH_|OPENAI_|ANTHROPIC_|DEEPSEEK_|GEMINI_|AWS_|AZURE_|GITHUB_TOKEN|GH_TOKEN)", re.I)

_TEXT_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"), "[REDACTED:api_key]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED:github_token]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED:aws_key]"),
    (re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{20,}=*\b", re.I), "Bearer [REDACTED]"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"), "[REDACTED:jwt]"),
]


def scrub_env(env: Mapping[str, str] | None = None, *, extra_allow: Iterable[str] = ()) -> dict[str, str]:
    """Return a child-process environment with credentials removed."""
    source = dict(os.environ if env is None else env)
    allow = SAFE_ENV_KEYS | {k.upper() for k in extra_allow}
    out: dict[str, str] = {}
    for key, value in source.items():
        upper = key.upper()
        if HARD_DENY_ENV_RE.search(key):
            continue
        if key in allow or upper in allow or any(upper.startswith(p) for p in SAFE_ENV_PREFIXES):
            if SENSITIVE_ENV_RE.search(key) and key not in allow:
                continue
            out[key] = value
    return out


def redact_text(text: str) -> str:
    if not text:
        return text
    for pattern, replacement in _TEXT_PATTERNS:
        text = pattern.sub(replacement, text)
    return text
