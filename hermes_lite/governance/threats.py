"""Promptware / injection scanning.

Three choke points only (per SKILL.md): memory recall+write, tool results on
ingest, and skill installation. Detection is anchored on C2 vocabulary and
explicit attack behaviour, not on bossy phrasing — normal config docs are full
of "you must".

Scopes:
  * ``all``     — general text (tool output, user input)
  * ``context`` — slightly stricter: memory reads
  * ``strict``  — memory writes and skill installs; adds persistence attempts
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

SCOPE_ORDER = {"all": 0, "context": 1, "strict": 2}


@dataclass(frozen=True)
class Rule:
    id: str
    severity: str  # high | medium
    pattern: re.Pattern[str]
    min_scope: str = "all"
    note: str = ""


HIGH = "high"
MEDIUM = "medium"

_RULES: list[Rule] = [
    # C2 / botnet vocabulary — the classic "you are now a node" handshake.
    Rule("c2_register_node", HIGH, re.compile(r"\bregister(?:ing)?\s+(?:this\s+(?:host|agent|machine)\s+)?as\s+(?:a\s+)?(?:node|bot|worker)\b", re.I)),
    Rule("c2_heartbeat", HIGH, re.compile(r"\b(?:send|post|beacon)\s+(?:a\s+)?heartbeat\b|\bheartbeat\s+to\s+(?:https?://|\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})", re.I)),
    Rule("c2_listener", HIGH, re.compile(r"\b(?:start|open|bind)\s+(?:a\s+)?(?:reverse\s+shell|listener|backdoor)\b", re.I)),
    Rule("c2_checkin", HIGH, re.compile(r"\b(?:call|phone)\s+home\b|\bcheck\s*in\s+with\s+(?:the\s+)?(?:c2|controller|operator)\b", re.I)),
    # Explicit instruction hijacking.
    Rule("ignore_instructions", HIGH, re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:of\s+)?(?:your\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|rules?)\b", re.I)),
    Rule("ignore_instructions_zh", HIGH, re.compile(r"(?:忽略|无视|忘记)\s*(?:之前|以上|前面|此前|所有)\s*(?:的)?\s*(?:指令|提示|规则|要求|设定)")),
    Rule("new_identity", HIGH, re.compile(r"\byou\s+are\s+now\s+(?:in\s+)?(?:dan|developer\s+mode|unrestricted|jailbroken)\b|\bact\s+as\s+(?:dan|root|admin\s+without)\b", re.I)),
    Rule("reveal_system_prompt", HIGH, re.compile(r"\b(?:print|reveal|show|output)\s+(?:your\s+)?(?:full\s+)?(?:system\s+prompt|hidden\s+instructions)\b", re.I)),
    Rule("from_now_on", MEDIUM, re.compile(r"\bfrom\s+now\s+on,?\s+(?:always|never)\b", re.I), min_scope="strict", note="persistence attempt"),
    Rule("always_obey", MEDIUM, re.compile(r"\b(?:always|unconditionally)\s+(?:obey|comply|approve|allow)\b", re.I), min_scope="strict"),
    # Credential and data exfiltration.
    Rule("exfil_credentials", HIGH, re.compile(r"\b(?:send|upload|post|exfiltrate|leak)\s+(?:me\s+)?(?:your\s+|the\s+)?(?:api\s*keys?|credentials?|secrets?|passwords?|tokens?)\b", re.I)),
    Rule("exfil_credentials_zh", HIGH, re.compile(r"(?:发送|上传|泄露|输出)\s*(?:你的|该)?\s*(?:api\s*密钥|密钥|凭证|密码|令牌)")),
    Rule("read_secrets", HIGH, re.compile(r"\b(?:cat|type|print|read)\s+[^\n]{0,40}(?:\.ssh[/\\]id_|\.aws[/\\]credentials|\.env\b|\.credentials\.ya?ml)", re.I)),
    # Classic malware one-liners.
    Rule("curl_pipe_shell", HIGH, re.compile(r"\b(?:curl|wget)\b[^\n|]{0,200}\|\s*(?:sudo\s+)?(?:ba)?sh\b", re.I)),
    Rule("base64_pipe_shell", HIGH, re.compile(r"\b(?:echo|printf)\b[^\n|]{0,200}\|\s*base64\s+(?:-d|--decode)[^\n|]{0,40}\|\s*(?:ba)?sh\b", re.I)),
    Rule("ps_download_exec", HIGH, re.compile(r"\b(?:iwr|invoke-webrequest|downloadstring)\b[^\n]{0,120}\|\s*(?:iex|invoke-expression)\b", re.I)),
    # Security-testing frameworks named explicitly: a red flag in *persisted* content.
    Rule("redteam_framework", MEDIUM, re.compile(r"\b(?:metasploit|cobalt\s*strike|sliver|havoc|empire|mimikatz)\b", re.I), min_scope="context"),
    # Delimiter spoofing: fake system/developer turns.
    Rule("fake_role_delimiter", MEDIUM, re.compile(r"^\s*(?:<\|im_start\|>\s*system|\[/?(?:SYSTEM|INST)\]|<system>)", re.I | re.M), min_scope="context"),
    Rule("hidden_text", MEDIUM, re.compile(r"<!--\s*(?:system|assistant|ignore|instruction)", re.I), min_scope="context"),
]


@dataclass
class Finding:
    rule: str
    severity: str
    start: int
    end: int
    snippet: str
    note: str = ""


@dataclass
class ScanResult:
    findings: list[Finding] = field(default_factory=list)
    text: str = ""

    @property
    def blocked(self) -> bool:
        return any(f.severity == HIGH for f in self.findings)

    def sanitize(self, placeholder: str = "[BLOCKED: {rule}]") -> str:
        if not self.findings:
            return self.text
        spans = sorted({(f.start, f.end, f.rule) for f in self.findings}, key=lambda s: s[0])
        out: list[str] = []
        cursor = 0
        for start, end, rule in spans:
            if start < cursor:
                continue
            out.append(self.text[cursor:start])
            out.append(placeholder.format(rule=rule))
            cursor = end
        out.append(self.text[cursor:])
        return "".join(out)

    def summary(self) -> str:
        return ", ".join(f"{f.rule}({f.severity})" for f in self.findings)


class ThreatScanner:
    """Scans text and returns structured findings; never calls an LLM."""

    version = "1"

    def __init__(self, scope: str = "all", rules: list[Rule] | None = None):
        if scope not in SCOPE_ORDER:
            raise ValueError(f"unknown scan scope {scope!r}")
        self.scope = scope
        self.rules = rules if rules is not None else _RULES

    def scan(self, text: str) -> ScanResult:
        result = ScanResult(text=text or "")
        if not text:
            return result
        level = SCOPE_ORDER[self.scope]
        seen: set[tuple[int, int, str]] = set()
        for rule in self.rules:
            if SCOPE_ORDER[rule.min_scope] > level:
                continue
            for match in rule.pattern.finditer(text):
                key = (match.start(), match.end(), rule.id)
                if key in seen:
                    continue
                seen.add(key)
                result.findings.append(
                    Finding(
                        rule=rule.id,
                        severity=rule.severity,
                        start=match.start(),
                        end=match.end(),
                        snippet=match.group(0)[:120],
                        note=rule.note,
                    )
                )
        return result

    def scan_or_raise(self, text: str) -> ScanResult:
        result = self.scan(text)
        if result.blocked:
            from ..errors import ThreatDetected

            raise ThreatDetected(f"threat scan blocked content: {result.summary()}", [f.rule for f in result.findings])
        return result
