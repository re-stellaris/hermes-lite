"""Command danger classification.

Two tiers, deliberately different:

* **hardline** — unconditional deny, even under YOLO. Catastrophic,
  irreversible, or takes the machine down.
* **dangerous** — allowed only through approval (which YOLO skips, by design).

Everything else is ``medium`` unless it is a known read-only command.
"""

from __future__ import annotations

import re

from ..risk import Risk

# (rule id, pattern). Matched against a normalised (lowercased) command string.
HARDLINE: list[tuple[str, re.Pattern[str]]] = [
    ("rm_root", re.compile(r"\brm\s+(?:-[a-zA-Z]*[rf][a-zA-Z]*\s+)+(?:/|/\*|/\.\.)(?:\s|$)")),
    ("rm_root_ref", re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+/(?:\s|$)")),
    ("mkfs", re.compile(r"\bmkfs(?:\.\w+)?\b")),
    ("dd_disk", re.compile(r"\bdd\b[^\n]{0,200}\bof=/dev/(?:sd|nvme|hd|vd|disk)")),
    ("format_drive", re.compile(r"\bformat\s+[a-z]:")),
    ("diskpart", re.compile(r"\bdiskpart\b")),
    ("bcdedit", re.compile(r"\bbcdedit\b")),
    ("vssadmin_delete", re.compile(r"\bvssadmin\b[^\n]{0,80}\bdelete\b")),
    ("cipher_wipe", re.compile(r"\bcipher\s+/w\b")),
    ("del_drive_root", re.compile(r"\bdel\s+(?:/[a-z]\s+)*[a-z]:[\\/](?:\s|$)|\bdel\s+/[fsq]+\s+[a-z]:\*?")),
    ("rd_drive_root", re.compile(r"\b(?:rd|rmdir)\s+/s\s+(?:/q\s+)?[a-z]:[\\/]?(?:\s|$)")),
    ("removeitem_drive", re.compile(r"\bremove-item\b[^\n]{0,160}(?:-recurse)[^\n]{0,80}[\"']?[a-z]:[\\/](?:\s|[\"']|$)")),
    ("fork_bomb", re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:")),
    ("shutdown", re.compile(r"\b(?:shutdown|reboot|halt|poweroff)\b")),
    ("kill_all", re.compile(r"\bkill\s+-9\s+-1\b")),
    ("chmod_root", re.compile(r"\bchmod\s+-r\s+777\s+/(?:\s|$)")),
    ("overwrite_disk", re.compile(r">\s*/dev/(?:sd|nvme|hd)[a-z]")),
]

DANGEROUS: list[tuple[str, re.Pattern[str]]] = [
    ("recursive_delete", re.compile(r"\brm\s+-[a-zA-Z]*r")),
    ("windows_delete", re.compile(r"\b(?:del|erase)\b[^\n]{0,60}/[fsq]")),
    ("windows_rmdir", re.compile(r"\b(?:rd|rmdir)\b[^\n]{0,60}/s")),
    ("remove_item", re.compile(r"\bremove-item\b[^\n]{0,120}-recurse")),
    ("sudo", re.compile(r"\b(?:sudo|doas|runas)\b")),
    ("chmod_chown", re.compile(r"\b(?:chmod|chown|takeown|icacls)\b")),
    ("git_force_push", re.compile(r"\bgit\s+push\b[^\n]{0,80}(?:--force|-f)\b")),
    ("git_reset_hard", re.compile(r"\bgit\s+reset\s+--hard\b")),
    ("git_clean", re.compile(r"\bgit\s+clean\s+-[a-z]*[fdx]")),
    ("package_install", re.compile(r"\b(?:pip|pip3|npm|pnpm|yarn|cargo|go|apt|apt-get|brew|choco|winget)\s+(?:install|add|i)\b")),
    ("publish", re.compile(r"\b(?:npm|cargo)\s+publish\b")),
    ("download_exec", re.compile(r"\b(?:curl|wget|iwr|invoke-webrequest)\b")),
    ("remote_shell", re.compile(r"\b(?:ssh|scp|sftp|telnet|nc|ncat|netcat)\b")),
    ("eval_exec", re.compile(r"\b(?:iex|invoke-expression|eval|exec)\b")),
    ("registry_write", re.compile(r"\breg\s+(?:add|delete|import)\b")),
    ("service_change", re.compile(r"\b(?:sc\s+create|new-service|set-service|systemctl\s+(?:enable|disable|start|stop|restart))\b")),
    ("scheduled_task", re.compile(r"\b(?:schtasks|register-scheduledtask|at)\b[^\n]{0,60}(?:/create|register)")),
    ("firewall", re.compile(r"\bnetsh\s+advfirewall|\bset-netfirewallprofile\b")),
    ("env_secret", re.compile(r"\b(?:setx|export)\b[^\n]{0,40}(?:api|token|secret|key|password)", re.I)),
    ("inline_code_network", re.compile(r"\bpython\b[^\n]{0,200}(?:urllib|requests|socket)\b")),
    ("os_system", re.compile(r"\bos\.system\b|\bsubprocess\b|\bchild_process\b")),
    ("write_outside", re.compile(r"\b(?:copy|move|xcopy|robocopy)\b")),
    ("cert_install", re.compile(r"\bcertutil\b[^\n]{0,80}-addstore")),
    ("user_account", re.compile(r"\bnet\s+user\b|\bnew-localuser\b")),
]

SAFE_PREFIXES: tuple[str, ...] = (
    "ls",
    "dir",
    "pwd",
    "cd ",
    "cat ",
    "type ",
    "head ",
    "tail ",
    "wc ",
    "echo ",
    "git status",
    "git diff",
    "git log",
    "git show",
    "git branch",
    "python --version",
    "python -v",
    "python -m unittest",
    "python -m pytest",
    "python -m json.tool",
    "node --version",
    "npm --version",
    "pip list",
    "where ",
    "which ",
    "findstr ",
    "rg ",
    "grep ",
    "sort ",
    "uniq ",
    "date",
    "time",
    "whoami",
    "ver",
)


def normalize(command: str) -> str:
    return re.sub(r"\s+", " ", (command or "").strip().lower())


def check_hardline(command: str) -> str | None:
    """Return the matching hardline rule id, or None."""
    text = normalize(command)
    for rule_id, pattern in HARDLINE:
        if pattern.search(text):
            return rule_id
    return None


def check_dangerous(command: str) -> str | None:
    text = normalize(command)
    for rule_id, pattern in DANGEROUS:
        if pattern.search(text):
            return rule_id
    return None


def is_safe(command: str) -> bool:
    text = normalize(command)
    if not text:
        return True
    if text in {"ls", "dir", "pwd", "date", "time", "whoami", "ver"}:
        return True
    return any(text == prefix.strip() or text.startswith(prefix) for prefix in SAFE_PREFIXES)


def classify_command(command: str) -> Risk:
    """Risk of running ``command`` through the shell tool."""
    if check_hardline(command):
        return Risk.HIGH
    if check_dangerous(command):
        return Risk.HIGH
    if is_safe(command):
        return Risk.LOW
    return Risk.MEDIUM
