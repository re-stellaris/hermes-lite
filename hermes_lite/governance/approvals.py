"""Approval gate.

Mode matrix (``mode`` is frozen at process start; see config.py):

| mode        | low | medium | high |
|-------------|-----|--------|------|
| in_loop     | ok  | ask    | ask  |
| on_loop     | ok  | ok     | ask  |
| yolo        | ok  | ok     | ok   |
| unattended  | ok  | deny   | deny |

Hardline commands are denied in **every** mode, including yolo. That is the
whole point of having a hardline list.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Protocol

from ..risk import Risk
from .dangerous import check_hardline


class Decision(str, Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class ApprovalRequest:
    tool: str
    risk: Risk
    summary: str
    reason: str = ""
    channel: str = "cli"
    timeout_s: float = 300.0


class Approver(Protocol):
    def __call__(self, request: ApprovalRequest) -> bool | None: ...


@dataclass
class GateResult:
    decision: Decision
    risk: Risk
    reason: str = ""
    hardline_rule: str | None = None
    approved_by: str = ""

    @property
    def allowed(self) -> bool:
        return self.decision is Decision.ALLOW

    @property
    def needs_human(self) -> bool:
        return self.decision is Decision.ASK


class ApprovalGate:
    def __init__(
        self,
        mode: str,
        *,
        approver: Approver | None = None,
        timeout_s: float = 300.0,
        channel: str = "cli",
    ):
        if mode not in {"in_loop", "on_loop", "yolo", "unattended"}:
            raise ValueError(f"unknown approval mode {mode!r}")
        self.mode = mode
        self.approver = approver
        self.timeout_s = timeout_s
        self.channel = channel

    # -- policy ----------------------------------------------------------
    def evaluate(
        self,
        tool: str,
        risk: Risk,
        *,
        command: str | None = None,
        summary: str = "",
        reason: str = "",
    ) -> GateResult:
        if command:
            hardline = check_hardline(command)
            if hardline:
                return GateResult(Decision.DENY, Risk.HIGH, f"hardline blocked: {hardline}", hardline_rule=hardline)

        if self.mode == "yolo":
            return GateResult(Decision.ALLOW, risk, "yolo")
        if self.mode == "in_loop":
            if risk <= Risk.LOW:
                return GateResult(Decision.ALLOW, risk, "low risk")
            return GateResult(Decision.ASK, risk, f"{risk.label} risk requires approval")
        if self.mode == "on_loop":
            if risk <= Risk.MEDIUM:
                return GateResult(Decision.ALLOW, risk, f"{risk.label} risk auto-approved")
            return GateResult(Decision.ASK, risk, "high risk requires approval")
        # unattended: anything that would need a human is denied outright.
        if risk <= Risk.LOW:
            return GateResult(Decision.ALLOW, risk, "low risk")
        return GateResult(Decision.DENY, risk, "unattended channel denies approval-required calls")

    # -- execution -------------------------------------------------------
    def request(self, request: ApprovalRequest) -> tuple[bool, str]:
        """Ask the human; fail closed on timeout, exception, or no approver."""
        if self.approver is None:
            return False, "no approver available"
        answered: dict[str, bool | None] = {"value": None}

        def run() -> None:
            try:
                answered["value"] = self.approver(request)
            except Exception:  # noqa: BLE001 - approver failure must not break the loop
                answered["value"] = None

        thread = threading.Thread(target=run, name="approval", daemon=True)
        thread.start()
        thread.join(timeout=max(0.01, request.timeout_s or self.timeout_s))
        if thread.is_alive() or answered["value"] is None:
            return False, "approval timed out or unavailable"
        if answered["value"]:
            return True, "approved by user"
        return False, "denied by user"
