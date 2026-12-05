"""Risk levels shared by tools and the governance layer."""

from __future__ import annotations

from enum import IntEnum


class Risk(IntEnum):
    LOW = 0
    MEDIUM = 1
    HIGH = 2

    @property
    def label(self) -> str:
        return {0: "low", 1: "medium", 2: "high"}[int(self)]

    @classmethod
    def parse(cls, value: "Risk | str | int") -> "Risk":
        if isinstance(value, Risk):
            return value
        if isinstance(value, int):
            return cls(value)
        lowered = str(value).strip().lower()
        for member in cls:
            if member.label == lowered:
                return member
        raise ValueError(f"unknown risk level {value!r}")
