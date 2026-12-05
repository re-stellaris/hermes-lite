"""One-command verification: tests + offline demos + environment check.

    python scripts/verify.py

Cross-platform and unaffected by PowerShell execution policy.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(label: str, argv: list[str]) -> None:
    print(f"\n== {label} ==", flush=True)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run(argv, cwd=str(ROOT), env=env)
    if completed.returncode != 0:
        raise SystemExit(f"{label} failed with exit code {completed.returncode}")


def main() -> int:
    run("tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-q"])
    run("demo: loop", [sys.executable, "examples/demo.py"])
    run("demo: goal", [sys.executable, "examples/demo.py", "--goal"])
    run("doctor", [sys.executable, "-m", "hermes_lite", "doctor"])
    print("\nOK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
