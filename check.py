"""
check.py — Cross-platform lint, format-check, and test runner.

Works on Windows, macOS, and Linux — no Make or shell scripting required.

Usage
-----
Check only (no file changes):
    python check.py

Auto-fix formatting and safe lint issues, then run tests:
    python check.py --fix
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def _run(cmd: list[str], label: str) -> None:
    """Run a command and exit immediately on failure."""
    width = 60
    print(f"\n{'-' * width}", flush=True)
    print(f"  {label}", flush=True)
    print(f"{'-' * width}", flush=True)
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n  FAILED: {label}", flush=True)
        sys.exit(result.returncode)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Lint, format-check, and test the pipeline.",
    )
    ap.add_argument(
        "--fix",
        action="store_true",
        help="apply ruff formatting and safe lint auto-fixes before checking",
    )
    args = ap.parse_args()

    if args.fix:
        _run(["ruff", "format", "."], "ruff format  (applying)")
        _run(["ruff", "check", "--fix", "."], "ruff check --fix  (applying safe fixes)")
    else:
        _run(["ruff", "format", "--check", "."], "ruff format --check")
        _run(["ruff", "check", "."], "ruff check")

    _run(["pytest", "tests/"], "pytest")

    width = 60
    print(f"\n{'=' * width}", flush=True)
    print("  ALL CHECKS PASSED", flush=True)
    print(f"{'=' * width}\n", flush=True)


if __name__ == "__main__":
    main()
