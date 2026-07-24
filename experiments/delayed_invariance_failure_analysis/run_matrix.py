#!/usr/bin/env python3
"""Reproduce the validated main matrix and its failure-boundary report."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "experiments/normalization_completion/outputs/corrected"


def main() -> None:
    subprocess.run(
        [sys.executable, str(HERE / "audit_history_routing.py")],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "experiments/normalization_completion/run_delayed_invariance.py"),
            "--output-root",
            str(OUTPUT),
            "--resume",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "experiments/normalization_completion/analyze_invariance_curriculum.py"),
            "--output-dir",
            str(OUTPUT),
        ],
        check=True,
    )
    subprocess.run([sys.executable, str(HERE / "analyze.py")], check=True)


if __name__ == "__main__":
    main()
