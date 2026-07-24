#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URLS = {
    "wikipedia": "https://snap.stanford.edu/jodie/wikipedia.csv",
    "mooc": "https://snap.stanford.edu/jodie/mooc.csv",
    "lastfm": "https://snap.stanford.edu/jodie/lastfm.csv",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CTDG datasets used by the statistic-recovery experiments.")
    parser.add_argument("--dataset", default="all", help="wikipedia, mooc, lastfm, comma list, or all")
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--processed-root", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--materialize", action="store_true")
    args = parser.parse_args()
    names = list(URLS) if args.dataset == "all" else [name.strip() for name in args.dataset.split(",")]
    unknown = set(names) - set(URLS)
    if unknown: raise SystemExit(f"unknown datasets: {', '.join(sorted(unknown))}")
    for name in names:
        raw_dir = args.raw_root / "ctdg" / name; raw_dir.mkdir(parents=True, exist_ok=True); target = raw_dir / f"{name}.csv"
        if not target.exists(): urllib.request.urlretrieve(URLS[name], target)
        if args.materialize:
            subprocess.run([sys.executable, "-m", "etl.materialize.ctdg", "--dataset", name, "--raw-root", str(args.raw_root), "--processed-root", str(args.processed_root)], check=True)


if __name__ == "__main__": main()
