#!/usr/bin/env python3
"""Download the pinned upstream implementations used by the model adapters."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "external"


@dataclass(frozen=True)
class Repository:
    name: str
    url: str
    commit: str
    required_paths: tuple[str, ...]


REPOSITORIES = (
    Repository(
        "anhp-andtt",
        "https://github.com/yangalan123/anhp-andtt.git",
        "78f754fde61547b84a0749fd7e7e020e7cd6b4d8",
        ("anhp/model/xfmr_nhp_fast.py", "thp/thp_testing/model/xfmr_nhp_fast.py"),
    ),
    Repository(
        "FiD",
        "https://github.com/facebookresearch/FiD.git",
        "fe769f30e3714e22476910ee39ea0054dd7921de",
        ("src/model.py",),
    ),
    Repository(
        "xERTE",
        "https://github.com/TemporalKGTeam/xERTE.git",
        "d7a55d1c692cc97cdff8dde131093217dc6ea082",
        ("tKGR/model.py", "tKGR/segment.py"),
    ),
    Repository(
        "RE-Net",
        "https://github.com/INK-USC/RE-Net.git",
        "a0e5f4732c5bb20d939f0f69e34fb9cf156ac1b2",
        ("model.py",),
    ),
    Repository(
        "neural_stpp",
        "https://github.com/facebookresearch/neural_stpp.git",
        "5029fa0670907632b1b2ac9e659c3184fd8ea2f8",
        ("models/spatial/attncnf.py",),
    ),
    Repository(
        "DeepSTPP",
        "https://github.com/Rose-STL-Lab/DeepSTPP.git",
        "0e4c2542b64a3f20e129d433da30ae9621de887b",
        ("src/model.py",),
    ),
)


def git(*args: str, cwd: Path | None = None, capture: bool = False) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    return completed.stdout.strip() if capture else ""


def verify(repository: Repository) -> list[str]:
    target = EXTERNAL / repository.name
    problems: list[str] = []
    if not (target / ".git").is_dir():
        return [f"missing checkout: {target}"]

    try:
        origin = git("remote", "get-url", "origin", cwd=target, capture=True)
        head = git("rev-parse", "HEAD", cwd=target, capture=True)
    except subprocess.CalledProcessError as error:
        return [f"invalid git checkout: {target} ({error})"]

    if origin.removesuffix(".git") != repository.url.removesuffix(".git"):
        problems.append(f"origin mismatch: expected {repository.url}, found {origin}")
    if head != repository.commit:
        problems.append(f"commit mismatch: expected {repository.commit}, found {head}")
    for relative in repository.required_paths:
        if not (target / relative).is_file():
            problems.append(f"required file missing: {target / relative}")
    return problems


def clone(repository: Repository) -> None:
    target = EXTERNAL / repository.name
    print(f"[clone] {repository.name} @ {repository.commit[:12]}")
    git("clone", "--filter=blob:none", "--no-checkout", repository.url, str(target))
    git("fetch", "--depth", "1", "origin", repository.commit, cwd=target)
    git("checkout", "--detach", repository.commit, cwd=target)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Install or verify pinned external reference-model repositories."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify all checkouts without downloading missing repositories",
    )
    args = parser.parse_args()

    EXTERNAL.mkdir(parents=True, exist_ok=True)
    failed = False
    for repository in REPOSITORIES:
        target = EXTERNAL / repository.name
        if not target.exists() and not args.check:
            try:
                clone(repository)
            except subprocess.CalledProcessError as error:
                print(f"[error] failed to clone {repository.name}: {error}", file=sys.stderr)
                failed = True
                continue

        problems = verify(repository)
        if problems:
            failed = True
            print(f"[error] {repository.name}", file=sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
        else:
            print(f"[ok]    {repository.name}")

    if failed:
        print(
            "External setup is incomplete. Existing mismatched directories are never "
            "overwritten; move them aside and rerun this command.",
            file=sys.stderr,
        )
        return 1
    print(f"All pinned reference repositories are ready under {EXTERNAL}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
