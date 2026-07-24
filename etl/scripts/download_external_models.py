#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXTERNAL_ROOT = REPO_ROOT / "external"


@dataclass(frozen=True)
class ModelRepo:
    domain: str
    models: tuple[str, ...]
    url: str
    name: str
    note: str = ""
    pip: tuple[str, ...] = ()


MODEL_REPOS: tuple[ModelRepo, ...] = (
    ModelRepo(
        "ctdg",
        ("CRAFT", "CRAFT-R"),
        "https://github.com/luyi256/CRAFT.git",
        "CRAFT",
        "Official implementation accompanying Future Link Prediction Without Memory or Aggregation.",
    ),
    ModelRepo(
        "ctdg",
        ("TGAT", "DyGFormer", "GraphMixer"),
        "https://github.com/yule-BUAA/DyGLib.git",
        "DyGLib",
        "Unified dynamic graph library used as reference implementations.",
    ),
)


def run(cmd: list[str], *, dry_run: bool = False) -> None:
    print("+", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def clone_or_pull(repo: ModelRepo, root: Path, *, dry_run: bool) -> Path:
    target = root / repo.name
    if target.exists():
        run(["git", "-C", str(target), "pull", "--ff-only"], dry_run=dry_run)
    else:
        run(["git", "clone", "--depth", "1", repo.url, str(target)], dry_run=dry_run)
    return target


def selected_repos(args: argparse.Namespace) -> list[ModelRepo]:
    repos = list(MODEL_REPOS)
    if args.domain != "all":
        repos = [repo for repo in repos if repo.domain == args.domain]
    if args.model != "all":
        wanted = {name.strip().lower() for name in args.model.split(",")}
        repos = [
            repo
            for repo in repos
            if repo.name.lower() in wanted or any(model.lower() in wanted for model in repo.models)
        ]
    return repos


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clone external temporal-graph model repositories.")
    parser.add_argument("--domain", default="all", choices=["all", "ctdg"])
    parser.add_argument("--model", default="all", help="Model/repo name, comma list, or all.")
    parser.add_argument("--external-root", type=Path, default=DEFAULT_EXTERNAL_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repos = selected_repos(args)
    if not repos:
        raise SystemExit("No matching model repositories.")
    args.external_root.mkdir(parents=True, exist_ok=True)
    manifest = []
    for repo in repos:
        print(f"\n== {repo.domain}: {', '.join(repo.models)} ==")
        if repo.note:
            print(f"note: {repo.note}")
        target = clone_or_pull(repo, args.external_root, dry_run=args.dry_run)
        manifest.append({**asdict(repo), "path": str(target)})
    if not args.dry_run:
        (args.external_root / "model_repos.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        deps = sorted({dep for repo in repos for dep in repo.pip})
        (args.external_root / "model_requirements.txt").write_text("\n".join(deps) + ("\n" if deps else ""), encoding="utf-8")


if __name__ == "__main__":
    main()
