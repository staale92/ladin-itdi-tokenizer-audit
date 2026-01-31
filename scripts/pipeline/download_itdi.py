from __future__ import annotations

import argparse
from pathlib import Path

from scripts._lib.common import command_exists, run_checked


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download ITDI (VarDial 2022) materials.")
    parser.add_argument(
        "--repo_url",
        default="https://github.com/noe-eva/ITDI_2022",
        help="Git repo URL for ITDI.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("data/raw/itdi"),
        help="Destination folder for the cloned repo.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="If the repo already exists, run 'git pull'.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional git revision (tag/commit) to checkout after cloning.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    if not command_exists("git"):
        raise SystemExit("git not found in PATH; install git or download the repo manually.")

    if out_dir.exists() and any(out_dir.iterdir()):
        if args.update:
            print(f"[download_itdi] Repo exists; updating: {out_dir}")
            run_checked(["git", "pull"], cwd=out_dir)
        else:
            print(f"[download_itdi] Repo exists; skipping clone: {out_dir}")
    else:
        print(f"[download_itdi] Cloning {args.repo_url} -> {out_dir}")
        run_checked(["git", "clone", "--depth", "1", args.repo_url, str(out_dir)])

    if args.revision:
        print(f"[download_itdi] Checking out revision: {args.revision}")
        run_checked(["git", "fetch", "--depth", "1", "origin", args.revision], cwd=out_dir)
        run_checked(["git", "checkout", args.revision], cwd=out_dir)

    task_dir = out_dir / "task"
    if not task_dir.exists():
        raise SystemExit(f"Unexpected repo layout: missing {task_dir}")

    print("[download_itdi] Done.")
    print(f"  ITDI dir: {out_dir}")
    print(f"  Dev file: {task_dir / 'dev.txt'}")
    print(f"  Test file: {task_dir / 'test_gold_standard.txt'}")


if __name__ == "__main__":
    main()
