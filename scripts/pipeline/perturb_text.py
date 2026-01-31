from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

from scripts._lib.common import apply_ops, iter_jsonl, load_yaml, print_environment, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create perturbed versions of JSONL texts.")
    parser.add_argument("--data", type=Path, required=True, help="Input JSONL.")
    parser.add_argument("--perturbations", type=Path, required=True, help="YAML with perturbations.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL with perturbations.")
    parser.add_argument(
        "--keep_original",
        action="store_true",
        help="Keep the original examples (as perturbation=original) in the output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = print_environment("perturb_text")
    cfg = load_yaml(args.perturbations)
    perturbations = cfg.get("perturbations", [])
    if not isinstance(perturbations, list) or not perturbations:
        raise SystemExit(f"Invalid perturbations YAML: {args.perturbations}")

    originals = list(iter_jsonl(args.data))

    out: List[Dict[str, Any]] = []
    for rec in originals:
        base_text = str(rec.get("text", ""))
        base_id = rec.get("id", None)
        for p in perturbations:
            name = str(p.get("name", "")).strip()
            ops = p.get("ops", [])
            if not name or not isinstance(ops, list):
                continue
            if name == "original" and not args.keep_original:
                continue
            perturbed = apply_ops(base_text, ops) if ops else base_text
            out.append(
                {
                    **rec,
                    "text": perturbed,
                    "perturbation": name,
                    "source_id": base_id,
                }
            )

    write_jsonl(out, args.out)
    write_json(
        args.out.with_suffix(".run_config.json"),
        {
            "command": "perturb_text.py",
            "args": vars(args),
            "environment": env,
        },
    )
    print("[perturb_text] Done.")
    print(f"  Wrote: {args.out}")
    print(f"  Examples: {len(out)} ({len(originals)} originals x {len(perturbations)} perturbations)")


if __name__ == "__main__":
    main()
