from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Merge score CSVs + predictions from multiple runs.")
    p.add_argument("--base_dir", type=Path, required=True, help="Base dir (e.g., outputs/scores).")
    p.add_argument("--add_dir", type=Path, required=True, help="Additional dir (e.g., outputs/scores_encoder).")
    p.add_argument("--dedupe", action="store_true", help="De-duplicate rows (recommended).")
    return p.parse_args()


def _read_csv(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Missing header in {path}")
        return list(reader.fieldnames), list(reader)


def _write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def merge_results(base: Path, add: Path, *, dedupe: bool) -> int:
    base_fields, base_rows = _read_csv(base)
    add_fields, add_rows = _read_csv(add)
    if base_fields != add_fields:
        raise ValueError(f"Header mismatch: {base} vs {add}")

    if not dedupe:
        merged = base_rows + add_rows
        _write_csv(base, base_fields, merged)
        return len(add_rows)

    key = lambda r: (r.get("run_id", ""), r.get("dataset", ""))
    seen = {key(r) for r in base_rows}
    to_add = [r for r in add_rows if key(r) not in seen]
    merged = base_rows + to_add
    _write_csv(base, base_fields, merged)
    return len(to_add)


def merge_per_label(base: Path, add: Path, *, dedupe: bool) -> int:
    base_fields, base_rows = _read_csv(base)
    add_fields, add_rows = _read_csv(add)
    if base_fields != add_fields:
        raise ValueError(f"Header mismatch: {base} vs {add}")

    if not dedupe:
        merged = base_rows + add_rows
        _write_csv(base, base_fields, merged)
        return len(add_rows)

    key = lambda r: (r.get("run_id", ""), r.get("dataset", ""), r.get("label", ""))
    seen = {key(r) for r in base_rows}
    to_add = [r for r in add_rows if key(r) not in seen]
    merged = base_rows + to_add
    _write_csv(base, base_fields, merged)
    return len(to_add)


def copy_predictions(base_dir: Path, add_dir: Path) -> int:
    src = add_dir / "predictions"
    if not src.exists():
        return 0
    dst = base_dir / "predictions"
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src.glob("*.csv")):
        shutil.copy2(p, dst / p.name)
        n += 1
    return n


def main() -> None:
    args = parse_args()
    base_dir: Path = args.base_dir
    add_dir: Path = args.add_dir

    n1 = merge_results(base_dir / "results.csv", add_dir / "results.csv", dedupe=args.dedupe)
    n2 = merge_per_label(base_dir / "per_label.csv", add_dir / "per_label.csv", dedupe=args.dedupe)
    n3 = copy_predictions(base_dir, add_dir)

    print("[merge_scores] Done.")
    print(f"  Added results rows:   {n1}")
    print(f"  Added per-label rows: {n2}")
    print(f"  Copied predictions:   {n3}")


if __name__ == "__main__":
    main()

