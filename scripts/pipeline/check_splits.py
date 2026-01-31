from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from scripts._lib.common import iter_jsonl, load_yaml, print_environment, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sanity-check train/dev/test JSONL splits and (optionally) verify ITDI dev/test counts."
    )
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument(
        "--expected_table",
        type=Path,
        default=None,
        help="YAML containing expected ITDI dev/test counts (official, non-empty).",
    )
    parser.add_argument(
        "--require_expected_match",
        action="store_true",
        help="Fail if expected counts do not match.",
    )
    parser.add_argument("--out_json", type=Path, default=None, help="Optional JSON output with the summary.")
    return parser.parse_args()


def _read_split(path: Path) -> List[Dict[str, Any]]:
    rows = list(iter_jsonl(path))
    # Ensure empties are dropped
    nonempty = [r for r in rows if str(r.get("text", "")).strip()]
    return nonempty


def _summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_label = Counter(str(r.get("label", "")).strip() for r in rows if str(r.get("label", "")).strip())
    by_source = Counter(str(r.get("source", "")).strip() for r in rows if str(r.get("source", "")).strip())
    labels = sorted(by_label.keys())
    return {
        "n": len(rows),
        "labels": labels,
        "by_label": dict(sorted(by_label.items())),
        "by_source": dict(sorted(by_source.items())),
    }


def _official_subset(rows: List[Dict[str, Any]], split: str) -> List[Dict[str, Any]]:
    # Our pipeline tags official ITDI rows with source=itdi_dev / itdi_test.
    expected_source = f"itdi_{split}"
    tagged = [r for r in rows if str(r.get("source", "")).strip() == expected_source]
    return tagged if tagged else rows


def _compare_expected(
    *,
    split: str,
    rows: List[Dict[str, Any]],
    expected: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    ok = True
    messages: List[str] = []

    exp_total = int(expected.get("total", 0))
    exp_by_label = expected.get("by_label", {})
    if not isinstance(exp_by_label, dict):
        raise ValueError("expected.by_label must be a mapping")

    actual_by_label = Counter(str(r.get("label", "")).strip() for r in rows if str(r.get("label", "")).strip())

    if len(rows) != exp_total:
        ok = False
        messages.append(f"{split}: total mismatch (actual {len(rows)} vs expected {exp_total})")

    for label, exp_count in sorted(exp_by_label.items()):
        act = int(actual_by_label.get(label, 0))
        exp = int(exp_count)
        if act != exp:
            ok = False
            messages.append(f"{split}: {label} mismatch (actual {act} vs expected {exp})")

    extra_labels = sorted(set(actual_by_label.keys()) - set(exp_by_label.keys()))
    missing_labels = sorted(set(exp_by_label.keys()) - set(actual_by_label.keys()))
    if extra_labels:
        ok = False
        messages.append(f"{split}: unexpected labels present: {', '.join(extra_labels)}")
    if missing_labels:
        ok = False
        messages.append(f"{split}: expected labels missing: {', '.join(missing_labels)}")

    return ok, messages


def main() -> None:
    args = parse_args()
    env = print_environment("check_splits")

    train_rows = _read_split(args.train)
    dev_rows = _read_split(args.dev)
    test_rows = _read_split(args.test)

    train_summary = _summarize(train_rows)
    dev_summary = _summarize(dev_rows)
    test_summary = _summarize(test_rows)

    print("[check_splits] Split sizes (non-empty)")
    print(f"  train: {train_summary['n']}")
    print(f"  dev:   {dev_summary['n']}")
    print(f"  test:  {test_summary['n']}")
    print()

    print("[check_splits] Labels present")
    print(f"  train: {', '.join(train_summary['labels'])}")
    print(f"  dev:   {', '.join(dev_summary['labels'])}")
    print(f"  test:  {', '.join(test_summary['labels'])}")
    print()

    missing_dev = sorted(set(train_summary["labels"]) - set(dev_summary["labels"]))
    missing_test = sorted(set(train_summary["labels"]) - set(test_summary["labels"]))
    print("[check_splits] Labels missing (relative to train)")
    print(f"  dev missing:  {', '.join(missing_dev) if missing_dev else '(none)'}")
    print(f"  test missing: {', '.join(missing_test) if missing_test else '(none)'}")
    print()

    def _print_counts(name: str, summary: Dict[str, Any]) -> None:
        print(f"[check_splits] Per-label counts: {name}")
        for label, count in summary["by_label"].items():
            print(f"  {label}: {count}")
        print()
        if summary["by_source"]:
            print(f"[check_splits] By-source counts: {name}")
            for src, count in summary["by_source"].items():
                print(f"  {src}: {count}")
            print()

    _print_counts("train", train_summary)
    _print_counts("dev", dev_summary)
    _print_counts("test", test_summary)

    if args.expected_table:
        cfg = load_yaml(args.expected_table)
        expected_root = cfg.get("expected", cfg)
        if not isinstance(expected_root, dict):
            raise SystemExit(f"Invalid expected counts YAML: {args.expected_table}")

        dev_official = _official_subset(dev_rows, "dev")
        test_official = _official_subset(test_rows, "test")

        dev_expected = expected_root.get("dev", {})
        test_expected = expected_root.get("test", {})
        if not isinstance(dev_expected, dict) or not isinstance(test_expected, dict):
            raise SystemExit(f"Invalid expected counts YAML: {args.expected_table}")

        print("[check_splits] Verifying ITDI official dev/test counts (non-empty)")
        ok_dev, dev_msgs = _compare_expected(split="dev", rows=dev_official, expected=dev_expected)
        ok_test, test_msgs = _compare_expected(split="test", rows=test_official, expected=test_expected)

        for msg in dev_msgs + test_msgs:
            print(f"  ERROR: {msg}")
        if ok_dev and ok_test:
            print("  OK: dev/test match expected counts")

        if args.require_expected_match and not (ok_dev and ok_test):
            raise SystemExit(2)

    if args.out_json:
        summary = {
            "environment": env,
            "train": train_summary,
            "dev": dev_summary,
            "test": test_summary,
        }
        write_json(args.out_json, summary)


if __name__ == "__main__":
    main()
