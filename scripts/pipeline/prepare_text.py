from __future__ import annotations

import argparse
import bz2
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

import mwparserfromhell

from scripts._lib.common import (
    ReservoirSampler,
    apply_ops,
    load_yaml,
    parse_csv_list,
    print_environment,
    seed_everything,
    split_sentences,
    words,
    write_json,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare ITDI train/dev/test into unified JSONL splits."
    )
    parser.add_argument("--itdi_dir", type=Path, required=True, help="Path to cloned ITDI_2022 repo.")
    parser.add_argument("--varieties", type=Path, required=True, help="YAML with ITDI variety codes.")
    parser.add_argument("--out_dir", type=Path, default=Path("data/processed"), help="Output dir.")
    parser.add_argument(
        "--wiki_dumps_dir",
        type=Path,
        default=None,
        help="Folder containing the ITDI wikipedia dumps (defaults to <itdi_dir>/wiki_dumps_01032022).",
    )
    parser.add_argument(
        "--extracted_dir",
        type=Path,
        default=Path("data/raw/wiki_extracted"),
        help="Cache directory for extracted Wikipedia plain-text lines (one file per variety).",
    )
    parser.add_argument(
        "--max_train_per_variety",
        type=int,
        default=50000,
        help="Max number of training sentences per variety (reservoir sampled).",
    )
    parser.add_argument(
        "--train_sampling",
        choices=["first", "reservoir"],
        default="first",
        help="How to select training sentences from Wikipedia dumps.",
    )
    parser.add_argument(
        "--max_pages_per_variety",
        type=int,
        default=0,
        help="Optional cap on Wikipedia pages parsed per variety (0 = no cap).",
    )
    parser.add_argument(
        "--dev_from_train_size",
        type=int,
        default=1000,
        help="How many training instances to move into dev for specified varieties.",
    )
    parser.add_argument(
        "--make_dev_from_train_for",
        type=str,
        default="",
        help="Comma-separated variety codes to create a dev slice from training (e.g., LLD,EML,NAP).",
    )
    parser.add_argument(
        "--min_chars",
        type=int,
        default=20,
        help="Minimum character length (after trimming) for training sentences.",
    )
    parser.add_argument(
        "--max_chars",
        type=int,
        default=300,
        help="Maximum character length (after trimming) for training sentences.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=13,
        help="Random seed for sampling/splitting.",
    )
    parser.add_argument(
        "--sentence_split",
        action="store_true",
        help="Further split extracted Wikipedia lines into sentences (simple heuristic).",
    )
    parser.add_argument(
        "--skip_train",
        action="store_true",
        help="Skip training extraction; only write dev/test JSONL.",
    )
    parser.add_argument(
        "--train_normalize_ops",
        type=str,
        default="",
        help="Optional comma-separated ops to normalize Wikipedia training text (same ops as perturbations.yaml).",
    )
    return parser.parse_args()


def load_itdi_labeled(path: Path, split: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("\t", maxsplit=1)
            if len(parts) != 2:
                raise ValueError(f"Bad line (expected LABEL\\tTEXT) at {path}:{line_number}")
            label = parts[0].strip()
            text = parts[1].strip()
            if not text:
                continue
            records.append(
                {
                    "text": text,
                    "label": label,
                    "split": split,
                    "source": f"itdi_{split}",
                }
            )
    return records


def find_dump_file(wiki_dumps_dir: Path, wiki_prefix: str) -> Optional[Path]:
    matches = sorted(wiki_dumps_dir.glob(f"{wiki_prefix}-*-pages-articles-multistream.xml.bz2"))
    if matches:
        return matches[0]
    matches = sorted(wiki_dumps_dir.glob(f"{wiki_prefix}*.bz2"))
    if matches:
        return matches[0]
    return None


def iter_wikitext_pages(dump_path: Path, *, max_pages: int = 0) -> Iterator[str]:
    with bz2.open(dump_path, "rb") as handle:
        context = ET.iterparse(handle, events=("start", "end"))

        root = None
        namespace = ""
        pages_seen = 0

        for event, elem in context:
            if root is None and event == "start":
                root = elem
                if root.tag.startswith("{") and "}" in root.tag:
                    namespace = root.tag.split("}", maxsplit=1)[0][1:]
                continue

            if event != "end":
                continue

            tag = elem.tag
            if namespace and tag == f"{{{namespace}}}page":
                # Only keep main-namespace pages.
                ns_el = elem.find(f"{{{namespace}}}ns")
                ns_text = ns_el.text.strip() if (ns_el is not None and ns_el.text) else "0"
                if ns_text != "0":
                    elem.clear()
                    continue

                text_el = elem.find(f".//{{{namespace}}}text")
                if text_el is not None and text_el.text:
                    yield text_el.text

                elem.clear()
                pages_seen += 1
                if max_pages and pages_seen >= max_pages:
                    return
            elif not namespace and tag == "page":
                ns_el = elem.find("ns")
                ns_text = ns_el.text.strip() if (ns_el is not None and ns_el.text) else "0"
                if ns_text != "0":
                    elem.clear()
                    continue
                text_el = elem.find(".//text")
                if text_el is not None and text_el.text:
                    yield text_el.text
                elem.clear()
                pages_seen += 1
                if max_pages and pages_seen >= max_pages:
                    return


def wikitext_to_plain(wikitext: str) -> str:
    wikitext_stripped = wikitext.lstrip()
    if wikitext_stripped.lower().startswith("#redirect"):
        return ""
    try:
        code = mwparserfromhell.parse(wikitext)
        return code.strip_code(normalize=True, collapse=True)
    except Exception:
        # Fallback: return raw text if parsing fails.
        return wikitext


def iter_plain_lines_from_dump(dump_path: Path, *, max_pages: int = 0) -> Iterator[str]:
    for wikitext in iter_wikitext_pages(dump_path, max_pages=max_pages):
        plain = wikitext_to_plain(wikitext)
        if not plain:
            continue
        for line in plain.splitlines():
            line = line.strip()
            if line:
                yield line


def iter_cached_lines(cache_path: Path) -> Iterator[str]:
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield line


def iter_lines_with_cache(dump_path: Path, cache_path: Path, *, max_pages: int = 0) -> Iterator[str]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8", newline="\n") as out:
        for line in iter_plain_lines_from_dump(dump_path, max_pages=max_pages):
            out.write(line + "\n")
            yield line


def collect_training_sentences(
    lines_iter: Iterable[str],
    *,
    max_sentences: int,
    sampling: str,
    min_chars: int,
    max_chars: int,
    seed: int,
    sentence_split: bool,
    normalize_ops: List[str],
) -> List[str]:
    seen: set[str] = set()
    sampler = ReservoirSampler(k=max_sentences, seed=seed) if sampling == "reservoir" else None
    first_items: List[str] = []

    for line in lines_iter:
        if normalize_ops:
            line = apply_ops(line, normalize_ops)
        candidates = split_sentences(line) if sentence_split else [line]
        for sent in candidates:
            sent = sent.strip()
            if len(sent) < min_chars or len(sent) > max_chars:
                continue
            if len(words(sent)) < 3:
                continue
            if sent in seen:
                continue
            seen.add(sent)
            if sampling == "reservoir":
                sampler.add(sent)
            else:
                first_items.append(sent)
                if len(first_items) >= max_sentences:
                    return first_items

    return sampler.items if sampler is not None else first_items


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    env = print_environment("prepare_text")

    itdi_dir: Path = args.itdi_dir
    task_dir = itdi_dir / "task"
    wiki_dumps_dir = args.wiki_dumps_dir or (itdi_dir / "wiki_dumps_01032022")
    extracted_root: Path = args.extracted_dir

    if not task_dir.exists():
        raise SystemExit(f"Missing ITDI task directory: {task_dir}")

    varieties_cfg = load_yaml(args.varieties)
    varieties = varieties_cfg.get("varieties", [])
    if not isinstance(varieties, list) or not varieties:
        raise SystemExit(f"Invalid varieties YAML: {args.varieties}")

    dev_records = load_itdi_labeled(task_dir / "dev.txt", split="dev")
    test_records = load_itdi_labeled(task_dir / "test_gold_standard.txt", split="test")

    train_records: List[Dict[str, Any]] = []
    if not args.skip_train:
        if not wiki_dumps_dir.exists():
            raise SystemExit(f"Missing Wikipedia dumps dir: {wiki_dumps_dir}")

        normalize_ops = parse_csv_list(args.train_normalize_ops) if args.train_normalize_ops else []
        for variety in varieties:
            code = str(variety.get("code", "")).strip()
            if not code:
                continue
            code_upper = code.upper()
            wiki_prefix = str(variety.get("wiki", "")).strip() or f"{code.lower()}wiki"
            dump_path = find_dump_file(wiki_dumps_dir, wiki_prefix)
            if dump_path is None:
                print(f"[prepare_text] WARNING: dump not found for {code_upper} (prefix {wiki_prefix})")
                continue

            cache_path = extracted_root / f"{code.lower()}_lines.txt"
            if cache_path.exists() and cache_path.stat().st_size > 0:
                print(f"[prepare_text] Using cached lines: {cache_path.name}")
                lines_iter: Iterable[str] = iter_cached_lines(cache_path)
            else:
                print(f"[prepare_text] Extracting lines from dump: {dump_path.name}")
                lines_iter = iter_lines_with_cache(
                    dump_path,
                    cache_path,
                    max_pages=args.max_pages_per_variety,
                )

            print(f"[prepare_text] Sampling training sentences: {code_upper}")
            sentences = collect_training_sentences(
                lines_iter,
                max_sentences=args.max_train_per_variety,
                sampling=args.train_sampling,
                min_chars=args.min_chars,
                max_chars=args.max_chars,
                seed=args.seed,
                sentence_split=args.sentence_split,
                normalize_ops=normalize_ops,
            )
            train_records.extend(
                {
                    "text": sent,
                    "label": code_upper,
                    "split": "train",
                    "source": "itdi_wikipedia",
                }
                for sent in sentences
            )

    make_dev_for = {x.upper() for x in parse_csv_list(args.make_dev_from_train_for)}
    if make_dev_for:
        rng = random.Random(args.seed)
        reserved_texts = {r["text"] for r in (dev_records + test_records) if str(r.get("text", "")).strip()}
        train_by_label: Dict[str, List[Dict[str, Any]]] = {}
        for rec in train_records:
            train_by_label.setdefault(rec["label"], []).append(rec)

        moved: List[Dict[str, Any]] = []
        for label in sorted(make_dev_for):
            pool = [r for r in train_by_label.get(label, []) if r.get("text") not in reserved_texts]
            if not pool:
                continue
            rng.shuffle(pool)
            take = min(args.dev_from_train_size, len(pool))
            for rec in pool[:take]:
                moved.append({**rec, "split": "dev", "source": "train_holdout"})
                reserved_texts.add(rec.get("text", ""))
            train_by_label[label] = pool[take:]

        train_records = [rec for label_pool in train_by_label.values() for rec in label_pool]
        dev_records.extend(moved)

    all_records: List[Dict[str, Any]] = []
    for idx, rec in enumerate(train_records + dev_records + test_records, start=1):
        all_records.append({"id": idx, **rec})

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl((r for r in all_records if r["split"] == "train"), out_dir / "train.jsonl")
    write_jsonl((r for r in all_records if r["split"] == "dev"), out_dir / "dev.jsonl")
    write_jsonl((r for r in all_records if r["split"] == "test"), out_dir / "test.jsonl")
    write_jsonl(all_records, out_dir / "all.jsonl")

    stats = {
        "train": len([r for r in all_records if r["split"] == "train"]),
        "dev": len([r for r in all_records if r["split"] == "dev"]),
        "test": len([r for r in all_records if r["split"] == "test"]),
        "total": len(all_records),
    }
    write_json(out_dir / "stats.json", stats)
    write_json(
        out_dir / "run_config.json",
        {
            "command": "prepare_text.py",
            "args": vars(args),
            "environment": env,
            "stats": stats,
        },
    )

    print("[prepare_text] Done.")
    print(f"  Wrote: {out_dir / 'train.jsonl'}")
    print(f"  Wrote: {out_dir / 'dev.jsonl'}")
    print(f"  Wrote: {out_dir / 'test.jsonl'}")
    print(f"  Wrote: {out_dir / 'all.jsonl'}")


if __name__ == "__main__":
    main()
