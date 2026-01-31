from __future__ import annotations

"""
Tokenization diagnostics for ITDI varieties.

Counting conventions:
- We exclude model special tokens (encode(..., add_special_tokens=False)).
- "Words" are counted via a Unicode-aware regex (see scripts/_lib/common.py: WORD_RE).
- Characters are counted as non-whitespace Unicode codepoints.
- Bytes are counted as UTF-8 bytes excluding whitespace.

Retention/continuation diagnostics:
- Word split rate (WSR): fraction of word tokens split into >=2 subtokens.
- Continued-token rate (CTR): fraction of tokens that are continuations under tokenizer boundary markers.
"""

import argparse
import csv
from dataclasses import dataclass
from dataclasses import field
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from collections import Counter
from tqdm import tqdm
from transformers import AutoTokenizer

from scripts._lib.common import (
    apply_ops,
    print_environment,
    iter_jsonl,
    load_yaml,
    nonspace_char_count,
    parse_csv_list,
    ReservoirSampler,
    token_visible_length,
    write_json,
    words,
)


WHITESPACE_BYTE_TOKENS = {"<0x09>", "<0x0A>", "<0x0D>", "<0x20>"}
WORD_OPS = {"lowercase", "strip_diacritics", "apostrophe_normalize"}
DEFAULT_TYPERET_K: Tuple[int, ...] = (500, 1000)


def stable_bucket_seed(seed: int, split: str, label: str) -> int:
    payload = f"{seed}:{split}:{label}".encode("utf-8")
    return int(zlib.crc32(payload) & 0xFFFFFFFF)


def nonspace_utf8_bytes(text: str) -> int:
    return sum(len(ch.encode("utf-8")) for ch in text if not ch.isspace())


def word_ops_for(ops: List[str]) -> List[str]:
    # Only ops that preserve word boundaries for word-level retention measures.
    return [op for op in ops if op in WORD_OPS]


def word_subtoken_count(
    tokenizer: Any,
    word: str,
    *,
    cache: Dict[str, Tuple[int, bool]],
    unk_token: Optional[str],
) -> Tuple[int, bool]:
    if word in cache:
        return cache[word]
    # Add a leading space to approximate mid-sentence tokenization for GPT2/SP tokenizers.
    tokens = tokenizer.tokenize(" " + word)
    # Some tokenizers may emit a standalone whitespace token or a standalone boundary marker for the
    # leading space; drop such prefixes so subtoken counts reflect the word itself.
    while tokens and (
        tokens[0] in WHITESPACE_BYTE_TOKENS
        or str(tokens[0]).isspace()
        or token_visible_length(str(tokens[0])) == 0
    ):
        tokens = tokens[1:]
    is_unk = bool(unk_token and any(t == unk_token for t in tokens))
    n = len(tokens)
    cache[word] = (n, is_unk)
    return n, is_unk


@dataclass
class Agg:
    type_ret_k: Tuple[int, ...] = DEFAULT_TYPERET_K
    n_sentences: int = 0
    total_words_orig: int = 0
    total_words_norm: int = 0
    total_chars_orig: int = 0
    total_chars_norm: int = 0
    total_bytes_orig: int = 0
    total_bytes_norm: int = 0
    total_tokens: int = 0
    total_token_visible_chars: int = 0
    single_char_tokens: int = 0
    split_words: int = 0
    total_words_for_split_rate: int = 0
    continued_tokens: int = 0
    total_word_subtokens_for_ctr: int = 0
    unk_word_tokens: int = 0
    word_type_counts: Counter[str] = field(default_factory=Counter)
    word_types_single_token: set[str] = field(default_factory=set)
    word_types_unk: set[str] = field(default_factory=set)
    sent_token_lengths: List[int] = field(default_factory=list)
    over_128: int = 0
    over_256: int = 0
    over_512: int = 0

    def add(
        self,
        *,
        word_count_orig: int,
        word_count_norm: int,
        char_count_orig: int,
        char_count_norm: int,
        byte_count_orig: int,
        byte_count_norm: int,
        tokens: List[str],
        split_words: int,
        total_words_for_split_rate: int,
        continued_tokens: int,
        total_word_subtokens_for_ctr: int,
        word_types_single_token: set[str],
        word_types_unk: set[str],
        word_type_counts: Counter[str],
        unk_word_tokens: int,
    ) -> None:
        self.n_sentences += 1
        self.total_words_orig += word_count_orig
        self.total_words_norm += word_count_norm
        self.total_chars_orig += char_count_orig
        self.total_chars_norm += char_count_norm
        self.total_bytes_orig += byte_count_orig
        self.total_bytes_norm += byte_count_norm
        self.total_tokens += len(tokens)
        self.sent_token_lengths.append(len(tokens))
        visible_lengths = [token_visible_length(t) for t in tokens]
        self.total_token_visible_chars += sum(visible_lengths)
        self.single_char_tokens += sum(1 for l in visible_lengths if l == 1)
        self.split_words += split_words
        self.total_words_for_split_rate += total_words_for_split_rate
        self.continued_tokens += continued_tokens
        self.total_word_subtokens_for_ctr += total_word_subtokens_for_ctr
        self.word_types_single_token.update(word_types_single_token)
        self.word_types_unk.update(word_types_unk)
        self.word_type_counts.update(word_type_counts)
        self.unk_word_tokens += unk_word_tokens

        n = len(tokens)
        self.over_128 += int(n > 128)
        self.over_256 += int(n > 256)
        self.over_512 += int(n > 512)

    def to_row(self) -> Dict[str, Any]:
        # Default denominators are the original string to make normalization sensitivity interpretable.
        tokens_per_word = self.total_tokens / self.total_words_orig if self.total_words_orig else 0.0
        tokens_per_word_normdenom = (
            self.total_tokens / self.total_words_norm if self.total_words_norm else 0.0
        )
        tokens_per_char = self.total_tokens / self.total_chars_orig if self.total_chars_orig else 0.0
        tokens_per_char_normdenom = (
            self.total_tokens / self.total_chars_norm if self.total_chars_norm else 0.0
        )
        chars_per_token = self.total_chars_orig / self.total_tokens if self.total_tokens else 0.0
        bytes_per_token = self.total_bytes_orig / self.total_tokens if self.total_tokens else 0.0
        chars_per_token_normdenom = (
            self.total_chars_norm / self.total_tokens if self.total_tokens else 0.0
        )
        bytes_per_token_normdenom = (
            self.total_bytes_norm / self.total_tokens if self.total_tokens else 0.0
        )
        mean_token_len = (
            self.total_token_visible_chars / self.total_tokens if self.total_tokens else 0.0
        )
        pct_single_char = self.single_char_tokens / self.total_tokens if self.total_tokens else 0.0

        word_split_rate = (
            self.split_words / self.total_words_for_split_rate if self.total_words_for_split_rate else 0.0
        )
        unk_word_token_rate = (
            self.unk_word_tokens / self.total_words_for_split_rate if self.total_words_for_split_rate else 0.0
        )
        continued_token_rate = (
            self.continued_tokens / self.total_word_subtokens_for_ctr
            if self.total_word_subtokens_for_ctr
            else 0.0
        )

        n_types = len(self.word_type_counts)
        unk_word_type_rate = len(self.word_types_unk) / n_types if n_types else 0.0
        # STRR-like: fraction of observed types that are a single non-UNK token.
        strr_word_type = len(self.word_types_single_token) / n_types if n_types else 0.0

        # STRR@K over top-K frequent types.
        strr_at_k: Dict[str, float] = {}
        most_common = self.word_type_counts.most_common(max(self.type_ret_k)) if n_types else []
        for k in self.type_ret_k:
            topk = [w for (w, _c) in most_common[:k]]
            if not topk:
                strr_at_k[f"strr_word_type_top{k}"] = 0.0
                continue
            retained = sum(1 for w in topk if w in self.word_types_single_token)
            strr_at_k[f"strr_word_type_top{k}"] = retained / len(topk)

        lens = (
            np.array(self.sent_token_lengths, dtype=np.int32)
            if self.sent_token_lengths
            else np.array([], dtype=np.int32)
        )
        p50 = float(np.quantile(lens, 0.50)) if lens.size else 0.0
        p95 = float(np.quantile(lens, 0.95)) if lens.size else 0.0
        p99 = float(np.quantile(lens, 0.99)) if lens.size else 0.0
        return {
            "n_sentences": self.n_sentences,
            "tokens_per_word": tokens_per_word,
            "tokens_per_word_normdenom": tokens_per_word_normdenom,
            "tokens_per_char": tokens_per_char,
            "tokens_per_char_normdenom": tokens_per_char_normdenom,
            "chars_per_token": chars_per_token,
            "chars_per_token_normdenom": chars_per_token_normdenom,
            "bytes_per_token": bytes_per_token,
            "bytes_per_token_normdenom": bytes_per_token_normdenom,
            "mean_token_len": mean_token_len,
            "pct_single_char_tokens": pct_single_char,
            "word_split_rate": word_split_rate,
            "continued_token_rate": continued_token_rate,
            "unk_word_token_rate": unk_word_token_rate,
            "unk_word_type_rate": unk_word_type_rate,
            "strr_word_type": strr_word_type,
            **strr_at_k,
            "sent_tokens_p50": p50,
            "sent_tokens_p95": p95,
            "sent_tokens_p99": p99,
            "pct_over_128": self.over_128 / self.n_sentences if self.n_sentences else 0.0,
            "pct_over_256": self.over_256 / self.n_sentences if self.n_sentences else 0.0,
            "pct_over_512": self.over_512 / self.n_sentences if self.n_sentences else 0.0,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute tokenization diagnostics by variety/tokenizer.")
    parser.add_argument("--data", type=Path, required=True, help="JSONL with {text,label,split}.")
    parser.add_argument("--tokenizers", type=Path, required=True, help="YAML listing HF tokenizers.")
    parser.add_argument(
        "--normalizations",
        type=Path,
        required=True,
        help="YAML listing normalization variants (name + ops).",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="dev,test",
        help="Comma-separated splits to include (e.g., dev,test or train,dev,test).",
    )
    parser.add_argument(
        "--max_examples_per_variety",
        type=int,
        default=5000,
        help="Max examples per (split,variety) used for metrics (to keep runtime bounded).",
    )
    parser.add_argument("--seed", type=int, default=13, help="Sampling seed.")
    parser.add_argument(
        "--type_ret_k",
        type=str,
        default="500,1000",
        help="Comma-separated top-K values for STRR@K (type-level).",
    )
    parser.add_argument("--out_csv", type=Path, required=True, help="Output CSV path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env = print_environment("compute_metrics")

    tokenizer_cfg = load_yaml(args.tokenizers)
    tokenizer_specs = tokenizer_cfg.get("tokenizers", [])
    if not isinstance(tokenizer_specs, list) or not tokenizer_specs:
        raise SystemExit(f"Invalid tokenizers YAML: {args.tokenizers}")

    norm_cfg = load_yaml(args.normalizations)
    variants = norm_cfg.get("normalizations") or norm_cfg.get("perturbations")
    if not isinstance(variants, list) or not variants:
        raise SystemExit(f"Invalid normalizations YAML: {args.normalizations}")

    splits = set(parse_csv_list(args.splits))
    type_ret_k = (
        tuple(int(x) for x in parse_csv_list(args.type_ret_k)) if args.type_ret_k else DEFAULT_TYPERET_K
    )

    samplers: Dict[Tuple[str, str], ReservoirSampler] = {}
    for rec in iter_jsonl(args.data):
        split = str(rec.get("split", ""))
        if split not in splits:
            continue
        label = str(rec.get("label", ""))
        if not label:
            continue
        key = (split, label)
        sampler = samplers.get(key)
        if sampler is None:
            sampler = ReservoirSampler(
                k=args.max_examples_per_variety,
                seed=stable_bucket_seed(args.seed, split, label),
            )
            samplers[key] = sampler
        sampler.add(rec)

    buckets: Dict[Tuple[str, str], List[Dict[str, Any]]] = {k: s.items for k, s in samplers.items()}

    tokenizers: Dict[str, Any] = {}
    for spec in tokenizer_specs:
        name = str(spec.get("name", "")).strip()
        hf_id = str(spec.get("hf_id", "")).strip()
        if not name or not hf_id:
            continue
        print(f"[compute_metrics] Loading tokenizer: {name} ({hf_id})")
        tokenizers[name] = AutoTokenizer.from_pretrained(hf_id, use_fast=True)

    rows: List[Dict[str, Any]] = []

    for tokenizer_name, tokenizer in tokenizers.items():
        unk_token = getattr(tokenizer, "unk_token", None)
        word_cache: Dict[str, Tuple[int, bool]] = {}
        for variant in variants:
            variant_name = str(variant.get("name", "")).strip()
            ops = variant.get("ops", [])
            if not variant_name or not isinstance(ops, list):
                continue
            ops_word = word_ops_for(ops)

            for (split, label), records in buckets.items():
                agg = Agg(type_ret_k=type_ret_k)
                for rec in tqdm(
                    records,
                    desc=f"{tokenizer_name}:{variant_name}:{split}:{label}",
                    leave=False,
                ):
                    text_orig = str(rec.get("text", ""))
                    text_norm = apply_ops(text_orig, ops) if ops else text_orig

                    word_list_orig = words(text_orig)
                    word_count_orig = len(word_list_orig)
                    char_count_orig = nonspace_char_count(text_orig)
                    byte_count_orig = nonspace_utf8_bytes(text_orig)

                    word_count_norm = len(words(text_norm))
                    char_count_norm = nonspace_char_count(text_norm)
                    byte_count_norm = nonspace_utf8_bytes(text_norm)

                    ids = tokenizer.encode(text_norm, add_special_tokens=False)
                    tokens = tokenizer.convert_ids_to_tokens(ids)

                    split_words = 0
                    total_words_for_split_rate = 0
                    unk_word_tokens = 0
                    continued_tokens = 0
                    total_word_subtokens_for_ctr = 0
                    word_type_counts: Counter[str] = Counter()
                    word_types_single: set[str] = set()
                    word_types_unk: set[str] = set()
                    for w in word_list_orig:
                        w_norm = apply_ops(w, ops_word) if ops_word else w
                        n_sub, is_unk = word_subtoken_count(
                            tokenizer,
                            w_norm,
                            cache=word_cache,
                            unk_token=unk_token,
                        )
                        total_words_for_split_rate += 1
                        split_words += int(n_sub >= 2)
                        unk_word_tokens += int(is_unk)
                        word_type_counts[w_norm] += 1
                        if is_unk:
                            word_types_unk.add(w_norm)
                        if (n_sub == 1) and not is_unk:
                            word_types_single.add(w_norm)
                        # CTR is computed over word subtokens (excluding UNK-tokenized words):
                        # continuation subtokens are tokens after the first.
                        if not is_unk and n_sub > 0:
                            total_word_subtokens_for_ctr += n_sub
                            continued_tokens += max(0, n_sub - 1)

                    agg.add(
                        word_count_orig=word_count_orig,
                        word_count_norm=word_count_norm,
                        char_count_orig=char_count_orig,
                        char_count_norm=char_count_norm,
                        byte_count_orig=byte_count_orig,
                        byte_count_norm=byte_count_norm,
                        tokens=tokens,
                        split_words=split_words,
                        total_words_for_split_rate=total_words_for_split_rate,
                        continued_tokens=continued_tokens,
                        total_word_subtokens_for_ctr=total_word_subtokens_for_ctr,
                        word_types_single_token=word_types_single,
                        word_types_unk=word_types_unk,
                        word_type_counts=word_type_counts,
                        unk_word_tokens=unk_word_tokens,
                    )

                row = {
                    "tokenizer": tokenizer_name,
                    "hf_id": getattr(tokenizer, "name_or_path", ""),
                    "variant": variant_name,
                    "split": split,
                    "label": label,
                    **agg.to_row(),
                }
                rows.append(row)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with args.out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    write_json(
        args.out_csv.with_suffix(".run_config.json"),
        {
            "command": "compute_metrics.py",
            "args": vars(args),
            "environment": env,
        },
    )

    print("[compute_metrics] Done.")
    print(f"  Wrote: {args.out_csv}")


if __name__ == "__main__":
    main()
