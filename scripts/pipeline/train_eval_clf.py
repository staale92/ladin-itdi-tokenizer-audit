from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.svm import LinearSVC
from transformers import AutoTokenizer

from scripts._lib.common import iter_jsonl, load_yaml, print_environment, seed_everything, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/eval CPU baselines for ITDI variety ID.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument(
        "--extra_test",
        type=Path,
        action="append",
        default=[],
        help="Additional JSONL test file (e.g., perturbed test). Can be repeated.",
    )
    parser.add_argument(
        "--representations",
        type=str,
        default="char_tfidf,token_tfidf",
        help="Comma-separated: char_tfidf,token_tfidf,frozen_encoder",
    )
    parser.add_argument("--tokenizers", type=Path, required=True, help="Tokenizers YAML for token_tfidf.")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument(
        "--classifier",
        choices=["svm", "logreg"],
        default="svm",
        help="Linear classifier.",
    )
    parser.add_argument("--char_ngram_min", type=int, default=1)
    parser.add_argument("--char_ngram_max", type=int, default=4)
    parser.add_argument(
        "--token_ngram_min",
        type=int,
        default=1,
        help="Token n-gram min for token_tfidf (requires analyzer='word' + tokenizer callable).",
    )
    parser.add_argument("--token_ngram_max", type=int, default=2, help="Token n-gram max for token_tfidf.")
    parser.add_argument("--min_df", type=int, default=5)
    parser.add_argument(
        "--max_features",
        type=int,
        default=200000,
        help="Max TF-IDF features (applied consistently across representations for fairness).",
    )
    parser.add_argument(
        "--lowercase",
        action="store_true",
        help="If set, lowercase inputs inside the TF-IDF vectorizer (default: False; casing handled via perturbations).",
    )
    parser.add_argument("--max_iter", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=13, help="Random seed (relevant for logreg).")

    # Frozen encoder baseline
    parser.add_argument(
        "--encoder_model",
        type=str,
        default="distilbert-base-multilingual-cased",
        help="HF model ID for frozen encoder baseline (requires torch).",
    )
    parser.add_argument("--encoder_max_length", type=int, default=128)
    parser.add_argument("--encoder_batch_size", type=int, default=16)
    parser.add_argument("--encoder_pooling", choices=["cls", "mean"], default="mean")
    parser.add_argument(
        "--encoder_train_per_label",
        type=int,
        default=2000,
        help="Max train examples per label for frozen encoder",
    )
    parser.add_argument(
        "--encoder_eval_perturbations",
        type=str,
        default="strip_diacritics,apostrophe_normalize,strip_diacritics+apostrophe",
        help="Comma-separated perturbations to evaluate for frozen_encoder (empty=all).",
    )
    parser.add_argument(
        "--save_predictions",
        action="store_true",
        help="If set, write per-example predictions under <out_dir>/predictions/ for bootstrapping.",
    )
    return parser.parse_args()


def load_split(path: Path) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    rows = list(iter_jsonl(path))
    x = [str(r.get("text", "")) for r in rows]
    y = [str(r.get("label", "")) for r in rows]
    return x, y, rows


def make_hf_tokenizer(tokenizer: Any) -> Callable[[str], List[str]]:
    def tokenize(text: str) -> List[str]:
        return tokenizer.tokenize(text)

    return tokenize


def stratified_cap_indices(
    labels: Sequence[str],
    *,
    per_label: int,
    seed: int,
) -> List[int]:
    if per_label <= 0:
        return list(range(len(labels)))
    rng = np.random.default_rng(seed)
    by_label: Dict[str, List[int]] = {}
    for i, lab in enumerate(labels):
        by_label.setdefault(str(lab), []).append(i)
    out: List[int] = []
    for lab, idxs in sorted(by_label.items()):
        if len(idxs) <= per_label:
            out.extend(idxs)
            continue
        take = rng.choice(np.array(idxs, dtype=int), size=per_label, replace=False)
        out.extend(take.tolist())
    out.sort()
    return out


def build_classifier(kind: str, max_iter: int) -> Any:
    if kind == "svm":
        return LinearSVC(max_iter=max_iter)
    return LogisticRegression(max_iter=max_iter, n_jobs=-1, solver="saga")


@dataclass
class EvalResult:
    accuracy: float
    macro_f1_present: float
    macro_f1_all: float


def evaluate(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    all_labels: List[str],
) -> Tuple[EvalResult, List[Dict[str, Any]]]:
    accuracy = float(accuracy_score(y_true, y_pred))

    labels_present = sorted(set(y_true))
    _pr, _rc, f1_present, _support_present = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_present, zero_division=0
    )
    macro_f1_present = float(np.mean(f1_present)) if len(f1_present) else 0.0

    pr_all, rc_all, f1_all, support_all = precision_recall_fscore_support(
        y_true, y_pred, labels=all_labels, zero_division=0
    )
    macro_f1_all = float(np.mean(f1_all)) if len(f1_all) else 0.0

    per_label_rows: List[Dict[str, Any]] = []
    for label, p, r, f, s in zip(all_labels, pr_all, rc_all, f1_all, support_all):
        per_label_rows.append(
            {
                "label": label,
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(s),
            }
        )

    return EvalResult(accuracy=accuracy, macro_f1_present=macro_f1_present, macro_f1_all=macro_f1_all), per_label_rows


def iter_eval_sets(
    dev_rows: List[Dict[str, Any]],
    test_rows: List[Dict[str, Any]],
    extra_rows: List[Tuple[str, List[Dict[str, Any]]]],
) -> Iterable[Tuple[str, List[Dict[str, Any]]]]:
    yield "dev", dev_rows
    yield "test", test_rows

    for name, rows in extra_rows:
        if rows and "perturbation" in rows[0]:
            by_p: Dict[str, List[Dict[str, Any]]] = {}
            for r in rows:
                by_p.setdefault(str(r.get("perturbation", "unknown")), []).append(r)
            for p_name, p_rows in sorted(by_p.items()):
                yield f"{name}:{p_name}", p_rows
        else:
            yield name, rows


def safe_filename(text: str) -> str:
    # Conservative filename sanitizer.
    out = []
    for ch in text:
        if ch.isalnum() or ch in ("-", "_", "."):
            out.append(ch)
        elif ch in (":", "/","\\"," "):
            out.append("_")
        else:
            out.append("_")
    return "".join(out).strip("_")


def write_predictions_csv(
    path: Path,
    *,
    rows: List[Dict[str, Any]],
    y_pred: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["idx", "id", "source_id", "perturbation", "label", "pred"],
        )
        writer.writeheader()
        for idx, (r, pred) in enumerate(zip(rows, y_pred), start=1):
            writer.writerow(
                {
                    "idx": idx,
                    "id": r.get("id", ""),
                    "source_id": r.get("source_id", ""),
                    "perturbation": r.get("perturbation", ""),
                    "label": r.get("label", ""),
                    "pred": pred,
                }
            )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    env = print_environment("train_eval_clf")

    train_x, train_y, _train_rows = load_split(args.train)
    _dev_x, _dev_y, dev_rows = load_split(args.dev)
    _test_x, _test_y, test_rows = load_split(args.test)

    all_labels = sorted(set(train_y))
    labels_dev = sorted({str(r.get("label", "")) for r in dev_rows if str(r.get("label", "")).strip()})
    labels_test = sorted({str(r.get("label", "")) for r in test_rows if str(r.get("label", "")).strip()})

    print("[train_eval_clf] Label inventory")
    print(f"  train labels ({len(all_labels)}): {', '.join(all_labels)}")
    print(f"  dev labels ({len(labels_dev)}): {', '.join(labels_dev)}")
    print(f"  test labels ({len(labels_test)}): {', '.join(labels_test)}")
    print()
    print("[train_eval_clf] Macro-F1 conventions")
    print("  macro_f1_present = mean F1 over labels present in the gold split")
    print("  macro_f1_all     = mean F1 over all train labels (absent labels contribute 0)")
    print()

    extra_rows: List[Tuple[str, List[Dict[str, Any]]]] = []
    for extra_path in args.extra_test:
        rows = list(iter_jsonl(extra_path))
        extra_rows.append((extra_path.stem, rows))

    reps = [r.strip() for r in args.representations.split(",") if r.strip()]

    tokenizer_cfg = load_yaml(args.tokenizers)
    tokenizer_specs = tokenizer_cfg.get("tokenizers", [])

    results_rows: List[Dict[str, Any]] = []
    per_label_rows: List[Dict[str, Any]] = []

    def run_one(
        *,
        run_id: str,
        representation: str,
        tokenizer_name: Optional[str],
        vectorizer: TfidfVectorizer,
    ) -> None:
        classifier = build_classifier(args.classifier, args.max_iter)
        if isinstance(classifier, LogisticRegression):
            classifier.set_params(random_state=args.seed)
        x_train = vectorizer.fit_transform(train_x)
        classifier.fit(x_train, train_y)

        for dataset_name, eval_rows in iter_eval_sets(dev_rows, test_rows, extra_rows):
            x_eval = [str(r.get("text", "")) for r in eval_rows]
            y_eval = [str(r.get("label", "")) for r in eval_rows]
            x_vec = vectorizer.transform(x_eval)
            y_pred = classifier.predict(x_vec)
            eval_result, label_rows = evaluate(y_eval, y_pred, all_labels=all_labels)
            results_rows.append(
                {
                    "run_id": run_id,
                    "representation": representation,
                    "tokenizer": tokenizer_name or "",
                    "dataset": dataset_name,
                    "n_examples": len(y_eval),
                    "accuracy": eval_result.accuracy,
                    "macro_f1_present": eval_result.macro_f1_present,
                    "macro_f1_all": eval_result.macro_f1_all,
                }
            )
            for row in label_rows:
                per_label_rows.append(
                    {
                        "run_id": run_id,
                        "representation": representation,
                        "tokenizer": tokenizer_name or "",
                        "dataset": dataset_name,
                        **row,
                    }
                )

            if args.save_predictions:
                pred_dir = args.out_dir / "predictions"
                fname = safe_filename(f"{run_id}__{dataset_name}.csv")
                write_predictions_csv(pred_dir / fname, rows=eval_rows, y_pred=y_pred)

    def run_one_dense(
        *,
        run_id: str,
        representation: str,
        tokenizer_name: str,
        x_train: np.ndarray,
        y_train: Sequence[str],
        eval_sets: Iterable[Tuple[str, List[Dict[str, Any]]]],
        embed_fn: Callable[[List[str]], np.ndarray],
    ) -> None:
        classifier = build_classifier(args.classifier, args.max_iter)
        if isinstance(classifier, LogisticRegression):
            classifier.set_params(random_state=args.seed)
        classifier.fit(x_train, y_train)

        for dataset_name, eval_rows in eval_sets:
            x_eval_text = [str(r.get("text", "")) for r in eval_rows]
            y_eval = [str(r.get("label", "")) for r in eval_rows]
            x_eval = embed_fn(x_eval_text)
            y_pred = classifier.predict(x_eval)
            eval_result, label_rows = evaluate(y_eval, y_pred, all_labels=all_labels)
            results_rows.append(
                {
                    "run_id": run_id,
                    "representation": representation,
                    "tokenizer": tokenizer_name,
                    "dataset": dataset_name,
                    "n_examples": len(y_eval),
                    "accuracy": eval_result.accuracy,
                    "macro_f1_present": eval_result.macro_f1_present,
                    "macro_f1_all": eval_result.macro_f1_all,
                }
            )
            for row in label_rows:
                per_label_rows.append(
                    {
                        "run_id": run_id,
                        "representation": representation,
                        "tokenizer": tokenizer_name,
                        "dataset": dataset_name,
                        **row,
                    }
                )
            if args.save_predictions:
                pred_dir = args.out_dir / "predictions"
                fname = safe_filename(f"{run_id}__{dataset_name}.csv")
                write_predictions_csv(pred_dir / fname, rows=eval_rows, y_pred=y_pred)

    if "char_tfidf" in reps:
        vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=(args.char_ngram_min, args.char_ngram_max),
            min_df=args.min_df,
            max_features=args.max_features,
            lowercase=args.lowercase,
        )
        run_one(
            run_id=f"char_tfidf.{args.classifier}",
            representation="char_tfidf",
            tokenizer_name=None,
            vectorizer=vec,
        )

    if "token_tfidf" in reps:
        if not isinstance(tokenizer_specs, list) or not tokenizer_specs:
            raise SystemExit(f"Invalid tokenizers YAML: {args.tokenizers}")
        for spec in tokenizer_specs:
            name = str(spec.get("name", "")).strip()
            hf_id = str(spec.get("hf_id", "")).strip()
            if not name or not hf_id:
                continue
            print(f"[train_eval_clf] Loading tokenizer: {name} ({hf_id})")
            tok = AutoTokenizer.from_pretrained(hf_id, use_fast=True)
            tokenize = make_hf_tokenizer(tok)
            vec = TfidfVectorizer(
                analyzer="word",
                tokenizer=tokenize,
                token_pattern=None,
                lowercase=args.lowercase,
                ngram_range=(args.token_ngram_min, args.token_ngram_max),
                min_df=args.min_df,
                max_features=args.max_features,
            )
            run_one(
                run_id=f"token_tfidf.{name}.{args.classifier}",
                representation="token_tfidf",
                tokenizer_name=name,
                vectorizer=vec,
            )

    if "frozen_encoder" in reps:
        try:
            import torch
            from transformers import AutoModel
        except Exception as e:
            raise SystemExit(
                "Frozen encoder baseline requires PyTorch. Install torch, then rerun with --representations frozen_encoder."
            ) from e

        model_id = args.encoder_model.strip()
        print(f"[train_eval_clf] Loading frozen encoder: {model_id}")
        enc_tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        model = AutoModel.from_pretrained(model_id)
        model.eval()

        # Cap training examples per label for feasibility.
        keep_idx = stratified_cap_indices(train_y, per_label=args.encoder_train_per_label, seed=args.seed)
        train_x_enc = [train_x[i] for i in keep_idx]
        train_y_enc = [train_y[i] for i in keep_idx]

        def embed(texts: List[str]) -> np.ndarray:
            if not texts:
                return np.zeros((0, int(getattr(model.config, "hidden_size", 0) or 0)), dtype=np.float32)
            out_chunks: List[np.ndarray] = []
            bs = max(1, int(args.encoder_batch_size))
            max_len = int(args.encoder_max_length)
            pooling = str(args.encoder_pooling)
            with torch.inference_mode():
                for i in range(0, len(texts), bs):
                    batch = texts[i : i + bs]
                    inputs = enc_tok(
                        batch,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_len,
                    )
                    outputs = model(**inputs)
                    h = outputs.last_hidden_state  # (B, T, H)
                    if pooling == "cls":
                        emb = h[:, 0, :]
                    else:
                        mask = inputs.get("attention_mask")
                        if mask is None:
                            emb = h.mean(dim=1)
                        else:
                            m = mask.unsqueeze(-1).to(h.dtype)
                            summed = (h * m).sum(dim=1)
                            denom = m.sum(dim=1).clamp(min=1.0)
                            emb = summed / denom
                    out_chunks.append(emb.cpu().numpy().astype(np.float32, copy=False))
            return np.concatenate(out_chunks, axis=0)

        x_train_emb = embed(train_x_enc)
        keep_perts = [p.strip() for p in str(args.encoder_eval_perturbations).split(",") if p.strip()]
        keep_perts_set = set(keep_perts)
        eval_sets: List[Tuple[str, List[Dict[str, Any]]]] = []
        for dataset_name, eval_rows in iter_eval_sets(dev_rows, test_rows, extra_rows):
            if dataset_name in ("dev", "test"):
                eval_sets.append((dataset_name, eval_rows))
                continue
            if ":" in dataset_name and keep_perts_set:
                pert = dataset_name.split(":", maxsplit=1)[1]
                if pert in keep_perts_set:
                    eval_sets.append((dataset_name, eval_rows))
                continue
            if not keep_perts_set:
                eval_sets.append((dataset_name, eval_rows))
        run_one_dense(
            run_id=f"frozen_encoder.{safe_filename(model_id)}.{args.classifier}",
            representation="frozen_encoder",
            tokenizer_name=model_id,
            x_train=x_train_emb,
            y_train=train_y_enc,
            eval_sets=eval_sets,
            embed_fn=embed,
        )

    results_path = args.out_dir / "results.csv"
    with results_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results_rows[0].keys()))
        writer.writeheader()
        writer.writerows(results_rows)

    per_label_path = args.out_dir / "per_label.csv"
    with per_label_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_label_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_label_rows)

    print("[train_eval_clf] Done.")
    print(f"  Wrote: {results_path}")
    print(f"  Wrote: {per_label_path}")

    write_json(
        args.out_dir / "run_config.json",
        {
            "command": "train_eval_clf.py",
            "args": vars(args),
            "environment": env,
            "labels": {
                "train": all_labels,
                "dev": labels_dev,
                "test": labels_test,
            },
        },
    )


if __name__ == "__main__":
    main()
