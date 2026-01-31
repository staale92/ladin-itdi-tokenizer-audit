#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Reproduce the Ladin ITDI tokenizer audit.

Usage:
  ./reproduce.sh [--python PY] [--itdi-repo-url URL] [--itdi-revision REV] \
    [--run-dir DIR] [--seed N] [--include-encoder]

Environment variable equivalents:
  PYTHON, ITDI_REPO_URL, ITDI_REVISION, RUN_DIR, SEED
EOF
}

PYTHON="${PYTHON:-python3}"
ITDI_REPO_URL="${ITDI_REPO_URL:-https://github.com/noe-eva/ITDI_2022}"
ITDI_REVISION="${ITDI_REVISION:-}"
RUN_DIR="${RUN_DIR:-runs/latest}"
SEED="${SEED:-13}"
INCLUDE_ENCODER=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)
      PYTHON="$2"
      shift 2
      ;;
    --itdi-repo-url)
      ITDI_REPO_URL="$2"
      shift 2
      ;;
    --itdi-revision)
      ITDI_REVISION="$2"
      shift 2
      ;;
    --run-dir)
      RUN_DIR="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --include-encoder)
      INCLUDE_ENCODER=1
      shift 1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[reproduce] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

RAW_DIR="$RUN_DIR/raw"
ITDI_DIR="$RAW_DIR/itdi"
WIKI_CACHE_DIR="$RAW_DIR/wiki_cache"
PROCESSED_DIR="$RUN_DIR/processed"
METRICS_CSV="$RUN_DIR/metrics/tokenizer_diagnostics.csv"
SCORES_DIR="$RUN_DIR/scores"
SCORES_ENCODER_DIR="$RUN_DIR/scores_encoder"

echo "[1/7] Installing dependencies"
"$PYTHON" -m pip install -r requirements-lock.txt

echo "[2/7] Downloading ITDI"
download_args=(--repo_url "$ITDI_REPO_URL" --out_dir "$ITDI_DIR")
if [[ -n "$ITDI_REVISION" ]]; then
  download_args+=(--revision "$ITDI_REVISION")
fi
"$PYTHON" -m scripts.pipeline.download_itdi "${download_args[@]}"

echo "[3/7] Preparing text splits"
"$PYTHON" -m scripts.pipeline.prepare_text \
  --itdi_dir "$ITDI_DIR" \
  --varieties configs/varieties.yaml \
  --out_dir "$PROCESSED_DIR" \
  --extracted_dir "$WIKI_CACHE_DIR" \
  --make_dev_from_train_for LLD,EML,NAP,ROA_TARA \
  --seed "$SEED"

echo "[4/7] Split sanity checks"
"$PYTHON" -m scripts.pipeline.check_splits \
  --train "$PROCESSED_DIR/train.jsonl" \
  --dev "$PROCESSED_DIR/dev.jsonl" \
  --test "$PROCESSED_DIR/test.jsonl" \
  --expected_table configs/itdi_expected_counts.yaml \
  --require_expected_match

echo "[5/7] Computing tokenizer diagnostics"
"$PYTHON" -m scripts.pipeline.compute_metrics \
  --data "$PROCESSED_DIR/all.jsonl" \
  --tokenizers configs/tokenizers.yaml \
  --normalizations configs/normalizations.yaml \
  --splits dev,test \
  --seed "$SEED" \
  --out_csv "$METRICS_CSV"

echo "[6/7] Training and evaluating baselines + robustness"
"$PYTHON" -m scripts.pipeline.perturb_text \
  --data "$PROCESSED_DIR/test.jsonl" \
  --perturbations configs/perturbations.yaml \
  --out "$PROCESSED_DIR/test_perturbed.jsonl"

"$PYTHON" -m scripts.pipeline.train_eval_clf \
  --train "$PROCESSED_DIR/train.jsonl" \
  --dev "$PROCESSED_DIR/dev.jsonl" \
  --test "$PROCESSED_DIR/test.jsonl" \
  --extra_test "$PROCESSED_DIR/test_perturbed.jsonl" \
  --representations char_tfidf,token_tfidf \
  --tokenizers configs/tokenizers.yaml \
  --out_dir "$SCORES_DIR" \
  --classifier svm \
  --save_predictions \
  --seed "$SEED"

if [[ "$INCLUDE_ENCODER" -eq 1 ]]; then
  echo "[7/7] Optional: frozen encoder baseline (CPU)"
  "$PYTHON" -m pip install -r requirements-neural.txt

  "$PYTHON" -m scripts.pipeline.train_eval_clf \
    --train "$PROCESSED_DIR/train.jsonl" \
    --dev "$PROCESSED_DIR/dev.jsonl" \
    --test "$PROCESSED_DIR/test.jsonl" \
    --extra_test "$PROCESSED_DIR/test_perturbed.jsonl" \
    --representations frozen_encoder \
    --tokenizers configs/tokenizers.yaml \
    --encoder_model distilbert-base-multilingual-cased \
    --encoder_max_length 96 \
    --encoder_batch_size 32 \
    --encoder_train_per_label 1000 \
    --out_dir "$SCORES_ENCODER_DIR" \
    --classifier svm \
    --save_predictions \
    --seed "$SEED"

  "$PYTHON" -m scripts.optional.merge_scores \
    --base_dir "$SCORES_DIR" \
    --add_dir "$SCORES_ENCODER_DIR" \
    --dedupe
fi

echo "[reproduce] Done."
echo "  Metrics: $METRICS_CSV"
echo "  Scores:  $SCORES_DIR/results.csv"
echo "  Per-label: $SCORES_DIR/per_label.csv"
