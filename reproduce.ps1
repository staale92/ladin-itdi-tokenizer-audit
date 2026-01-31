param(
  [string]$Python = "python",
  [string]$ItdiRepoUrl = "https://github.com/noe-eva/ITDI_2022",
  [string]$ItdiRevision = "",
  [switch]$UpdateItdi,
  [string]$RunDir = "runs/latest",
  [int]$Seed = 13,
  [switch]$IncludeEncoder
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Push-Location $PSScriptRoot
try {
  $RawDir = Join-Path $RunDir "raw"
  $ItdiDir = Join-Path $RawDir "itdi"
  $WikiCacheDir = Join-Path $RawDir "wiki_cache"
  $ProcessedDir = Join-Path $RunDir "processed"
  $MetricsCsv = Join-Path $RunDir "metrics/tokenizer_diagnostics.csv"
  $ScoresDir = Join-Path $RunDir "scores"

  & $Python -m pip install -r requirements-lock.txt

  $DownloadArgs = @(
    "--repo_url", $ItdiRepoUrl,
    "--out_dir", $ItdiDir
  )
  if ($UpdateItdi) {
    $DownloadArgs += "--update"
  }
  if ($ItdiRevision) {
    $DownloadArgs += @("--revision", $ItdiRevision)
  }

  & $Python -m scripts.pipeline.download_itdi @DownloadArgs

  & $Python -m scripts.pipeline.prepare_text `
    --itdi_dir $ItdiDir `
    --varieties configs/varieties.yaml `
    --out_dir $ProcessedDir `
    --extracted_dir $WikiCacheDir `
    --make_dev_from_train_for LLD,EML,NAP,ROA_TARA `
    --seed $Seed

  & $Python -m scripts.pipeline.check_splits `
    --train "$ProcessedDir/train.jsonl" `
    --dev "$ProcessedDir/dev.jsonl" `
    --test "$ProcessedDir/test.jsonl" `
    --expected_table configs/itdi_expected_counts.yaml `
    --require_expected_match

  & $Python -m scripts.pipeline.compute_metrics `
    --data "$ProcessedDir/all.jsonl" `
    --tokenizers configs/tokenizers.yaml `
    --normalizations configs/normalizations.yaml `
    --splits dev,test `
    --seed $Seed `
    --out_csv $MetricsCsv

  & $Python -m scripts.pipeline.perturb_text `
    --data "$ProcessedDir/test.jsonl" `
    --perturbations configs/perturbations.yaml `
    --out "$ProcessedDir/test_perturbed.jsonl"

  & $Python -m scripts.pipeline.train_eval_clf `
    --train "$ProcessedDir/train.jsonl" `
    --dev "$ProcessedDir/dev.jsonl" `
    --test "$ProcessedDir/test.jsonl" `
    --extra_test "$ProcessedDir/test_perturbed.jsonl" `
    --representations char_tfidf,token_tfidf `
    --tokenizers configs/tokenizers.yaml `
    --out_dir $ScoresDir `
    --classifier svm `
    --save_predictions `
    --seed $Seed

  if ($IncludeEncoder) {
    & $Python -m pip install -r requirements-neural.txt

    & $Python -m scripts.pipeline.train_eval_clf `
      --train "$ProcessedDir/train.jsonl" `
      --dev "$ProcessedDir/dev.jsonl" `
      --test "$ProcessedDir/test.jsonl" `
      --extra_test "$ProcessedDir/test_perturbed.jsonl" `
      --representations frozen_encoder `
      --tokenizers configs/tokenizers.yaml `
      --encoder_model distilbert-base-multilingual-cased `
      --encoder_max_length 96 `
      --encoder_batch_size 32 `
      --encoder_train_per_label 1000 `
      --out_dir (Join-Path $RunDir "scores_encoder") `
      --classifier svm `
      --save_predictions `
      --seed $Seed

    & $Python -m scripts.optional.merge_scores `
      --base_dir $ScoresDir `
      --add_dir (Join-Path $RunDir "scores_encoder") `
      --dedupe
  }

  Write-Output "[reproduce] Done."
  Write-Output "  Metrics: $MetricsCsv"
  Write-Output "  Scores:  $(Join-Path $ScoresDir 'results.csv')"
  Write-Output "  Per-label: $(Join-Path $ScoresDir 'per_label.csv')"
}
finally {
  Pop-Location
}
