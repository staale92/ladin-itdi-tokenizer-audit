# Ladin ITDI Tokenizer Audit

Reproducible audit for tokenization cost/retention and orthography robustness on the ITDI (VarDial 2022) benchmark, with a focus on Ladin.

The pipeline reproduces:
- tokenization diagnostics (cost + retention) across ITDI varieties,
- deterministic orthography perturbations,
- CPU baselines for variety identification (char TF-IDF and tokenizer-token TF-IDF),
- optional frozen-transformer encoder baseline (external validity check; slower on CPU).

## Quickstart

### Windows (PowerShell)
```powershell
.\reproduce.ps1
```

Optional frozen encoder baseline (requires PyTorch):
```powershell
.\reproduce.ps1 -IncludeEncoder
```

### macOS / Linux (bash)
```bash
chmod +x reproduce.sh
./reproduce.sh
```

Optional frozen encoder baseline (requires PyTorch):
```bash
./reproduce.sh --include-encoder
```

## Outputs

The pipeline writes to `runs/latest/` by default:
- Tokenization diagnostics: `runs/latest/metrics/tokenizer_diagnostics.csv`
- Baseline results (macro-F1 + per-label):
  - `runs/latest/scores/results.csv`
  - `runs/latest/scores/per_label.csv`
- Saved predictions for bootstrapping: `runs/latest/scores/predictions/*.csv`

## Data and licensing

This repository does not redistribute ITDI raw text.
Instead, the reproduction scripts download the public ITDI repository (VarDial 2022), which includes:
- `task/dev.txt` and `task/test_gold_standard.txt`
- Wikipedia dumps used for training in `wiki_dumps_01032022/`

Please follow the upstream ITDI licensing/terms for any redistribution of raw data.
This repo is intended to redistribute code and derived statistics only.

## Reproducibility notes

- The ITDI test set contains empty lines; we drop empties and verify per-label counts against `configs/itdi_expected_counts.yaml`.
- Seeds can be set via `-Seed` (PowerShell) or `--seed` (bash).
- For maximum stability, you can pin the ITDI repo revision:
  - PowerShell: `.\reproduce.ps1 -ItdiRevision <commit-or-tag>`
  - bash: `./reproduce.sh --itdi-revision <commit-or-tag>`
