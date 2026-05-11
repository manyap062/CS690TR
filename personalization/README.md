# BioPM HAR Subject Personalization

This folder is the **personalization** stage of a broader BioPM HAR workflow. It assumes another top-level folder in the collaborative repository has already converted raw wearable-sensor data into preprocessed BioPM feature windows. This module starts from those preprocessed feature windows and evaluates few-shot subject personalization under leave-one-subject-out (LOSO) evaluation.

The public method surface is intentionally limited to six methods: `B0`, `M2`, `M3`, `M4`, `M5`, and `M6`. Methods outside this kept surface, old notebooks, stale outputs, raw data, caches, and plots are intentionally not included.

## Relationship To BioPM Preprocessing

Expected collaborative layout:

```text
collaborative-repo/
├── <existing-biopm-preprocessing-folder>/
│   └── ... code that creates preprocessed BioPM window/features files ...
└── personalization/
    ├── README.md
    ├── config/
    ├── scripts/
    ├── tests/
    └── src/personalization/
```

The preprocessing folder is responsible for raw data loading, raw sensor preprocessing, BioPM feature extraction, window construction, and saving feature-window files. This `personalization/` folder does **not** regenerate BioPM features or process raw sensor files.

## Research Question

Can frozen BioPM embeddings support subject personalization for wearable-sensor HAR when a held-out subject provides only a small labeled support/calibration set? The main analysis asks how macro-F1 changes as K increases and whether support-based or transductive adaptation improves over a source-only logistic regression baseline.

## Input Contract

The personalization pipeline currently loads an already-preprocessed NumPy `.npz` feature file. The path is configurable; do not edit source code to point at data.

Required `.npz` arrays by default:

| Config key | Default array key | Meaning | Shape |
|---|---|---|---|
| `FEATURES_KEY` | `features` | frozen BioPM feature matrix | `(n_windows, n_features)` |
| `LABELS_KEY` | `labels` | activity label per window | `(n_windows,)` |
| `PIDS_KEY` | `pids` | participant/subject ID per window | `(n_windows,)` |

Optional metadata such as `window_id`, `window_start`, `window_end`, source file, or session identifier may be present in the preprocessing output, but the current personalization code does not require those arrays. Raw fold outputs preserve `query_idx` and `support_idx`, which are row indices into the input feature file.

Set the input feature path in one of three ways:

```bash
# CLI, recommended for collaborators
python scripts/run_method.py \
  --method B0 \
  --experiment_preset main_contiguous_perclass \
  --features_path ../<existing-biopm-preprocessing-folder>/outputs/biopm_features.npz \
  --output_root ../personalization_outputs

# Environment variable
export BIOPM_FEATURES_PATH=../<existing-biopm-preprocessing-folder>/outputs/biopm_features.npz

# Config file
# config/default_config.yaml
FEATURES_PATH: ../<existing-biopm-preprocessing-folder>/outputs/biopm_features.npz
```

If `FEATURES_PATH` is not set, the fallback path is `${BIOPM_DATA_ROOT}/features/biopm_features.npz`.

If the upstream preprocessing output uses different array names, set these config fields instead of changing source code:

```yaml
FEATURES_KEY: features
LABELS_KEY: labels
PIDS_KEY: pids
```

The default configuration assumes 1028-dimensional frozen BioPM features, 12 original activity labels, 10-second windows, and a 5-second stride. If `LABEL_GRANULARITY` is set to 4 or 2, the code applies the built-in Feng 12-class remapping. Do not use that remap for data that is already relabeled or uses different label IDs.

Final label-granularity guidance:

- For Feng 12-class labels, the built-in remap is okay.
- For any other dataset or label coding, keep `LABEL_GRANULARITY=12` unless you add a dataset-specific remap.
- If using WISDM or another dataset, define a new explicit label map before running 4-class or 2-class analyses.

## Experiment Presets

| Preset | Sampling | K mode | Meaning |
|---|---|---|---|
| `main_contiguous_perclass` | contiguous | per_class | K support windows per observed activity class; main structured setting |
| `random_total` | random | total | K total support windows randomly selected from the held-out subject |
| `natural_total` | natural | total | K total support windows from an early contiguous calibration block |

The default preset is `main_contiguous_perclass`, where K means K labeled support windows per observed activity class for the held-out subject. It is not K total windows and not natural deployment feedback.

## Method Summary

| Method ID | Descriptive name | Category | What it uses | B0 reuse/cache? |
|---|---|---|---|---|
| `B0` | Source-only logistic regression | source-only | source-subject labels only; no target feedback | trains source LR per PID, caches query probabilities per PID/seed |
| `M2` | B0 plus NCM/prototype probability blending | inductive hybrid | support labels for private prototype-probability helper and support-validation lambda | reuses cached B0 probabilities/source model |
| `M3` | Support-only logistic regression | inductive | target support labels only for support-only LR | falls back to B0 if support has fewer than two classes |
| `M4` | Weight imprinting with source LR weights and support prototypes | inductive | source LR weight geometry plus support prototypes | reuses cached B0 source LR when equivalent |
| `M5` | Transductive label spreading | transductive | support labels plus unlabeled query embeddings | no query labels used |
| `M6` | B0 pseudo-label self-training logistic regression | semi-supervised/transductive | B0 confidence pseudo-labels on query embeddings | reuses cached B0 probabilities |

`M2` contains a private prototype-probability helper to preserve the hybrid interpolation method. It is not exposed as a standalone method.

## Installation

From inside the collaborative repository:

```bash
cd personalization
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Smoke Test

```bash
python scripts/run_smoke.py \
  --experiment_preset main_contiguous_perclass \
  --features_path ../<existing-biopm-preprocessing-folder>/outputs/biopm_features.npz \
  --output_root ../personalization_outputs \
  --n_workers 1
```

The smoke test uses two subjects, seeds `[0]`, and K values `[1, 6]`. It is execution validation, not scientific evidence.

## Run One Method

```bash
python scripts/run_method.py \
  --method B0 \
  --experiment_preset main_contiguous_perclass \
  --features_path ../<existing-biopm-preprocessing-folder>/outputs/biopm_features.npz \
  --output_root ../personalization_outputs \
  --n_workers 1
```

For parallel CPU execution:

```bash
python scripts/run_method.py \
  --method M5 \
  --experiment_preset random_total \
  --features_path ../<existing-biopm-preprocessing-folder>/outputs/biopm_features.npz \
  --output_root ../personalization_outputs \
  --n_workers 4
```

## Run All Kept Methods

```bash
python scripts/run_all_methods.py \
  --experiment_preset main_contiguous_perclass \
  --features_path ../<existing-biopm-preprocessing-folder>/outputs/biopm_features.npz \
  --output_root ../personalization_outputs \
  --n_workers 4
```

Each method writes to its own directory:

```text
outputs/<experiment_preset>/<method>/
```

When `--output_root ../personalization_outputs` is used, outputs are written outside the source tree. This keeps generated files out of Git.

## Summarize Results

```bash
python scripts/summarize_results.py \
  --experiment_preset main_contiguous_perclass \
  --output_root ../personalization_outputs
```

Report-ready CSVs are saved to:

```text
<output_root>/outputs/<experiment_preset>/report/tables/
```

Key files:

- `fold_results.csv`
- `per_subject_metrics.csv`
- `metrics_summary.csv`
- `feedback_curve.csv`
- `variance_curve.csv`
- `method_comparison.csv`
- `personalization_gain_per_subject.csv`
- `personalization_gain_summary.csv`
- `runtime_summary.csv`

`per_window_predictions.csv` is not produced by default because it can be large; raw fold files contain per-window `true_labels`, `pred_labels`, `pred_probs`, and `query_idx` for downstream export if needed.

## Make Report Plots

```bash
python scripts/make_plots.py \
  --experiment_preset main_contiguous_perclass \
  --output_root ../personalization_outputs
```

Report-ready plots are saved to:

```text
<output_root>/outputs/<experiment_preset>/report/figures/
```

Expected figures:

- `feedback_curve_macro_f1.png`
- `delta_vs_B0.png`
- `variance_curve_subject_std.png`

## Output Layout

For each method:

```text
<output_root>/outputs/<preset>/<method>/
  cache/
  b0_cache/
  raw/
  figures/
  tables/
  config_used.json
  run_metadata.json
  experiment_log.txt
```

Raw fold files are named like:

```text
pid01_K01_seed00_B0.pkl.gz
```

Each result includes identifiers, config metadata, raw query predictions, probabilities, true query labels for evaluation, support/query indices, macro-F1, elapsed seconds, and method metadata.

## Leakage Prevention Notes

Source models train only on non-held-out subjects. Support and query windows come only from the held-out target subject. Query labels are saved in raw fold files for evaluation but are not used by B0, M2, M3, M4, M5, or M6 for adaptation. M5 and M6 are transductive/semi-supervised because they inspect query embeddings or B0 query probabilities, but not true query labels.

## Methodology Invariants

This module preserves:

- leave-one-subject-out evaluation
- source subjects equal all non-held-out subjects
- target support/query windows drawn only from held-out subject
- one cache per `(pid, seed)`
- max support pool built using `K_MAX_SUPPORT=max(K_VALUES)`
- query set excludes the full support pool and ±`OVERLAP_GAP` neighbors
- K-specific support extracted as nested subsets
- primary macro-F1 over query-present classes
- seed averages within subject before cross-subject summaries

## Dependency Boundary

`requirements.txt` includes only packages needed to load preprocessed features, run personalization methods, evaluate, summarize, plot, and test this module. Raw BioPM preprocessing dependencies should stay with the upstream preprocessing folder.

## What Is Intentionally Not Included

- Any runnable method outside `B0`, `M2`, `M3`, `M4`, `M5`, and `M6`
- Raw-data preprocessing or BioPM feature extraction code
- Old notebooks, stale exports, or previous experiment artifacts
- Cluster job templates or submission scripts
- Raw dataset files
- Previous outputs, caches, logs, figures, or presentation artifacts

## GitHub Setup After Codex

Codex should not run these unless you explicitly ask. You can run them yourself after reviewing the clean folder:

```bash
git init
git add .
git commit -m "Add BioPM personalization module"
git branch -M main
git remote add origin <YOUR_GITHUB_REPO_URL>
git push -u origin main
```

## Limitations

Full experimental validation is not performed by repository setup. Static tests and smoke tests check that code paths execute, but final scientific claims require completed full runs and audit of all expected folds.
