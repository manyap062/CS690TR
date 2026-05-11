#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


from _common import PROJECT_ROOT, SRC_ROOT, json_safe, write_json
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def resolve_result_dirs(output_root, preset, methods, results_dirs):
    if results_dirs:
        return [Path(d).expanduser().resolve() for d in results_dirs]
    base = Path(output_root).expanduser().resolve() / "outputs" / preset
    return [base / m for m in methods]


def load_rows(result_dirs):
    """
    Load and validate experimental results from multiple output directories into a unified DataFrame.
    
    Scans each result directory for pickled result files (.pkl.gz), validates them against their
    experiment configuration, and consolidates all results into a single DataFrame. Each result
    file represents one experimental run (specific subject, method, feedback budget K, and random
    seed). Invalid or stale results are skipped with warnings.
    
    The function performs two key validation steps:
    1. Checks for config_used.json to enable validity checking
    2. Uses is_done() to verify each result matches its declared experimental parameters
    
    Args:
        result_dirs: Iterable of Path objects, each pointing to an experiment output directory
                     Expected structure per directory:
                     - config_used.json: experiment configuration (optional but recommended)
                     - raw/*.pkl.gz: individual result files from experimental runs
    
    Returns:
        DataFrame where each row represents one experimental run with columns:
            Core identifiers:
            - source_dir: path to the result directory
            - experiment_preset: name of the experimental configuration
            - pid: participant/subject ID
            - K: feedback budget parameter
            - seed: random seed for this run
            - method, method_id: method identifier
            - method_name: human-readable method name
            
            Performance metrics:
            - macro_f1: overall macro-F1 score
            - macro_f1_query_classes: macro-F1 on query set classes only
            - macro_f1_subject_classes: macro-F1 on subject-specific classes
            
            Experimental metadata:
            - n_support, n_query: dataset sizes
            - elapsed_s: runtime in seconds
            - sampling_mode, K_mode: data sampling configuration
            - overlap_gap, K_max_support: additional sampling parameters
            - classes_in_support, classes_in_query: class distribution info
            - method_meta: method-specific metadata dictionary
        
        Returns empty DataFrame if no valid results found.
    
    Side effects:
        Prints warnings to stdout for:
        - Missing config_used.json files
        - Stale/invalid results that don't match configuration
        - Files that fail to load due to exceptions
    """
    import json
    import pandas as pd
    from personalization.io_utils import _pkl_load
    from personalization.runners import is_done
    from personalization.config import METHOD_DESCRIPTIVE_NAMES
    rows = []
    for d in result_dirs:
        cfg = None
        cfg_path = d / "config_used.json"
        if cfg_path.exists():
            with cfg_path.open() as f:
                cfg = json.load(f)
        else:
            print("[WARN] Missing config_used.json; skipping validity checks for", d)
        raw = d / "raw"
        if cfg is not None:
            cfg["RAW_DIR"] = str(raw)
        for f in sorted(raw.glob("*.pkl.gz")):
            try:
                r = _pkl_load(str(f))
                if cfg is not None and not is_done(int(r.get("pid")), int(r.get("K")), int(r.get("seed")), str(r.get("method")), cfg):
                    print("[WARN] Skipping stale/invalid result", f)
                    continue
                method_id = r.get("method")
                rows.append({
                    "source_dir": str(d), "experiment_preset": r.get("experiment_preset") or (cfg or {}).get("EXPERIMENT_PRESET"),
                    "pid": r.get("pid"), "K": r.get("K"),
                    "seed": r.get("seed"), "method": method_id, "method_id": method_id,
                    "method_name": r.get("method_name") or METHOD_DESCRIPTIVE_NAMES.get(str(method_id), str(method_id)),
                    "macro_f1": r.get("macro_f1"),
                    "macro_f1_query_classes": r.get("macro_f1_query_classes"),
                    "macro_f1_subject_classes": r.get("macro_f1_subject_classes"),
                    "n_support": r.get("n_support"), "n_query": r.get("n_query"),
                    "elapsed_s": r.get("elapsed_s"), "sampling_mode": r.get("sampling_mode"),
                    "K_mode": r.get("K_mode"), "overlap_gap": r.get("overlap_gap"),
                    "K_max_support": r.get("K_max_support"),
                    "classes_in_support": r.get("classes_in_support"),
                    "classes_in_query": r.get("classes_in_query"),
                    "method_meta": r.get("method_meta", {}),
                })
            except Exception as exc:
                print("[WARN] Could not load", f, exc)
    return pd.DataFrame(rows)


def summarize(df):
    """
    Compute multi-level statistical summaries of experimental results across subjects and methods.
    
    Performs a hierarchical aggregation pipeline that produces four complementary views of the data:
    1. Per-subject averages (across random seeds)
    2. Overall performance summaries (mean ± SE across subjects)
    3. Per-subject deltas relative to baseline B0
    4. Aggregate delta summaries (improvement over B0 with uncertainty)
    
    The function handles method name mapping, computes standard errors for statistical inference,
    and aligns baseline comparisons across subjects for personalization analysis.
    
    Args:
        df: DataFrame containing raw experimental results with required columns:
            - method: method identifier
            - method_name: human-readable method name (optional, used for labeling)
            - K: feedback budget parameter
            - pid: participant/subject identifier
            - seed: random seed for that run
            - macro_f1: primary performance metric
            - n_support, n_query: dataset size metrics (optional)
            - source_dir, experiment_preset: experiment metadata
    
    Returns:
        Tuple of four DataFrames (psub, summary, delta, delta_summary):
        
        psub: Per-subject statistics with columns:
            - macro_f1_mean_seeds: macro-F1 averaged over random seeds for each subject
            - n_seeds: number of seeds averaged
            - method_id, method_name: method identifiers
            - plus grouping keys (source_dir, experiment_preset, method, K, pid)
        
        summary: Aggregate performance summary with columns:
            - mean, std, count: statistics of macro_f1_mean_seeds across subjects
            - se: standard error (std / sqrt(count))
            - method_id, method_name: method identifiers
            - plus grouping keys (source_dir, experiment_preset, method, K)
        
        delta: Per-subject improvement over B0 baseline with columns:
            - delta_vs_B0: difference from B0's macro_f1_mean_seeds
            - B0_macro_f1: baseline performance for comparison
            - all columns from psub
        
        delta_summary: Aggregate delta statistics with same structure as summary but for delta_vs_B0
        
        All return empty DataFrames if input df is empty.
    """
    import pandas as pd
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    method_names = (df[["method", "method_name"]]
                    .dropna()
                    .drop_duplicates("method")
                    .set_index("method")["method_name"]
                    .to_dict())
    psub = (df.groupby(["source_dir", "experiment_preset", "method", "K", "pid"], as_index=False)
              .agg(macro_f1_mean_seeds=("macro_f1", "mean"),
                   n_seeds=("seed", "nunique"),
                   n_support=("n_support", "median"),
                   n_query=("n_query", "median")))
    psub["method_id"] = psub["method"]
    psub["method_name"] = psub["method"].map(method_names).fillna(psub["method"])
    summary = (psub.groupby(["source_dir", "experiment_preset", "method", "method_name", "K"])["macro_f1_mean_seeds"]
                  .agg(["mean", "std", "count"]).reset_index())
    summary["method_id"] = summary["method"]
    summary["se"] = summary["std"] / (summary["count"].clip(lower=1) ** 0.5)
    b0 = psub[psub["method"] == "B0"][["source_dir", "K", "pid", "macro_f1_mean_seeds"]]
    b0 = b0.rename(columns={"macro_f1_mean_seeds": "B0_macro_f1"})
    delta = psub.merge(b0, on=["source_dir", "K", "pid"], how="left")
    delta["delta_vs_B0"] = delta["macro_f1_mean_seeds"] - delta["B0_macro_f1"]
    delta_summary = (delta.dropna(subset=["delta_vs_B0"])
                       .groupby(["source_dir", "experiment_preset", "method", "method_name", "K"])["delta_vs_B0"]
                       .agg(["mean", "std", "count"]).reset_index())
    if not delta_summary.empty:
        delta_summary["method_id"] = delta_summary["method"]
        delta_summary["se"] = delta_summary["std"] / (delta_summary["count"].clip(lower=1) ** 0.5)
    return psub, summary, delta, delta_summary


def main():
    ap = argparse.ArgumentParser(description="Summarize BioPM personalization result directories.")
    ap.add_argument("--experiment_preset", default="main_contiguous_perclass")
    ap.add_argument("--methods", default="B0,M2,M3,M4,M5,M6")
    ap.add_argument("--output_root", default=os.environ.get("BIOPM_OUTPUT_ROOT", "."))
    ap.add_argument("--results_dirs", nargs="*", default=None)
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    result_dirs = resolve_result_dirs(args.output_root, args.experiment_preset, methods, args.results_dirs)
    out_dir = Path(args.out_dir or (Path(args.output_root).expanduser() / "outputs" / args.experiment_preset / "report"))
    tables = out_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    df = load_rows(result_dirs)
    df.to_csv(tables / "fold_results.csv", index=False)
    psub, summary, delta, delta_summary = summarize(df)
    psub.to_csv(tables / "per_subject_metrics.csv", index=False)
    summary.to_csv(tables / "metrics_summary.csv", index=False)
    summary.to_csv(tables / "feedback_curve.csv", index=False)
    delta.to_csv(tables / "personalization_gain_per_subject.csv", index=False)
    delta_summary.to_csv(tables / "personalization_gain_summary.csv", index=False)
    delta_summary.to_csv(tables / "method_comparison.csv", index=False)
    if not psub.empty:
        variance = (psub.groupby(["source_dir", "method", "K"])["macro_f1_mean_seeds"]
                      .agg(subject_std="std", subject_var="var", n_subjects="count").reset_index())
        variance.to_csv(tables / "variance_curve.csv", index=False)
    if not df.empty:
        timing = df.groupby(["source_dir", "method"])["elapsed_s"].agg(["count", "mean", "median", "max", "sum"]).reset_index()
        timing.to_csv(tables / "runtime_summary.csv", index=False)
    write_json(out_dir / "summary_manifest.json", {"result_dirs": [str(d) for d in result_dirs], "n_folds_loaded": len(df)})
    print("Saved report-ready CSVs to", tables)


if __name__ == "__main__":
    main()
