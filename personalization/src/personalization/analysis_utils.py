"""Reusable analysis helpers for the BioPM personalization pipeline.

These utilities load and summarize existing result files only. They never build
caches or train methods.
"""
import math
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from .runners import is_done, load_result


def lightweight_result_row(r):
    keys = [
        "pid", "K", "seed", "method", "macro_f1",
        "macro_f1_query_classes", "macro_f1_subject_classes",
        "n_support", "n_query", "elapsed_s", "method_meta",
        "sampling_mode", "K_mode", "overlap_gap", "K_max_support",
        "body_location", "npz_path", "classes_in_support", "classes_in_query",
        "support_window_content_s", "support_stride_budget_s", "support_elapsed_s",
    ]
    return {k: r.get(k) for k in keys}


def aggregate_valid_results(data, cfg, methods=None, light=True, require_complete=False):
    methods = list(methods or cfg.get("CPU_METHODS", []))
    rows, missing = [], []
    for method in methods:
        for pid in data["subjects"]:
            for K in cfg["K_VALUES"]:
                for seed in range(cfg["N_SEEDS"]):
                    if not is_done(pid, K, seed, method, cfg):
                        missing.append((method, int(pid), int(K), int(seed)))
                        continue
                    r = load_result(pid, K, seed, method, cfg)
                    rows.append(lightweight_result_row(r) if light else r)
    if missing and require_complete:
        raise RuntimeError(f"Missing {len(missing)} valid folds; set REQUIRE_COMPLETE=False for partial analysis")
    return pd.DataFrame(rows), missing


def subject_level_summary(df, metric="macro_f1"):
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    df_psub = (df.groupby(["method", "K", "pid"], as_index=False)
                 .agg(**{f"{metric}_mean_seeds": (metric, "mean")},
                      n_seeds=("seed", "nunique")))
    col = f"{metric}_mean_seeds"
    summary = (df_psub.groupby(["method", "K"])[col]
                     .agg(["mean", "std", "count"])
                     .reset_index())
    summary["se"] = summary["std"] / np.sqrt(summary["count"].clip(lower=1))
    return df_psub, summary


def timing_summary(df, warn_mean_s=300.0):
    if df.empty or "elapsed_s" not in df:
        print("[SKIP] No elapsed_s timing data available.")
        return pd.DataFrame()
    out = (df.groupby("method")["elapsed_s"]
             .agg(folds="count", mean_s="mean", median_s="median", max_s="max", total_s="sum")
             .reset_index())
    out["total_h"] = out["total_s"] / 3600.0
    print(out.sort_values("mean_s", ascending=False).to_string(index=False))
    slow = out[out["mean_s"] > warn_mean_s]
    if len(slow):
        print(f"[WARN] Methods above mean runtime threshold ({warn_mean_s}s): {slow['method'].tolist()}")
    return out
