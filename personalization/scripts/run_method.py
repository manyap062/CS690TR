#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from _common import (KEPT_METHODS, PRESETS, base_manifest, build_run_cfg,
                     completion_summary, ensure_caches_for_selection,
                     prebuild_b0_for_method, selected_grid, tee_stdout, write_json)


def main():
    ap = argparse.ArgumentParser(description="Run one kept BioPM personalization method.")
    ap.add_argument("--method", required=True, choices=KEPT_METHODS)
    ap.add_argument("--experiment_preset", default=os.environ.get("EXPERIMENT_PRESET", "main_contiguous_perclass"), choices=PRESETS)
    ap.add_argument("--data_root", default=os.environ.get("BIOPM_DATA_ROOT", "data"))
    ap.add_argument("--output_root", default=os.environ.get("BIOPM_OUTPUT_ROOT", "."))
    ap.add_argument("--features_path", default=os.environ.get("BIOPM_FEATURES_PATH"),
                    help="Path to preprocessed BioPM features .npz from the upstream preprocessing module")
    ap.add_argument("--config", default="config/default_config.yaml")
    ap.add_argument("--n_workers", type=int, default=int(os.environ.get("N_WORKERS", "1")))
    ap.add_argument("--subjects", default=None, help="Comma-separated PIDs, e.g. 1,2,3")
    ap.add_argument("--seeds", default=None, help="Comma-separated seeds")
    ap.add_argument("--k_values", default=None, help="Comma-separated K values")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--require_complete", action="store_true")
    args = ap.parse_args()

    from personalization.data import load_data
    from personalization.methods import METHOD_REGISTRY
    from personalization.runners import run_method, run_method_parallel

    cfg = build_run_cfg(args.experiment_preset, args.method, args.smoke, args.data_root, args.output_root, args.config, features_path=args.features_path)
    data = load_data(cfg)
    subjects, k_values, seeds = selected_grid(data, cfg, args.subjects, args.seeds, args.k_values, args.smoke)
    manifest = base_manifest(args.method, cfg, subjects, k_values, seeds, args.n_workers, args.smoke)
    write_json(Path(cfg["OUTPUT_DIR"]) / "config_used.json", cfg)
    write_json(Path(cfg["OUTPUT_DIR"]) / "run_metadata.json", manifest)

    with tee_stdout(cfg["LOG_PATH"]):
        print("=" * 80)
        print("BioPM personalization method run")
        print("method:", args.method)
        print("preset:", args.experiment_preset)
        print("output:", cfg["OUTPUT_DIR"])
        print("features:", cfg.get("FEATURES_PATH"))
        print("subjects:", subjects)
        print("K:", k_values)
        print("seeds:", seeds)
        print("workers:", args.n_workers)
        print("=" * 80)
        t0 = time.time()
        cache_stats = ensure_caches_for_selection(data, cfg, subjects, seeds)
        print("Cache stats:", cache_stats)
        b0_stats = prebuild_b0_for_method(args.method, data, cfg, subjects, seeds)
        print("B0 prebuild stats:", b0_stats)
        runner = run_method_parallel if args.n_workers and args.n_workers > 1 else run_method
        if runner is run_method_parallel:
            stats = runner(args.method, data, cfg, METHOD_REGISTRY, subjects=subjects,
                           K_values=k_values, seeds=seeds, n_workers=args.n_workers)
        else:
            stats = runner(args.method, data, cfg, METHOD_REGISTRY, subjects=subjects,
                           K_values=k_values, seeds=seeds)
        elapsed = time.time() - t0
        completion = completion_summary(data, cfg, [args.method], subjects, k_values, seeds)
        print("Run stats:", stats)
        print("Completion:", completion)
        print("Elapsed seconds:", elapsed)

    manifest.update({"end_time": __import__("datetime").datetime.now().isoformat(),
                     "elapsed_s": elapsed, "run_stats": stats,
                     "completion": completion, "cache_stats": cache_stats,
                     "b0_prebuild_stats": b0_stats})
    write_json(Path(cfg["OUTPUT_DIR"]) / "run_metadata.json", manifest)
    write_json(Path(cfg["TABLE_DIR"]) / "completion_summary.json", completion)
    if args.require_complete and completion and completion[0]["missing"] > 0:
        raise SystemExit(f"Required complete results, but missing={completion[0]['missing']}")


if __name__ == "__main__":
    main()
