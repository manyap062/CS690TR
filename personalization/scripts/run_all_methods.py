#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from _common import KEPT_METHODS, PRESETS


def main():
    ap = argparse.ArgumentParser(description="Run all kept CPU methods sequentially, each in its own output directory.")
    ap.add_argument("--methods", default=",".join(KEPT_METHODS), help="Comma-separated subset of kept methods")
    ap.add_argument("--experiment_preset", default=os.environ.get("EXPERIMENT_PRESET", "main_contiguous_perclass"), choices=PRESETS)
    ap.add_argument("--data_root", default=os.environ.get("BIOPM_DATA_ROOT", "data"))
    ap.add_argument("--output_root", default=os.environ.get("BIOPM_OUTPUT_ROOT", "."))
    ap.add_argument("--features_path", default=os.environ.get("BIOPM_FEATURES_PATH"),
                    help="Path to preprocessed BioPM features .npz from the upstream preprocessing module")
    ap.add_argument("--config", default="config/default_config.yaml")
    ap.add_argument("--n_workers", type=int, default=int(os.environ.get("N_WORKERS", "1")))
    ap.add_argument("--subjects", default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--k_values", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = sorted(set(methods) - set(KEPT_METHODS))
    if bad:
        raise SystemExit(f"Unsupported methods in clean pipeline: {bad}")
    script = Path(__file__).resolve().parent / "run_method.py"
    for method in methods:
        cmd = [sys.executable, str(script), "--method", method,
               "--experiment_preset", args.experiment_preset,
               "--data_root", args.data_root, "--output_root", args.output_root,
               "--config", args.config, "--n_workers", str(args.n_workers)]
        if args.features_path:
            cmd.extend(["--features_path", args.features_path])
        if args.smoke:
            cmd.append("--smoke")
        for opt in ["subjects", "seeds", "k_values"]:
            val = getattr(args, opt)
            if val:
                cmd.extend(["--" + opt, val])
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
