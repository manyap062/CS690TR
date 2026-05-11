#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from _common import KEPT_METHODS, PRESETS


def main():
    ap = argparse.ArgumentParser(description="Run a tiny smoke test for kept methods.")
    ap.add_argument("--methods", default=",".join(KEPT_METHODS))
    ap.add_argument("--experiment_preset", default=os.environ.get("EXPERIMENT_PRESET", "main_contiguous_perclass"), choices=PRESETS)
    ap.add_argument("--data_root", default=os.environ.get("BIOPM_DATA_ROOT", "data"))
    ap.add_argument("--output_root", default=os.environ.get("BIOPM_OUTPUT_ROOT", "."))
    ap.add_argument("--features_path", default=os.environ.get("BIOPM_FEATURES_PATH"),
                    help="Path to preprocessed BioPM features .npz from the upstream preprocessing module")
    ap.add_argument("--n_workers", type=int, default=1)
    args = ap.parse_args()
    script = Path(__file__).resolve().parent / "run_all_methods.py"
    cmd = [sys.executable, str(script), "--methods", args.methods,
           "--experiment_preset", args.experiment_preset,
           "--data_root", args.data_root, "--output_root", args.output_root,
           "--n_workers", str(args.n_workers), "--smoke"]
    if args.features_path:
        cmd.extend(["--features_path", args.features_path])
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
