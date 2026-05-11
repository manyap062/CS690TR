#!/usr/bin/env python3
from __future__ import annotations

import contextlib
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

KEPT_METHODS = ["B0", "M2", "M3", "M4", "M5", "M6"]
PRESETS = ["main_contiguous_perclass", "random_total", "natural_total"]


def parse_int_list(value):
    if value is None or value == "":
        return None
    return [int(x.strip()) for x in str(value).split(",") if x.strip()]


def json_safe(obj):
    try:
        import numpy as np
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
    except Exception:
        pass
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(json_safe(obj), f, indent=2, sort_keys=True)


def load_yaml_overrides(path):
    if path is None:
        return {}
    import yaml
    p = Path(path).expanduser()
    if not p.is_absolute():
        candidate = PROJECT_ROOT / p
        if candidate.exists():
            p = candidate
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open() as f:
        obj = yaml.safe_load(f) or {}
    if not isinstance(obj, dict):
        raise ValueError(f"Config file must contain a mapping: {p}")
    return obj


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             text=True, capture_output=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def package_versions():
    versions = {"python": sys.version.replace("\n", " ")}
    for name in ["numpy", "pandas", "sklearn", "scipy"]:
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[name] = None
    return versions


class Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()
    def flush(self):
        for stream in self.streams:
            stream.flush()


@contextlib.contextmanager
def tee_stdout(log_path):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as f:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = Tee(old_out, f)
        sys.stderr = Tee(old_err, f)
        try:
            yield
        finally:
            sys.stdout = old_out
            sys.stderr = old_err


def build_run_cfg(experiment_preset, method, smoke, data_root, output_root, config_path=None, features_path=None):
    from personalization.config import build_cfg, make_derived_paths, validate_cfg
    overrides = load_yaml_overrides(config_path)
    if features_path:
        overrides["FEATURES_PATH"] = features_path
    data_root = os.path.abspath(os.path.expanduser(data_root or os.environ.get("BIOPM_DATA_ROOT", "data")))
    output_root = os.path.abspath(os.path.expanduser(output_root or os.environ.get("BIOPM_OUTPUT_ROOT", ".")))
    cfg = build_cfg(experiment_preset=experiment_preset, apply_smoke_config=smoke,
                    overrides=overrides, data_root=data_root, output_root=output_root,
                    create_dirs=False)
    cfg["CPU_METHODS"] = [method]
    cfg["OUTPUT_ROOT"] = output_root
    cfg["OUTPUT_DIR"] = os.path.join(output_root, "outputs", experiment_preset, method)
    cfg = make_derived_paths(cfg, create=True)
    cfg["RESUME"] = True
    validate_cfg(cfg)
    return cfg


def selected_grid(data, cfg, subjects_arg=None, seeds_arg=None, k_values_arg=None, smoke=False):
    subjects = parse_int_list(subjects_arg)
    seeds = parse_int_list(seeds_arg)
    k_values = parse_int_list(k_values_arg)
    if smoke:
        subjects = subjects or list(data["subjects"][:2])
        seeds = seeds or [0]
        k_values = k_values or [min(cfg["K_VALUES"]), max(cfg["K_VALUES"])]
    else:
        subjects = subjects or list(data["subjects"])
        seeds = seeds or list(range(cfg["N_SEEDS"]))
        k_values = k_values or list(cfg["K_VALUES"])
    return [int(x) for x in subjects], [int(x) for x in k_values], [int(x) for x in seeds]


def ensure_caches_for_selection(data, cfg, subjects, seeds):
    from personalization.cache import build_cache_entry, load_cache, save_cache
    stats = {"built": 0, "skipped": 0, "failed": 0}
    for pid in subjects:
        for seed in seeds:
            try:
                load_cache(int(pid), int(seed), cfg)
                stats["skipped"] += 1
                continue
            except Exception:
                pass
            try:
                entry = build_cache_entry(int(pid), int(seed), data, cfg)
                if cfg.get("CACHE_TO_DISK", True):
                    save_cache(entry, int(pid), int(seed), cfg)
                stats["built"] += 1
            except Exception as exc:
                stats["failed"] += 1
                print(f"[CACHE ERROR] pid={pid} seed={seed}: {exc}")
    if stats["failed"]:
        raise RuntimeError(f"Cache build failed for {stats['failed']} selected pid/seed entries.")
    return stats


def prebuild_b0_for_method(method, data, cfg, subjects, seeds):
    if method not in {"B0", "M2", "M4", "M6"}:
        return {"prebuilt": False}
    from personalization.b0_cache import get_or_train_b0_model, get_or_compute_b0_probs
    from personalization.cache import load_cache
    model_done = 0
    prob_done = 0
    for pid in subjects:
        get_or_train_b0_model(pid, data, cfg)
        model_done += 1
        if method in {"B0", "M2", "M6"}:
            for seed in seeds:
                cache = load_cache(pid, seed, cfg)
                get_or_compute_b0_probs(cache, data, cfg)
                prob_done += 1
    return {"prebuilt": True, "models": model_done, "probs": prob_done}


def completion_summary(data, cfg, methods, subjects=None, k_values=None, seeds=None):
    from personalization.runners import is_done
    rows = []
    subjects = list(subjects) if subjects is not None else list(data["subjects"])
    k_values = list(k_values) if k_values is not None else list(cfg["K_VALUES"])
    seeds = list(seeds) if seeds is not None else list(range(cfg["N_SEEDS"]))
    for method in methods:
        done = 0
        missing = 0
        for pid in subjects:
            for K in k_values:
                for seed in seeds:
                    if is_done(int(pid), int(K), int(seed), method, cfg):
                        done += 1
                    else:
                        missing += 1
        rows.append({"method": method, "done": done, "missing": missing})
    return rows


def base_manifest(method, cfg, subjects, k_values, seeds, n_workers=None, smoke=False, command=None):
    return {
        "method": method,
        "experiment_preset": cfg.get("EXPERIMENT_PRESET"),
        "output_dir": cfg.get("OUTPUT_DIR"),
        "data_root": cfg.get("DATA_ROOT"),
        "features_path": cfg.get("FEATURES_PATH"),
        "npz_path": cfg.get("NPZ_PATH"),
        "subjects": [int(x) for x in subjects],
        "k_values": [int(x) for x in k_values],
        "seeds": [int(x) for x in seeds],
        "n_workers": n_workers,
        "smoke": bool(smoke),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_executable": sys.executable,
        "package_versions": package_versions(),
        "git_commit": git_commit(),
        "command": command or sys.argv,
        "start_time": datetime.now().isoformat(),
    }
