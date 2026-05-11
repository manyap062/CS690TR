"""Configuration helpers for the BioPM personalization pipeline.

The public method surface is intentionally limited to B0, M2, M3, M4, M5, and
M6. The scientific defaults preserve the original modular pipeline: LOSO,
fixed-query/nested-support, overlap exclusion, frozen BioPM embeddings, and
query-class macro-F1.
"""
from __future__ import annotations

import os
from copy import deepcopy

KEPT_METHODS = ["B0", "M2", "M3", "M4", "M5", "M6"]
CPU_METHODS = KEPT_METHODS.copy()
ACTIVITY_NAMES = {
    0: "Lying", 1: "Sitting", 2: "Standing", 3: "Slow Walk",
    4: "Mod. Walk", 5: "Brisk Walk", 6: "Asc. Stairs", 7: "Desc. Stairs",
    8: "Cycling", 9: "Running", 10: "Jumping", 11: "Rowing",
}

REMAP_4CLASS = {
    0: 0, 1: 0,  # sedentary
    2: 1, 3: 1,  # light
    4: 2, 5: 2, 7: 2, 8: 2, 11: 2,  # moderate
    6: 3, 9: 3, 10: 3,  # vigorous
}

REMAP_2CLASS = {c: (0 if c in (0, 1, 2) else 1) for c in range(12)}

METHOD_COLORS = {
    "B0": "#888888", "M2": "#ff7f0e", "M3": "#2ca02c",
    "M4": "#d62728", "M5": "#9467bd", "M6": "#8c564b",
}
METHOD_LABELS = {
    "B0": "B0 Source-only LR",
    "M2": "M2 Hybrid B0+NCM",
    "M3": "M3 Support LR",
    "M4": "M4 Weight Imprint",
    "M5": "M5 Label Spreading",
    "M6": "M6 Pseudo-label LR",
}

METHOD_DESCRIPTIVE_NAMES = {
    "B0": "Source-only logistic regression",
    "M2": "B0 plus NCM/prototype probability blending",
    "M3": "Support-only logistic regression",
    "M4": "Weight imprinting with source LR weights and support prototypes",
    "M5": "Transductive label spreading",
    "M6": "B0 pseudo-label self-training logistic regression",
}
METHOD_STYLES = {"B0": "--", "M2": "-", "M3": "-", "M4": "-", "M5": "-", "M6": "-"}

EXPERIMENT_PRESETS = {
    "main_contiguous_perclass": {
        "EXPERIMENT_NAME": "main_contiguous_perclass",
        "SAMPLING_MODE": "contiguous",
        "K_MODE": "per_class",
        "OUTPUT_SUBDIR": os.path.join("outputs", "main_contiguous_perclass"),
    },
    "random_total": {
        "EXPERIMENT_NAME": "random_total",
        "SAMPLING_MODE": "random",
        "K_MODE": "total",
        "OUTPUT_SUBDIR": os.path.join("outputs", "random_total"),
    },
    "natural_total": {
        "EXPERIMENT_NAME": "natural_total",
        "SAMPLING_MODE": "natural",
        "K_MODE": "total",
        "OUTPUT_SUBDIR": os.path.join("outputs", "natural_total"),
    },
}


def make_derived_paths(cfg, create=True):
    cfg = deepcopy(cfg)
    cfg["CACHE_DIR"] = os.path.join(cfg["OUTPUT_DIR"], "cache")
    cfg["B0_CACHE_DIR"] = os.path.join(cfg["OUTPUT_DIR"], "b0_cache")
    cfg["RAW_DIR"] = os.path.join(cfg["OUTPUT_DIR"], "raw")
    cfg["FIG_DIR"] = os.path.join(cfg["OUTPUT_DIR"], "figures")
    cfg["TABLE_DIR"] = os.path.join(cfg["OUTPUT_DIR"], "tables")
    cfg["LOG_PATH"] = os.path.join(cfg["OUTPUT_DIR"], "experiment_log.txt")
    cfg["AGG_CSV"] = os.path.join(cfg["OUTPUT_DIR"], "results_aggregated.csv")
    cfg["NORM_PKL"] = os.path.join(cfg["OUTPUT_DIR"], "normalisation_params.pkl.gz")
    if create:
        for key in ["OUTPUT_DIR", "CACHE_DIR", "B0_CACHE_DIR", "RAW_DIR", "FIG_DIR", "TABLE_DIR"]:
            os.makedirs(cfg[key], exist_ok=True)
    return cfg

_make_derived_paths = make_derived_paths


def base_cfg(data_root, output_root):
    default_features_path = os.path.join(data_root, "features", "biopm_features.npz")
    return {
        "FEATURES_PATH": default_features_path,
        "NPZ_PATH": default_features_path,  # backward-compatible internal alias
        "FEATURES_KEY": "features",
        "LABELS_KEY": "labels",
        "PIDS_KEY": "pids",
        "OUTPUT_DIR": os.path.join(output_root, "outputs", "main_contiguous_perclass"),
        "BODY_LOCATION": "LeftWrist",
        "K_VALUES": [1, 2, 3, 4, 5, 6],
        "K_MAX_SUPPORT": 6,
        "OVERLAP_GAP": 1,
        "N_SEEDS": 5,
        "CPU_METHODS": KEPT_METHODS.copy(),
        "SAMPLING_MODE": "contiguous",
        "K_MODE": "per_class",
        "USE_GRAVITY": True,
        "LABEL_GRANULARITY": 12,
        "B0_FIXED_C": 1.0,
        "B0_USE_CV": False,
        "B0_C_GRID": [0.001, 0.01, 0.1, 1.0, 10.0],
        "B0_CV_FOLDS": 5,
        "M2_LAMBDAS": [0.0, 0.25, 0.5, 0.75, 1.0],
        "M3_C_VALUES": [0.001, 0.01, 0.1, 1.0],
        "M5_K_NEIGHBORS": 7,
        "M5_ALPHA": 0.2,
        "M6_CONFIDENCE_THRESHOLD": 0.9,
        "M6_C_VALUES": [0.001, 0.01, 0.1, 1.0],
        "LR_MAX_ITER": 2000,
        "LR_SOLVER": "lbfgs",
        "LR_MULTI_CLASS": "multinomial",
        "CACHE_TO_DISK": True,
        "CACHE_COMPRESS": True,
        "RESUME": True,
        "GLOBAL_SEED": 42,
        "EXPECTED_D": 1028,
    }


def apply_experiment_preset(cfg, preset_name):
    if preset_name not in EXPERIMENT_PRESETS:
        raise ValueError(f"Unknown EXPERIMENT_PRESET={preset_name!r}. Choose one of {sorted(EXPERIMENT_PRESETS)}")
    cfg = deepcopy(cfg)
    preset = EXPERIMENT_PRESETS[preset_name]
    output_root = cfg.get("OUTPUT_ROOT") or os.path.dirname(os.path.dirname(cfg.get("OUTPUT_DIR", "."))) or "."
    cfg["EXPERIMENT_NAME"] = preset["EXPERIMENT_NAME"]
    cfg["EXPERIMENT_PRESET"] = preset_name
    cfg["SAMPLING_MODE"] = preset["SAMPLING_MODE"]
    cfg["K_MODE"] = preset["K_MODE"]
    cfg["OUTPUT_DIR"] = os.path.join(output_root, preset["OUTPUT_SUBDIR"])
    return cfg


def apply_smoke_config(cfg):
    cfg = deepcopy(cfg)
    cfg["N_SEEDS"] = 1
    cfg["K_VALUES"] = [1, 6]
    cfg["K_MAX_SUPPORT"] = 6
    cfg["CPU_METHODS"] = ["B0", "M2"]
    return cfg


def validate_cfg(cfg):
    if not cfg.get("K_VALUES") or min(cfg["K_VALUES"]) < 1:
        raise ValueError("K_VALUES must contain positive support budgets; K=0 is not supported for all kept methods.")
    if cfg["K_MAX_SUPPORT"] != max(cfg["K_VALUES"]):
        raise ValueError("K_MAX_SUPPORT must equal max(K_VALUES).")
    if cfg["SAMPLING_MODE"] not in {"contiguous", "random", "natural"}:
        raise ValueError("SAMPLING_MODE must be contiguous, random, or natural.")
    if cfg["K_MODE"] not in {"per_class", "total"}:
        raise ValueError("K_MODE must be per_class or total.")
    invalid = set(cfg.get("CPU_METHODS", [])) - set(KEPT_METHODS)
    if invalid:
        raise ValueError(f"Unsupported CPU methods in personalization module: {sorted(invalid)}")
    return True


def build_cfg(experiment_preset="main_contiguous_perclass", apply_smoke_config=False,
              overrides=None, data_root=None, output_root=None, create_dirs=True):
    data_root = os.path.abspath(os.path.expanduser(data_root or os.environ.get("BIOPM_DATA_ROOT", "data")))
    output_root = os.path.abspath(os.path.expanduser(output_root or os.environ.get("BIOPM_OUTPUT_ROOT", ".")))
    cfg = base_cfg(data_root, output_root)
    cfg["DATA_ROOT"] = data_root
    cfg["OUTPUT_ROOT"] = output_root
    cfg = apply_experiment_preset(cfg, experiment_preset)
    if overrides:
        cfg.update(deepcopy(overrides))
    features_path = cfg.get("FEATURES_PATH") or cfg.get("NPZ_PATH")
    features_path = os.path.abspath(os.path.expanduser(features_path))
    cfg["FEATURES_PATH"] = features_path
    cfg["NPZ_PATH"] = features_path
    if apply_smoke_config:
        cfg = globals()["apply_smoke_config"](cfg)
    cfg = make_derived_paths(cfg, create=create_dirs)
    validate_cfg(cfg)
    return cfg
