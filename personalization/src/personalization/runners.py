import os
import time
import traceback
import logging
from copy import deepcopy
from datetime import datetime

import numpy as np

from .io_utils import _pkl_save, _pkl_load
from .metrics import _macro_f1
from .cache import get_or_build_cache, _slim_data_for_workers
from .samplers import extract_support_for_K
from .config import METHOD_DESCRIPTIVE_NAMES

DATA = None  # Optional interactive convenience binding; pass data explicitly when possible.

def _result_ext(cfg):
    return ".pkl.gz"  # always compressed for results

def result_path(pid, K, seed, method, cfg):
    """Deterministic result file path for (pid, K, seed, method)."""
    return os.path.join(
        cfg["RAW_DIR"],
        f"pid{pid:02d}_K{K:02d}_seed{seed:02d}_{method}.pkl.gz"
    )

# Method-defining config keys saved with every result. This prevents
# RESUME=True from silently reusing stale folds after hyperparameter changes.
_METHOD_CONFIG_KEYS = {
    "B0": ["B0_FIXED_C", "B0_USE_CV", "B0_C_GRID", "B0_CV_FOLDS",
           "LR_MAX_ITER", "LR_SOLVER", "LR_MULTI_CLASS"],
    "M2": ["M2_LAMBDAS", "B0_FIXED_C", "B0_USE_CV", "B0_C_GRID", "B0_CV_FOLDS",
           "LR_MAX_ITER", "LR_SOLVER", "LR_MULTI_CLASS"],
    "M3": ["M3_C_VALUES", "LR_MAX_ITER", "LR_SOLVER", "LR_MULTI_CLASS"],
    "M4": ["B0_FIXED_C", "B0_USE_CV", "LR_MAX_ITER", "LR_SOLVER", "LR_MULTI_CLASS"],
    "M5": ["M5_K_NEIGHBORS", "M5_ALPHA"],
    "M6": ["M6_CONFIDENCE_THRESHOLD", "M6_C_VALUES", "B0_FIXED_C", "B0_USE_CV",
           "B0_C_GRID", "B0_CV_FOLDS", "LR_MAX_ITER", "LR_SOLVER", "LR_MULTI_CLASS"],
}

def method_config_fingerprint(method, cfg):
    """Return method-specific config fingerprint for stale-result detection."""
    return {k: deepcopy(cfg.get(k)) for k in _METHOD_CONFIG_KEYS.get(method, [])}

def _method_config_matches(result, method, cfg):
    expected = method_config_fingerprint(method, cfg)
    got = result.get("method_config_fingerprint")
    if got is None:
        # Backward-compatible fallback for old results: only methods with no
        # method-specific hyperparameters can be safely accepted without this field.
        return expected == {}
    return got == expected

def is_done(pid, K, seed, method, cfg):
    """True if file exists AND config matches. Returns False
    on mismatch so RESUME=True recomputes mismatched folds."""
    p = result_path(pid, K, seed, method, cfg)
    if not (os.path.isfile(p) and os.path.getsize(p) > 0): return False
    try:
        r = _pkl_load(p)
        base_ok = (
            r.get("label_granularity") == cfg["LABEL_GRANULARITY"] and
            r.get("use_gravity")       == cfg["USE_GRAVITY"]       and
            r.get("sampling_mode")     == cfg["SAMPLING_MODE"]     and
            r.get("K_mode")            == cfg["K_MODE"]            and
            r.get("overlap_gap")       == cfg.get("OVERLAP_GAP", 1)   and
            r.get("K_max_support")     == cfg.get(
                "K_MAX_SUPPORT", max(cfg["K_VALUES"]))                 and
            r.get("body_location")     == cfg.get("BODY_LOCATION", "") and
            r.get("npz_path")          == cfg["NPZ_PATH"]
        )
        if not base_ok:
            return False
        # B0-dependent methods must match the fixed-C/cache regime; this
        # prevents pre-optimization CV-based B0/M2/M6 results from being reused.
        if method in ("B0", "M2", "M4", "M6"):
            if not (
                r.get("B0_FIXED_C") == cfg.get("B0_FIXED_C") and
                r.get("B0_USE_CV")  == cfg.get("B0_USE_CV", False)
            ):
                return False
        return _method_config_matches(r, method, cfg)
    except Exception:
        return False

def save_result(result, pid, K, seed, method, cfg):
    """Save per-fold result dict to disk (always gzip-compressed)."""
    p = result_path(pid, K, seed, method, cfg)
    _pkl_save(result, p, compress=True)

def load_result(pid, K, seed, method, cfg):
    """Load per-fold result dict from disk."""
    p = result_path(pid, K, seed, method, cfg)
    return _pkl_load(p)

def delete_method_results(method, cfg, confirm=True):
    """
    Delete all result files for a specific method.
    Use this before re-running a single method (e.g., after a bug fix).
    Set confirm=False to skip the interactive prompt.
    """
    pattern = os.path.join(cfg["RAW_DIR"], f"pid*_{method}.pkl.gz")
    import glob
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No result files found for method={method}.")
        return
    print(f"Found {len(files)} result files for method={method}.")
    if confirm:
        ans = input("Delete all? (yes/no): ").strip().lower()
        if ans != "yes":
            print("Aborted.")
            return
    for f in files:
        os.remove(f)
    print(f"Deleted {len(files)} files for method={method}.")

def list_completed_folds(cfg, data=None):
    """
    Return dict {method: n_valid_completed} for all methods.
    Uses is_done() so stale or mismatched result files are not counted.
    """
    data = data if data is not None else DATA
    if data is None:
        raise ValueError("list_completed_folds requires data or runners.DATA to be set")
    all_methods = list(cfg.get("CPU_METHODS", []))
    counts = {}
    for method in all_methods:
        counts[method] = sum(
            is_done(pid, K, seed, method, cfg)
            for pid in data["subjects"]
            for K in cfg["K_VALUES"]
            for seed in range(cfg["N_SEEDS"])
        )
    total_expected = (len(data["subjects"]) *
                      len(cfg["K_VALUES"]) *
                      cfg["N_SEEDS"])
    print(f"Expected folds per method: {total_expected}")
    print(f"{'Method':<8} {'Done':>6} {'%':>6}")
    print("-" * 24)
    for m, n in counts.items():
        pct = 100 * n / total_expected if total_expected > 0 else 0
        print(f"  {m:<6} {n:>6}  {pct:>5.1f}%")
    return counts

def run_fold(pid, K, seed, method, data, cfg, method_registry):
    """
    Run one (pid, K, seed, method) fold.

    Two-level architecture:
        OUTER: load (or build) the cache entry for (pid, K, seed).
               Cache holds split + normalised features — shared by all methods.
        INNER: call the method function with the cached inputs.
               One method error never affects another method's result.

    Parameters
    ----------
    pid    : subject ID (1-based)
    K      : feedback budget (windows per class)
    seed   : random seed
    method : method name string (key in method_registry)
    data   : DATA dict from Block 3
    cfg    : CFG dict (can be a per-ablation copy)
    method_registry : dict mapping method name to (callable, device)

    Returns
    -------
    result dict if successful, None if failed.
    """
    # ── Resume check ──────────────────────────────────────────────────────
    if cfg.get("RESUME", True) and is_done(pid, K, seed, method, cfg):
        return None   # already done — skip silently

    # ── OUTER LEVEL: load or build cache ─────────────────────────────────
    try:
        cache = get_or_build_cache(pid, seed, data, cfg)
    except ValueError as ve:
        # Config mismatch — do not run, surface the error clearly
        msg = f"Cache config mismatch pid={pid} K={K} seed={seed}: {ve}"
        _get_logger(cfg).error(msg)
        print(f"  [CONFIG ERROR] {msg}")
        return None
    except Exception as e:
        msg = f"Cache build failed pid={pid} K={K} seed={seed}: {e}"
        _get_logger(cfg).error(msg)
        print(f"  [CACHE ERROR] {msg}")
        return None

    # ── Extract K-specific support via shared helper ─────────────────
    _sup_idx, _sup_Xz, _sup_Xl2, _sup_y = extract_support_for_K(
        cache, K, cfg)
    support_classes = (sorted(np.unique(_sup_y).tolist())
                       if len(_sup_y) > 0 else [])
    all_classes = data["classes"]
    n_support_per_class = {
        int(cls): int(np.sum(_sup_y == cls))
        for cls in all_classes
    }
    cache = {
        **cache, "K": K,
        "support_idx":  _sup_idx,
        "support_X_z":  _sup_Xz,
        "support_X_l2": _sup_Xl2,
        "support_y":    _sup_y,
        "meta": {
            **cache["meta"],
            "K": K,
            "n_support": len(_sup_y),
            "classes_in_support": support_classes,
            "n_classes_in_subject": len(cache["meta"]["classes_in_subject"]),
            "n_support_per_class": n_support_per_class,
        },
    }
    # ── INNER LEVEL: run method ───────────────────────────────────────────
    fn, device = method_registry[method]
    t0 = time.time()
    try:
        pred_labels, pred_probs, method_meta = fn(cache, data, cfg, device)
    except Exception as e:
        msg = (
            f"Method {method} failed "
            f"pid={pid} K={K} seed={seed}: {e}\n"
            f"{traceback.format_exc()}")
        _get_logger(cfg).error(msg)
        print(f"  [METHOD ERROR] method={method} pid={pid} "
              f"K={K} seed={seed}: {e}")
        return None   # ← THIS METHOD FAILED; loop continues for next method

    elapsed = time.time() - t0

    # ── Metrics ───────────────────────────────────────────────────────────
    query_y     = cache["query_y"]
    eval_classes_query   = sorted(np.unique(query_y).tolist())
    eval_classes_subject = cache["meta"]["classes_in_subject"]
    mf1         = _macro_f1(query_y, pred_labels,
                            labels=eval_classes_query)
    mf1_subject = _macro_f1(query_y, pred_labels,
                            labels=eval_classes_subject)
    eval_classes = eval_classes_query

    # ── Build result dict (all raw outputs saved) ─────────────────────────
    result = {
        # Identification
        "pid":           pid, "K": K, "seed": seed,
        "method":        method,
        "method_id":      method,
        "method_name":    METHOD_DESCRIPTIVE_NAMES.get(method, method),
        "experiment_preset": cfg.get("EXPERIMENT_PRESET", cfg.get("EXPERIMENT_NAME")),
        "body_location": cfg["BODY_LOCATION"],
        "features_path": cfg.get("FEATURES_PATH"),
        "npz_path":      cfg["NPZ_PATH"],
        "B0_FIXED_C":   cfg.get("B0_FIXED_C"),
        "B0_USE_CV":    cfg.get("B0_USE_CV", False),
        "method_config_fingerprint": method_config_fingerprint(method, cfg),
        "timestamp":     datetime.now().isoformat(),

        # Ablation flags (self-documenting)
        "sampling_mode":      cfg["SAMPLING_MODE"],
        "K_mode":             cfg["K_MODE"],
        "use_gravity":        cfg["USE_GRAVITY"],
        "label_granularity":  cfg["LABEL_GRANULARITY"],

        # Raw predictions (compute any metric later)
        "pred_labels":  pred_labels,         # (n_query,)
        "pred_probs":   pred_probs,           # (n_query, n_classes)
        "true_labels":  query_y,             # (n_query,)
        "all_classes":  all_classes,

        # Index traceability
        "support_idx":  cache["support_idx"],
        "query_idx":    cache["query_idx"],

        # Subject metadata
        "n_support":             cache["meta"]["n_support"],
        "n_query":               cache["meta"]["n_query"],
        "classes_in_subject":    cache["meta"]["classes_in_subject"],
        "n_classes_in_subject":  cache["meta"]["n_classes_in_subject"],
        "n_support_per_class":   cache["meta"]["n_support_per_class"],

        # Pre-computed metrics (for quick aggregation)
        "macro_f1":                  mf1,
        "macro_f1_query_classes":    mf1,
        "macro_f1_subject_classes":  mf1_subject,
        "eval_classes":              eval_classes_query,
        "classes_in_query":          eval_classes_query,

        "K_max_support":           cfg.get("K_MAX_SUPPORT", max(cfg["K_VALUES"])),
        "body_location":           cfg.get("BODY_LOCATION", ""),
        "overlap_gap":             cfg.get("OVERLAP_GAP", 1),
        "n_excluded_overlap":      cache["meta"].get("n_excluded_overlap", 0),
        # classes_in_support: computed from ACTUAL support_y,
        # not classes_in_subject (which may include absent classes
        # in natural/total-budget modes).
        "classes_in_support":      sorted(np.unique(cache["support_y"]).tolist()),
        "support_window_content_s": cache["meta"]["n_support"] * 10,
        "support_stride_budget_s":  cache["meta"]["n_support"] * 5,
        "support_elapsed_s":        (
            (cache["meta"]["n_support"] - 1) * 5 + 10
            if cfg.get("SAMPLING_MODE") == "natural"
               and cache["meta"]["n_support"] > 0
            else None
        ),

        "method_meta":  method_meta,
        "elapsed_s":    elapsed,
    }

    save_result(result, pid, K, seed, method, cfg)
    _get_logger(cfg).info(
        f"pid={pid:02d} K={K:02d} seed={seed} method={method:<4s} | "
        f"F1={mf1:.4f} | {elapsed:.2f}s | "
        f"n_sup={cache['meta']['n_support']} n_q={cache['meta']['n_query']}")
    return result


def run_method(method, data, cfg, method_registry,
               subjects=None, K_values=None, seeds=None,
               verbose=True):
    """
    Convenience wrapper: run one method across all (pid, K, seed) combinations.
    Skips completed folds when RESUME=True.

    Parameters
    ----------
    method   : method name (e.g. 'M4')
    data     : DATA dict
    cfg      : CFG dict (can be ablation copy)
    subjects : list of pids to run (default: all)
    K_values : list of K values (default: cfg['K_VALUES'])
    seeds    : list of seeds (default: range(cfg['N_SEEDS']))
    method_registry : dict mapping method name to (callable, device)
    verbose  : print progress
    """
    subjects = subjects or data["subjects"]
    K_values = K_values or cfg["K_VALUES"]
    seeds    = seeds    or list(range(cfg["N_SEEDS"]))

    total  = len(subjects) * len(K_values) * len(seeds)
    done_c = skip_c = fail_c = 0
    t_start = time.time()

    if verbose:
        print(f"Running method={method}  "
              f"subjects={len(subjects)}  K={K_values}  "
              f"seeds={seeds}  total_folds={total}")

    for pid in subjects:
        for K in K_values:
            for seed in seeds:
                if cfg.get("RESUME", True) and is_done(pid, K, seed,
                                                        method, cfg):
                    skip_c += 1
                    continue
                result = run_fold(pid, K, seed, method, data, cfg, method_registry)
                if result is None:
                    # Check if it was a skip (already done) or failure
                    if is_done(pid, K, seed, method, cfg):
                        skip_c += 1
                    else:
                        fail_c += 1
                else:
                    done_c += 1

    elapsed = time.time() - t_start
    if verbose:
        print(f"  Done: {done_c}  Skipped: {skip_c}  "
              f"Failed: {fail_c}  Time: {elapsed:.1f}s")
    return {"done": done_c, "skipped": skip_c, "failed": fail_c}


# ── Logger (lazy init) ────────────────────────────────────────────────────────
_loggers = {}
def _get_logger(cfg):
    key = cfg["LOG_PATH"]
    if key not in _loggers:
        logger = logging.getLogger(key)
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            fh = logging.FileHandler(cfg["LOG_PATH"], mode="a")
            fh.setFormatter(logging.Formatter(
                "%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
            logger.addHandler(fh)
        _loggers[key] = logger
    return _loggers[key]

# ─────────────────────────────────────────────────────────────────────────────
# PARALLEL CPU RUNNER
# ─────────────────────────────────────────────────────────────────────────────
from concurrent.futures import ProcessPoolExecutor, as_completed, TimeoutError
import multiprocessing as _mp


def run_method_parallel(method, data, cfg, method_registry,
                        subjects=None, K_values=None, seeds=None,
                        n_workers=None, fold_timeout=300,
                        verbose=True):
    """
    Parallel version of run_method using ProcessPoolExecutor.

    Each (pid, K, seed) fold is submitted as an independent task.
    Workers share no state — one failure never blocks or corrupts others.
    Results are saved to disk by each worker via save_result().

    Parameters
    ----------
    method        : method name (must be in method_registry)
    data          : DATA dict from Block 3
    method_registry : dict mapping method name to (callable, device)
    cfg           : CFG dict (can be an ablation copy)
    subjects      : list of pids to run (default: all)
    K_values      : list of K values (default: cfg['K_VALUES'])
    seeds         : list of seeds (default: range(cfg['N_SEEDS']))
    n_workers     : number of parallel workers
                    (default: cpu_count() - 1, min 1)
    fold_timeout  : best-effort status label only; as_completed yields finished futures,
                    so this is not a hard per-fold timeout
    verbose       : print progress
    """
    subjects = subjects or data["subjects"]
    K_values = K_values or cfg["K_VALUES"]
    seeds    = seeds    or list(range(cfg["N_SEEDS"]))

    # ── Auto-detect worker count ───────────────────────────────────────────
    if n_workers is None:
        available = _mp.cpu_count()
        # Cap at 6 for an 8-core machine (leaves 2 for OS/other processes).
        # Lower to 2-4 on shared HPC nodes or if RAM is constrained.
        n_workers = min(6, max(1, available - 1))

    # ── Build task list (skip already-done folds) ─────────────────────────
    tasks = [
        (pid, K, seed)
        for pid in subjects
        for K in K_values
        for seed in seeds
        if not (cfg.get("RESUME", True) and
                is_done(pid, K, seed, method, cfg))
    ]

    total_possible = len(subjects) * len(K_values) * len(seeds)
    skipped        = total_possible - len(tasks)

    if verbose:
        print(f"  method={method}  workers={n_workers}  "
              f"tasks={len(tasks)}  skipped={skipped}")

    if not tasks:
        if verbose:
            print(f"  All folds already done for method={method}.")
        return {"done": 0, "skipped": skipped, "failed": 0}

    # ── Slim data dict to reduce per-worker memory ─────────────────────────
    data_slim = _slim_data_for_workers(data)

    done_c = fail_c = timeout_c = 0
    t_start = time.time()

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {
            pool.submit(run_fold, pid, K, seed, method, data_slim, cfg, method_registry):
                (pid, K, seed)
            for pid, K, seed in tasks
        }

        for future in as_completed(futures):
            pid, K, seed = futures[future]
            try:
                result = future.result(timeout=fold_timeout)
                if result is not None:
                    done_c += 1
                else:
                    # run_fold returned None — either a skip or a caught error
                    if is_done(pid, K, seed, method, cfg):
                        pass   # was a resume skip inside run_fold
                    else:
                        fail_c += 1
            except TimeoutError:
                timeout_c += 1
                _get_logger(cfg).error(
                    f"TIMEOUT pid={pid} K={K} seed={seed} "
                    f"method={method} after {fold_timeout}s")
                if verbose:
                    print(f"  [TIMEOUT] pid={pid} K={K} seed={seed}")
            except Exception as e:
                fail_c += 1
                _get_logger(cfg).error(
                    f"WORKER ERROR pid={pid} K={K} seed={seed} "
                    f"method={method}: {e}")
                if verbose:
                    print(f"  [WORKER ERROR] pid={pid} K={K} "
                          f"seed={seed}: {e}")

    elapsed = time.time() - t_start
    if verbose:
        print(f"  Done={done_c}  Failed={fail_c}  "
              f"Timeouts={timeout_c}  Elapsed={elapsed:.1f}s")

    return {"done": done_c, "skipped": skipped,
            "failed": fail_c, "timeouts": timeout_c}
