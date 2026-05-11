import os, time, warnings
from pathlib import Path
from collections import defaultdict
from copy import deepcopy
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from .io_utils import _pkl_save, _pkl_load
from .metrics import _fit_lr, _macro_f1, _probs_to_full
from .data import fit_loso_normaliser
from .cache import load_cache, all_caches_valid

# ── B0 source-only model/probability cache ──────────────────────────────────
_B0_MODEL_CONFIG_KEYS = [
    "NPZ_PATH", "BODY_LOCATION", "LABEL_GRANULARITY", "USE_GRAVITY",
    "EXPECTED_D", "B0_FIXED_C", "B0_USE_CV", "B0_C_GRID",
    "B0_CV_FOLDS", "LR_MAX_ITER", "LR_SOLVER", "LR_MULTI_CLASS",
]

_B0_PROBS_CONFIG_KEYS = [
    "NPZ_PATH", "BODY_LOCATION", "LABEL_GRANULARITY", "USE_GRAVITY",
    "EXPECTED_D", "OVERLAP_GAP", "K_MAX_SUPPORT", "SAMPLING_MODE",
    "K_MODE", "B0_FIXED_C", "B0_USE_CV", "B0_C_GRID",
    "B0_CV_FOLDS", "LR_MAX_ITER", "LR_SOLVER", "LR_MULTI_CLASS",
]

B0_CACHE_STATS = defaultdict(int)

def _b0_model_fingerprint(cfg):
    return {k: cfg[k] for k in _B0_MODEL_CONFIG_KEYS}

def _b0_probs_fingerprint(cfg):
    return {k: cfg[k] for k in _B0_PROBS_CONFIG_KEYS}

def b0_model_path(pid, cfg):
    """PID-level source-only B0 model cache path."""
    return os.path.join(cfg["B0_CACHE_DIR"], f"b0_model_pid{pid:02d}.pkl.gz")

def b0_probs_path(pid, seed, cfg):
    """Query-probability cache path. Query set can vary by seed, so key on (pid, seed)."""
    return os.path.join(cfg["B0_CACHE_DIR"], f"b0_probs_pid{pid:02d}_seed{seed:02d}.pkl.gz")

def _b0_metadata_matches(obj, expected):
    got = obj.get("config_fingerprint", {})
    return all(got.get(k) == v for k, v in expected.items())

def _select_b0_C_via_cv(train_X_z, train_y, train_pids, cfg):
    """Optional legacy B0 CV path; disabled by default via B0_USE_CV=False."""
    if not cfg.get("B0_USE_CV", False):
        return cfg["B0_FIXED_C"], None, {}
    from sklearn.model_selection import GroupKFold
    C_grid = cfg.get("B0_C_GRID", [cfg["B0_FIXED_C"]])
    n_folds = cfg.get("B0_CV_FOLDS", 5)
    n_unique = len(np.unique(train_pids))
    n_splits = min(n_folds, n_unique)
    if len(C_grid) <= 1 or n_splits < 2:
        return C_grid[0], None, {}
    gkf = GroupKFold(n_splits=n_splits)
    best_C, best_cv_f1, cv_scores = C_grid[0], -1.0, {}
    for C in C_grid:
        fold_f1s = []
        for trn_idx, val_idx in gkf.split(train_X_z, train_y, groups=train_pids):
            try:
                lr_cv = _fit_lr(train_X_z[trn_idx], train_y[trn_idx], C, cfg)
                preds = lr_cv.predict(train_X_z[val_idx])
                val_classes = sorted(np.unique(train_y[val_idx]).tolist())
                fold_f1s.append(_macro_f1(train_y[val_idx], preds, val_classes))
            except Exception:
                fold_f1s.append(0.0)
        mean_f1 = float(np.mean(fold_f1s))
        cv_scores[float(C)] = mean_f1
        if mean_f1 > best_cv_f1:
            best_C, best_cv_f1 = C, mean_f1
    return best_C, best_cv_f1, cv_scores

def get_or_train_b0_model(pid, data, cfg):
    """
    Load or train the source-only B0 logistic regression for one held-out PID.

    B0 uses only source subjects (pids != pid), never target support labels or
    query labels. The model is independent of K and seed, so it is cached per PID.
    """
    os.makedirs(cfg["B0_CACHE_DIR"], exist_ok=True)
    p = b0_model_path(pid, cfg)
    expected_fp = _b0_model_fingerprint(cfg)
    if os.path.isfile(p) and os.path.getsize(p) > 0:
        try:
            obj = _pkl_load(p)
            if (obj.get("pid") == pid and
                    _b0_metadata_matches(obj, expected_fp) and
                    list(obj.get("classes", [])) == list(data["classes"])):
                B0_CACHE_STATS["model_hits"] += 1
                return obj["clf"], obj
        except Exception:
            pass

    B0_CACHE_STATS["model_misses"] += 1
    t0 = time.perf_counter()
    train_mask = data["pids"] != pid
    train_X_raw = data["features"][train_mask]
    train_y = data["labels"][train_mask]
    train_pids = data["pids"][train_mask]
    scaler, train_X_z, _ = fit_loso_normaliser(train_X_raw)
    best_C, best_cv_f1, cv_scores = _select_b0_C_via_cv(train_X_z, train_y, train_pids, cfg)
    with warnings.catch_warnings(record=True) as _b0_warns:
        warnings.simplefilter("always", ConvergenceWarning)
        clf = _fit_lr(train_X_z, train_y, best_C, cfg)
    _b0_conv_warns = [w for w in _b0_warns if issubclass(w.category, ConvergenceWarning)]
    elapsed = time.perf_counter() - t0
    n_iter = int(np.max(clf.n_iter_)) if hasattr(clf, "n_iter_") else -1
    obj = {
        "pid": pid,
        "clf": clf,
        "scaler": scaler,
        "C": float(best_C),
        "classes": list(data["classes"]),
        "lr_classes": list(clf.classes_),
        "npz_path": cfg["NPZ_PATH"],
        "body_location": cfg.get("BODY_LOCATION", ""),
        "label_granularity": cfg["LABEL_GRANULARITY"],
        "use_gravity": cfg["USE_GRAVITY"],
        "expected_d": cfg["EXPECTED_D"],
        "B0_FIXED_C": cfg["B0_FIXED_C"],
        "B0_USE_CV": cfg["B0_USE_CV"],
        "B0_C_GRID": deepcopy(cfg.get("B0_C_GRID")),
        "B0_CV_FOLDS": cfg.get("B0_CV_FOLDS"),
        "lr_max_iter": cfg.get("LR_MAX_ITER"),
        "lr_solver": cfg.get("LR_SOLVER"),
        "lr_multi_class": cfg.get("LR_MULTI_CLASS"),
        "best_cv_f1": best_cv_f1,
        "cv_scores": cv_scores,
        "lr_n_iter": n_iter,
        "lr_converged": n_iter < cfg["LR_MAX_ITER"] and not bool(_b0_conv_warns),
        "convergence_warning": bool(_b0_conv_warns),
        "convergence_warning_msg": str(_b0_conv_warns[0].message) if _b0_conv_warns else None,
        "elapsed_s": elapsed,
        "config_fingerprint": expected_fp,
    }
    _pkl_save(obj, p, compress=True)
    print(f"[B0 CACHE] trained pid={pid:02d} C={best_C} in {elapsed:.1f}s -> {p}")
    return clf, obj

def _predict_b0_probs_for_X_z(pid, X_z, data, cfg):
    """Predict full-class B0 probabilities for an arbitrary already-LOSO-scaled X_z."""
    clf, model_obj = get_or_train_b0_model(pid, data, cfg)
    probs_partial = clf.predict_proba(X_z).astype(np.float32)
    probs_full = _probs_to_full(probs_partial, list(clf.classes_), data["classes"])
    pred_labels = np.array(data["classes"])[np.argmax(probs_full, axis=1)]
    return pred_labels, probs_full, model_obj

def get_or_compute_b0_probs(cache, data, cfg):
    """
    Load or compute B0 query probabilities for one fixed-query (pid, seed) cache.

    B0 predictions do not depend on K. They are cached per (pid, seed) because
    the fixed query set can vary with the seed-specific support pool/exclusion.
    """
    pid = int(cache["pid"])
    seed = int(cache["seed"])
    p = b0_probs_path(pid, seed, cfg)
    expected_fp = _b0_probs_fingerprint(cfg)
    query_idx = cache.get("query_idx")
    if os.path.isfile(p) and os.path.getsize(p) > 0:
        try:
            obj = _pkl_load(p)
            same_query = True
            if query_idx is not None and obj.get("query_idx") is not None:
                same_query = np.array_equal(np.asarray(obj["query_idx"]), np.asarray(query_idx))
            if (obj.get("pid") == pid and obj.get("seed") == seed and
                    obj.get("n_query") == len(cache["query_X_z"]) and
                    same_query and
                    _b0_metadata_matches(obj, expected_fp) and
                    list(obj.get("classes", [])) == list(data["classes"])):
                B0_CACHE_STATS["probs_hits"] += 1
                return obj["pred"], obj["probs"], {**obj, "cache_hit": True}
        except Exception:
            pass

    B0_CACHE_STATS["probs_misses"] += 1
    t0 = time.perf_counter()
    pred_labels, probs_full, model_obj = _predict_b0_probs_for_X_z(pid, cache["query_X_z"], data, cfg)
    elapsed = time.perf_counter() - t0
    obj = {
        "pid": pid,
        "seed": seed,
        "probs": probs_full.astype(np.float32),
        "pred": pred_labels,
        "classes": list(data["classes"]),
        "lr_classes": list(model_obj.get("lr_classes", [])),
        "C": float(model_obj["C"]),
        "n_query": len(cache["query_X_z"]),
        "query_idx": np.asarray(query_idx) if query_idx is not None else None,
        "npz_path": cfg["NPZ_PATH"],
        "body_location": cfg.get("BODY_LOCATION", ""),
        "label_granularity": cfg["LABEL_GRANULARITY"],
        "use_gravity": cfg["USE_GRAVITY"],
        "expected_d": cfg["EXPECTED_D"],
        "overlap_gap": cfg.get("OVERLAP_GAP", 1),
        "K_max_support": cfg.get("K_MAX_SUPPORT", max(cfg["K_VALUES"])),
        "sampling_mode": cfg["SAMPLING_MODE"],
        "K_mode": cfg["K_MODE"],
        "B0_FIXED_C": cfg["B0_FIXED_C"],
        "B0_USE_CV": cfg["B0_USE_CV"],
        "B0_C_GRID": deepcopy(cfg.get("B0_C_GRID")),
        "B0_CV_FOLDS": cfg.get("B0_CV_FOLDS"),
        "lr_max_iter": cfg.get("LR_MAX_ITER"),
        "lr_solver": cfg.get("LR_SOLVER"),
        "lr_multi_class": cfg.get("LR_MULTI_CLASS"),
        "lr_n_iter": model_obj.get("lr_n_iter"),
        "lr_converged": model_obj.get("lr_converged"),
        "convergence_warning": model_obj.get("convergence_warning", False),
        "convergence_warning_msg": model_obj.get("convergence_warning_msg"),
        "model_config_fingerprint": model_obj.get("config_fingerprint"),
        "elapsed_s": elapsed,
        "config_fingerprint": expected_fp,
    }
    _pkl_save(obj, p, compress=True)
    print(f"[B0 CACHE] computed probs pid={pid:02d} seed={seed:02d} n={len(pred_labels)} in {elapsed:.2f}s")
    return pred_labels, probs_full, {**obj, "cache_hit": False}

def b0_cache_audit(cfg):
    """Report B0 cache files and hit/miss counters for the current OUTPUT_DIR."""
    model_files = sorted(Path(cfg["B0_CACHE_DIR"]).glob("b0_model_pid*.pkl.gz"))
    prob_files = sorted(Path(cfg["B0_CACHE_DIR"]).glob("b0_probs_pid*_seed*.pkl.gz"))
    print("--- B0 CACHE AUDIT ---")
    print(f"B0 cache dir          : {cfg['B0_CACHE_DIR']}")
    print(f"Model cache files     : {len(model_files)}")
    print(f"Probability cache files: {len(prob_files)}")
    print(f"Model hits/misses     : {B0_CACHE_STATS['model_hits']} / {B0_CACHE_STATS['model_misses']}")
    print(f"Prob hits/misses      : {B0_CACHE_STATS['probs_hits']} / {B0_CACHE_STATS['probs_misses']}")
    return {"model_files": len(model_files), "prob_files": len(prob_files),
            "stats": dict(B0_CACHE_STATS)}



# ── Optional B0 cache prebuild helpers ────────────────────────────────────────
# B0 model cache key: pid. B0 probability cache key: (pid, seed).
# Do NOT key B0 probabilities by K: under fixed-query caching B0 ignores support
# and query is identical across K for a given (pid, seed), so per-K B0 caches
# would duplicate identical predictions and obscure the B0-flatness invariant.
def expected_b0_cache_counts(data, cfg):
    """Expected number of B0 model/probability cache files for cfg."""
    return {
        "model_files_expected": len(data["subjects"]),
        "prob_files_expected": len(data["subjects"]) * int(cfg["N_SEEDS"]),
    }


def prebuild_b0_cache(data, cfg, subjects=None, seeds=None, verbose=True):
    """
    Sequentially materialize B0 source models and query probabilities.

    This is a runtime-safety helper for serial or parallel runs. It preserves
    methodology: B0 remains source-only, model cache is per PID, and query
    probabilities are per (PID, seed), reused across all K values.
    """
    subjects = list(subjects) if subjects is not None else list(data["subjects"])
    seeds = list(seeds) if seeds is not None else list(range(cfg["N_SEEDS"]))
    assert all_caches_valid(data, cfg), (
        "Caches are missing, stale, or invalid. Run build_all_caches(DATA, CFG) first."
    )
    t0 = time.time()
    model_done = 0
    prob_done = 0
    if verbose:
        print("--- B0 CACHE PREBUILD ---")
        print(f"Subjects: {len(subjects)}  Seeds: {len(seeds)}")
        print(f"B0 cache dir: {cfg['B0_CACHE_DIR']}")
    for pid in subjects:
        get_or_train_b0_model(pid, data, cfg)
        model_done += 1
        for seed in seeds:
            cache = load_cache(pid, seed, cfg)
            get_or_compute_b0_probs(cache, data, cfg)
            prob_done += 1
    elapsed = time.time() - t0
    if verbose:
        print(f"[DONE] B0 cache prebuild: models={model_done}, probs={prob_done}, time={elapsed:.1f}s")
        b0_cache_audit(cfg)
    return {"models": model_done, "probs": prob_done, "elapsed_s": elapsed}


def audit_b0_cache_completeness(data, cfg, verbose=True):
    """Report missing or stale B0 model/probability cache files without creating them."""
    subjects = list(data["subjects"])
    seeds = list(range(cfg["N_SEEDS"]))
    expected_model_fp = _b0_model_fingerprint(cfg)
    expected_prob_fp = _b0_probs_fingerprint(cfg)
    missing_models, stale_models = [], []
    missing_probs, stale_probs = [], []
    for pid in subjects:
        mp = b0_model_path(pid, cfg)
        if not (os.path.isfile(mp) and os.path.getsize(mp) > 0):
            missing_models.append(pid)
        else:
            try:
                obj = _pkl_load(mp)
                if not (obj.get("pid") == pid and
                        _b0_metadata_matches(obj, expected_model_fp) and
                        list(obj.get("classes", [])) == list(data["classes"])):
                    stale_models.append(pid)
            except Exception:
                stale_models.append(pid)
        for seed in seeds:
            pp = b0_probs_path(pid, seed, cfg)
            if not (os.path.isfile(pp) and os.path.getsize(pp) > 0):
                missing_probs.append((pid, seed))
                continue
            try:
                cache = load_cache(pid, seed, cfg)
                obj = _pkl_load(pp)
                query_idx = cache.get("query_idx")
                same_query = True
                if query_idx is not None and obj.get("query_idx") is not None:
                    same_query = np.array_equal(np.asarray(obj["query_idx"]), np.asarray(query_idx))
                if not (obj.get("pid") == pid and obj.get("seed") == seed and
                        obj.get("n_query") == len(cache["query_X_z"]) and
                        same_query and
                        _b0_metadata_matches(obj, expected_prob_fp) and
                        list(obj.get("classes", [])) == list(data["classes"])):
                    stale_probs.append((pid, seed))
            except Exception:
                stale_probs.append((pid, seed))
    expected = expected_b0_cache_counts(data, cfg)
    report = {
        **expected,
        "model_files_missing": missing_models,
        "model_files_stale": stale_models,
        "prob_files_missing": missing_probs,
        "prob_files_stale": stale_probs,
        "model_files_present": expected["model_files_expected"] - len(missing_models),
        "prob_files_present": expected["prob_files_expected"] - len(missing_probs),
        "all_valid": not (missing_models or stale_models or missing_probs or stale_probs),
    }
    if verbose:
        print("--- B0 CACHE COMPLETENESS AUDIT ---")
        print(f"Model files: {report['model_files_present']}/{report['model_files_expected']} present")
        print(f"Prob files : {report['prob_files_present']}/{report['prob_files_expected']} present")
        if missing_models:
            print(f"Missing model PIDs: {missing_models[:20]}{' ...' if len(missing_models) > 20 else ''}")
        if stale_models:
            print(f"Stale model PIDs: {stale_models[:20]}{' ...' if len(stale_models) > 20 else ''}")
        if missing_probs:
            print(f"Missing prob (pid, seed): {missing_probs[:20]}{' ...' if len(missing_probs) > 20 else ''}")
        if stale_probs:
            print(f"Stale prob (pid, seed): {stale_probs[:20]}{' ...' if len(stale_probs) > 20 else ''}")
    return report
