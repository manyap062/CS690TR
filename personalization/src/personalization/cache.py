import os, time
import numpy as np
from .io_utils import _pkl_save, _pkl_load, get_dir_size
from .data import fit_loso_normaliser, apply_normaliser
from .samplers import _contiguous_sampler, _random_sampler, _natural_session_sampler, extract_support_for_K

# ── Config fingerprint fields stored in every cache entry ─────────────────────
_CACHE_CONFIG_KEYS = [
    "SAMPLING_MODE", "K_MODE", "USE_GRAVITY",
    "LABEL_GRANULARITY", "EXPECTED_D", "OVERLAP_GAP",
    "K_MAX_SUPPORT", "BODY_LOCATION", "NPZ_PATH",
]

def _cache_ext(cfg):
    return ".pkl.gz" if cfg.get("CACHE_COMPRESS", True) else ".pkl"

def cache_path(pid, seed, cfg):
    """Cache keyed on (pid, seed) — one entry serves ALL K values."""
    ext = _cache_ext(cfg)
    return os.path.join(
        cfg["CACHE_DIR"],
        f"cache_pid{pid:02d}_seed{seed:02d}{ext}"
    )

def is_cached(pid, seed, cfg):
    """True if a non-empty (pid, seed) cache file exists."""
    p = cache_path(pid, seed, cfg)
    return os.path.isfile(p) and os.path.getsize(p) > 0

def build_cache_entry(pid, seed, data, cfg):
    """
    Build (pid, seed) cache — serves ALL K values.
    Fixed-query + nested-support protocol:
      1. Sample K_MAX windows per class (support pool).
      2. Exclude pool ± OVERLAP_GAP neighbours from the rest → fixed query.
      3. run_fold extracts the first K per class (nested subsets).
    """
    OVERLAP_GAP = cfg.get("OVERLAP_GAP", 1)
    K_MAX       = cfg.get("K_MAX_SUPPORT", max(cfg["K_VALUES"]))
    pid_labels  = data["labels"][data["pids"] == pid]
    pid_global  = np.where(data["pids"] == pid)[0]
    sub_classes = sorted(np.unique(pid_labels).tolist())
    n_cls_tot   = len(data["classes"])

    # Route to correct sampler based on SAMPLING_MODE
    _smode = cfg.get("SAMPLING_MODE", "contiguous")
    if _smode == "contiguous":  _sampler = _contiguous_sampler
    elif _smode == "random":    _sampler = _random_sampler
    elif _smode == "natural":   _sampler = _natural_session_sampler
    else: raise ValueError(f"Unknown SAMPLING_MODE '{_smode}'")
    pool_idx_lists, per_class_pool = _sampler(
        pid_labels, pid_global, sub_classes,
        K_MAX, seed, cfg["K_MODE"], n_cls_tot)
    pool_global = (np.concatenate(pool_idx_lists)
                   if pool_idx_lists else np.array([], dtype=int))
    pool_y      = data["labels"][pool_global]

    # Fixed query: exclude pool ± OVERLAP_GAP neighbours
    local_pos = {g: i for i, g in enumerate(pid_global)}
    excluded  = set()
    for g_sup in pool_global:
        loc = local_pos.get(g_sup)
        if loc is None: continue
        for delta in range(-OVERLAP_GAP, OVERLAP_GAP + 1):
            nb_loc = loc + delta
            if 0 <= nb_loc < len(pid_global):
                excluded.add(pid_global[nb_loc])
    _pool_set = set(pool_global.tolist())
    initial_q = np.array([i for i in pid_global if i not in _pool_set], dtype=int)
    q_idx     = np.array([i for i in initial_q if i not in excluded], dtype=int)
    qX_raw    = data["features"][q_idx]
    qy        = data["labels"][q_idx]
    n_excl    = int(len(initial_q) - len(q_idx))

    # Training subjects + normaliser
    train_mask  = data["pids"] != pid
    train_X_raw = data["features"][train_mask]
    train_y     = data["labels"][train_mask]
    train_pids  = data["pids"][train_mask]
    scaler, train_X_z, train_X_l2 = fit_loso_normaliser(train_X_raw)

    # Normalise
    poolX_z,  poolX_l2 = apply_normaliser(scaler, data["features"][pool_global])
    qX_z,     qX_l2    = apply_normaliser(scaler, qX_raw)

    # Per-class local index map for nested K extraction
    pool_local_map = {
        cls: np.where(pool_y == cls)[0]
        for cls in sub_classes}

    entry = {
        "pid": pid, "seed": seed, "sub_classes": sub_classes,

        # Support pool
        "pool_global_idx": pool_global,
        "pool_X_z":        poolX_z,
        "pool_X_l2":       poolX_l2,
        "pool_y":          pool_y,
        "pool_local_map":  pool_local_map,
        "K_max":           K_MAX,

        # Fixed query
        "query_idx":   q_idx,
        "query_X_raw": qX_raw,
        "query_X_z":   qX_z,
        "query_X_l2":  qX_l2,
        "query_y":     qy,

        # Training data
        "train_X_z":   train_X_z,
        "train_X_l2":  train_X_l2,
        "train_y":     train_y,
        "train_pids":  train_pids,
        "scaler":      scaler,

        # Metadata
        "meta": {
            "pid": pid, "seed": seed, "K_max": K_MAX,
            "n_pool":              len(pool_global),
            "n_query":             len(q_idx),
            "n_excluded_overlap":  n_excl,
            "classes_in_subject":  sub_classes,
            "query_y_eval":        qy,
            "sampling_mode":       cfg["SAMPLING_MODE"],
            "K_mode":              cfg["K_MODE"],
            "npz_path":            cfg["NPZ_PATH"],
        },

        "config_fingerprint": {k: cfg[k] for k in _CACHE_CONFIG_KEYS},
    }
    return entry

def save_cache(entry, pid, seed, cfg):
    """Save (pid, seed) cache to disk."""
    p = cache_path(pid, seed, cfg)
    _pkl_save(entry, p, compress=cfg.get("CACHE_COMPRESS", True))

def load_cache(pid, seed, cfg):
    """Load (pid, seed) cache; validates fingerprint."""
    p = cache_path(pid, seed, cfg)
    entry = _pkl_load(p)

    # ── Config mismatch check ─────────────────────────────────────────────
    stored_fp  = entry.get("config_fingerprint", {})
    current_fp = {k: cfg[k] for k in _CACHE_CONFIG_KEYS}
    mismatches = {k: (stored_fp.get(k), current_fp[k])
                  for k in _CACHE_CONFIG_KEYS
                  if stored_fp.get(k) != current_fp[k]}
    if mismatches:
        raise ValueError(
            f"Cache config mismatch pid={pid} seed={seed}.\n"
            f"Stored vs Current: {mismatches}\n"
            f"Delete this cache entry or use a different OUTPUT_DIR "
            f"for this ablation config."
        )
    return entry

def get_or_build_cache(pid, seed, data, cfg):
    """Load (pid, seed) cache if exists; else build. Serves all K."""
    if cfg.get("CACHE_TO_DISK", True) and is_cached(pid, seed, cfg):
        try:
            return load_cache(pid, seed, cfg)
        except Exception:
            pass
    entry = build_cache_entry(pid, seed, data, cfg)
    if cfg.get("CACHE_TO_DISK", True):
        save_cache(entry, pid, seed, cfg)
    return entry




def _dir_size_mb(path):
    """Return recursive directory size in MB; best-effort for cache reporting."""
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            fp = os.path.join(root, name)
            try:
                total += os.path.getsize(fp)
            except OSError:
                pass
    return total / (1024 ** 2)


def build_all_caches(data, cfg, verbose=True):
    """
    Build and save all (pid, seed) cache entries.
    Cache is keyed on (pid, seed) — serves ALL K values.
    Skips entries that are already cached and fingerprint-valid.
    """
    subjects = data["subjects"]
    n_seeds  = cfg["N_SEEDS"]
    K_max    = cfg.get("K_MAX_SUPPORT", max(cfg["K_VALUES"]))
    total    = len(subjects) * n_seeds
    built    = skipped = failed = 0
    t_start  = time.time()

    if verbose:
        print(f"Building cache for {total} (pid, seed) entries "
              f"({len(subjects)} subjects × {n_seeds} seeds) "
              f"[K_MAX={K_max}]")
        print(f"Cache dir: {cfg['CACHE_DIR']}")

    for pid in subjects:
        for seed in range(n_seeds):
            # Validate existing cache before skipping
            if is_cached(pid, seed, cfg):
                try:
                    load_cache(pid, seed, cfg)   # raises on fingerprint mismatch
                    skipped += 1
                    continue
                except Exception:
                    pass  # stale or corrupt — fall through to rebuild
            try:
                entry = build_cache_entry(pid, seed, data, cfg)
                if cfg.get("CACHE_TO_DISK", True):
                    save_cache(entry, pid, seed, cfg)
                built += 1
                if verbose and built % 20 == 0:
                    elapsed = time.time() - t_start
                    print(f"  Built {built}/{total - skipped} "
                          f"({elapsed:.0f}s elapsed)")
            except Exception as e:
                failed += 1
                print(f"  [ERROR] Cache failed pid={pid} seed={seed}: {e}")

    elapsed = time.time() - t_start
    if verbose:
        print(f"Cache build complete — "
              f"built={built}  skipped={skipped}  "
              f"failed={failed}  time={elapsed:.1f}s")
        print(f"Cache disk usage: {_dir_size_mb(cfg['CACHE_DIR']):.1f} MB "
              f"in {cfg['CACHE_DIR']}")
    return {"built": built, "skipped": skipped, "failed": failed}

# ── Run cache builder ─────────────────────────────────────────────────────────
# Uncomment the line below to build all caches now.
# build_all_caches(DATA, CFG)


def all_caches_valid(data, cfg):
    """True only when every (pid, seed) cache loads and matches cfg."""
    for pid in data["subjects"]:
        for seed in range(cfg["N_SEEDS"]):
            try:
                load_cache(pid, seed, cfg)
            except Exception:
                return False
    return True



def _slim_data_for_workers(data):
    """
    Return a copy of DATA with large inspection-only arrays removed.
    This is enforced before parallel CPU workers are launched.
    """
    slim = {k: v for k, v in data.items()
            if k not in ("features_z_global", "features_l2_global")}
    assert "features_z_global" not in slim
    assert "features_l2_global" not in slim
    return slim


def _audit_candidate_subjects(data, max_subjects=3):
    subjects = list(data["subjects"])
    partial = list(data.get("missing_class_subjects", []))
    picks = []
    if subjects:
        picks.append(subjects[0])
    for pid in partial:
        if pid in subjects and pid not in picks:
            picks.append(pid)
            break
    for pid in subjects:
        if pid not in picks:
            picks.append(pid)
        if len(picks) >= max_subjects:
            break
    return picks


def _audit_candidate_seeds(cfg):
    seeds = [0]
    if cfg.get("N_SEEDS", 0) > 1:
        seeds.append(1)
    return seeds


def pre_flight_experimental_audit(data, cfg, max_subjects=3):
    """
    Audit fixed-query/nested-support integrity before expensive execution.
    Tests the first subject, at least one partial-class subject when present,
    and seeds 0/1 when available.
    """
    print("=" * 60)
    print("  PRE-FLIGHT EXPERIMENTAL AUDIT")
    print("=" * 60)

    assert len(cfg["K_VALUES"]) > 0, "FATAL: CFG['K_VALUES'] is empty."
    assert len(data["subjects"]) > 0, "FATAL: DATA['subjects'] is empty."

    K_values = sorted(cfg["K_VALUES"])
    audit_pids = _audit_candidate_subjects(data, max_subjects=max_subjects)
    audit_seeds = _audit_candidate_seeds(cfg)
    print(f"Auditing subjects={audit_pids}, seeds={audit_seeds}, mode={cfg.get('SAMPLING_MODE')}, K_mode={cfg.get('K_MODE')}")

    for test_pid in audit_pids:
        for test_seed in audit_seeds:
            cache = build_cache_entry(test_pid, test_seed, data, cfg)
            query_set_reference = set(cache["query_idx"].tolist())
            previous_support_set = set()

            assert len(query_set_reference) > 0, f"FATAL: Empty query set for pid={test_pid}, seed={test_seed}."
            assert np.all(cache["train_pids"] != test_pid),                 f"FATAL: Held-out subject leaked into source training subjects for pid={test_pid}."

            for K in K_values:
                s_idx, _, _, _ = extract_support_for_K(cache, K, cfg)
                support_set = set(s_idx.tolist())
                query_set = set(cache["query_idx"].tolist())

                assert query_set == query_set_reference,                     f"FATAL: Query set changed at pid={test_pid}, seed={test_seed}, K={K}."
                assert previous_support_set.issubset(support_set),                     f"FATAL: Support set for pid={test_pid}, seed={test_seed}, K={K} is not nested."
                overlap = support_set.intersection(query_set)
                assert len(overlap) == 0,                     f"FATAL: {len(overlap)} windows leaked between support and query for pid={test_pid}, seed={test_seed}, K={K}."
                previous_support_set = support_set

    slim_data = _slim_data_for_workers(data)
    assert "features_z_global" not in slim_data,         "FATAL: features_z_global not stripped from worker payload."
    assert "features_l2_global" not in slim_data,         "FATAL: features_l2_global not stripped from worker payload."

    print("[AUDIT PASSED] Support sets are strictly nested.")
    print("[AUDIT PASSED] Query sets are fixed across K.")
    print("[AUDIT PASSED] No support/query leakage detected.")
    print("[AUDIT PASSED] Worker payload excludes heavy inspection arrays.")
    print("=" * 60)
    return True

def print_cache_audit(data, cfg, max_subjects=3, max_seeds=2):
    """Print a lightweight cache/support audit for a few pid/seed entries."""
    print("--- CACHE AUDIT ---")
    for pid in list(data["subjects"])[:max_subjects]:
        for seed in range(min(max_seeds, cfg["N_SEEDS"])):
            try:
                cache = load_cache(pid, seed, cfg)
            except Exception as e:
                print(f"PID {pid} seed {seed}: [INVALID] {e}")
                continue
            print(f"PID: {pid} | Seed: {seed} | Pool: {len(cache['pool_y'])} | Query: {len(cache['query_y'])}")
            for K in cfg["K_VALUES"]:
                sidx, _, _, sy = extract_support_for_K(cache, K, cfg)
                print(f"  K={K} | n_support={len(sy)} | classes={sorted(np.unique(sy).tolist())}")


def estimate_workload(cfg, n_subjects=None, methods=None):
    """Print fold-count/workload information only; does not run methods."""
    n_subjects = int(n_subjects if n_subjects is not None else cfg.get("N_SUBJECTS", 0) or 0)
    n_seeds = int(cfg.get("N_SEEDS", 0))
    n_k = len(cfg.get("K_VALUES", []))
    methods = list(methods or [])
    total = n_subjects * n_seeds * n_k * len(methods)
    print("--- WORKLOAD ESTIMATE ---")
    print("Subjects:", n_subjects)
    print("Seeds:", n_seeds)
    print("K values:", cfg.get("K_VALUES", []))
    print("Methods:", methods)
    print("Total folds:", total)
    if total > 1000:
        print("[WARN] Large fold count; use method batches and RESUME=True.")
    return {"subjects": n_subjects, "seeds": n_seeds, "K_values": n_k, "methods": len(methods), "total_folds": total}
