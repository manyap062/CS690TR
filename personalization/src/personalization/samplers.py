import numpy as np

def _contiguous_sampler(pid_labels, pid_global_idx, sub_classes,
                        K, seed, K_mode, n_classes_total):
    """
    Class-balanced contiguous sampler.
    For each observed class independently, selects K consecutive windows
    near the beginning of that class's occurrences (seed-controlled offset).

    This is NOT a single natural-session calibration — it draws separate
    mini-blocks per class, assuming perfect class balance. It represents
    a class-balanced, structured calibration protocol. For a realistic
    single-session protocol, use SAMPLING_MODE="natural".

    In K_MODE="total", returns one globally contiguous pool so the nested
    K-prefix is a true total-budget prefix, not a class-concatenated prefix.
    """
    rng = np.random.RandomState(seed)

    if K_mode == "total":
        k_total = min(K, len(pid_global_idx))
        if k_total <= 0:
            support_global = np.array([], dtype=int)
        elif k_total >= len(pid_global_idx):
            support_global = np.asarray(pid_global_idx, dtype=int)
        else:
            max_start = len(pid_global_idx) - k_total
            start = rng.randint(0, max_start + 1)
            support_global = np.asarray(pid_global_idx[start:start + k_total], dtype=int)
        local_pos = np.searchsorted(pid_global_idx, support_global)
        sup_labels = pid_labels[local_pos] if len(support_global) else np.array([], dtype=pid_labels.dtype)
        per_class_support = {
            cls: support_global[sup_labels == cls]
            for cls in sub_classes
        }
        return [support_global], per_class_support

    support_idx_list, per_class_support = [], {}
    K_per_cls = {cls: K for cls in sub_classes}

    for cls in sub_classes:
        cls_local = np.where(pid_labels == cls)[0]
        k_cls     = K_per_cls.get(cls, K)
        n_avail   = len(cls_local)

        if n_avail <= k_cls:
            chosen = cls_local
        else:
            max_start  = max(0, n_avail - k_cls)
            bias_range = max(1, max_start // 4)
            start      = rng.randint(0, bias_range + 1)
            chosen     = cls_local[start: start + k_cls]

        global_chosen              = pid_global_idx[chosen]
        support_idx_list.append(global_chosen)
        per_class_support[cls]     = global_chosen

    return support_idx_list, per_class_support


def _random_sampler(pid_labels, pid_global_idx, sub_classes,
                    K, seed, K_mode, n_classes_total):
    """
    Random sampler.

    In K_MODE="per_class", selects K windows per class uniformly at random.
    In K_MODE="total", selects one globally random pool so K=1 can come
    from any subject window rather than the first class-concatenated block.
    """
    rng = np.random.RandomState(seed)

    if K_mode == "total":
        k_total = min(K, len(pid_global_idx))
        support_global = (
            rng.choice(pid_global_idx, size=k_total, replace=False)
            if k_total > 0 else np.array([], dtype=int)
        )
        local_pos = np.searchsorted(pid_global_idx, support_global)
        sup_labels = pid_labels[local_pos] if len(support_global) else np.array([], dtype=pid_labels.dtype)
        per_class_support = {
            cls: support_global[sup_labels == cls]
            for cls in sub_classes
        }
        return [support_global], per_class_support

    support_idx_list, per_class_support = [], {}
    K_per_cls = {cls: K for cls in sub_classes}

    for cls in sub_classes:
        cls_local = np.where(pid_labels == cls)[0]
        k_cls     = K_per_cls.get(cls, K)
        n_avail   = len(cls_local)

        if n_avail <= k_cls:
            chosen = cls_local
        else:
            chosen = rng.choice(cls_local, size=k_cls, replace=False)

        global_chosen              = pid_global_idx[chosen]
        support_idx_list.append(global_chosen)
        per_class_support[cls]     = global_chosen

    return support_idx_list, per_class_support


def _natural_session_sampler(pid_labels, pid_global_idx, sub_classes,
                              K, seed, K_mode, n_classes_total):
    """
    Natural contiguous session sampler.

    Selects ONE contiguous time block from the subject's recording.
    Assumes the upstream preprocessed feature file preserves chronological
    row order within each subject, so adjacent rows are adjacent windows.

    Block length = K * n_observed_classes windows.
    At a 5s stride this equals K * n_classes * 5s total duration.

    Support = all windows in the block (natural class distribution).
    Missing classes handled by each method's global prototype fallback.
    """
    rng       = np.random.RandomState(seed)
    n_windows = len(pid_global_idx)
    n_obs_cls = len(sub_classes)
    # Block length: per_class → K * n_classes; total → K windows.
    block_len = K if K_mode == "total" else K * n_obs_cls

    if block_len >= n_windows:
        chosen_local = np.arange(n_windows)
    else:
        max_start  = n_windows - block_len
        bias_range = max(1, max_start // 4)
        start      = rng.randint(0, bias_range + 1)
        chosen_local = np.arange(start, start + block_len)

    support_global   = pid_global_idx[chosen_local]
    support_idx_list = [support_global]

    sup_labels = pid_labels[chosen_local]
    per_class_support = {
        cls: support_global[sup_labels == cls]
        for cls in sub_classes
    }
    return support_idx_list, per_class_support



# K-specific nested support extraction and budget labelling helpers.
def extract_support_for_K(cache, K, cfg):
    """
    Extract K-specific nested support from (pid, seed) pool cache.

    K_MODE is the primary axis:
      "total":    exactly K total windows from the pool (first K in order)
      "per_class": K per class (per-class nested subsets)

    SAMPLING_MODE refines per_class extraction:
      "natural":  chronological prefix of K*n_classes (already handled by
                  the natural sampler pool ordering)
      other:      first K per class from pool_local_map (nested subsets)
    """
    mode  = cfg.get("SAMPLING_MODE", "contiguous")
    Kmode = cfg.get("K_MODE", "per_class")
    sc    = cache["sub_classes"]
    pm    = cache["pool_local_map"]
    pXz   = cache["pool_X_z"];   pXl2 = cache["pool_X_l2"]
    py    = cache["pool_y"];     pidx = cache["pool_global_idx"]

    if Kmode == "total":
        # Exactly K total windows regardless of SAMPLING_MODE.
        # Pool is already ordered (contiguous, random, or natural).
        kloc = np.arange(min(K, len(py)), dtype=int)

    elif mode == "natural":
        # Natural per_class: K*n_classes windows in chronological order.
        kloc = np.arange(min(K * len(sc), len(py)), dtype=int)

    else:
        # Contiguous/random per_class: first K per class (nested).
        kloc = (np.concatenate(
                    [pm.get(c, np.array([], dtype=int))[:K] for c in sc])
                if sc else np.array([], dtype=int))

    if len(kloc) == 0:
        return (pidx[:0], pXz[:0], pXl2[:0], py[:0])
    return (pidx[kloc], pXz[kloc], pXl2[kloc], py[kloc])



def budget_axis_label(cfg):
    """Return a human-readable x-axis label for the feedback budget K.
    Accounts for K_MODE and SAMPLING_MODE so figures are self-describing.
    """
    if cfg.get("K_MODE", "per_class") == "total":
        return "K total support windows"
    if cfg.get("SAMPLING_MODE", "contiguous") == "natural":
        return "K-equivalent natural block (K × n_classes windows)"
    return "K support windows per class" + chr(10) + "10s per window → K×10s/class"


def budget_tick_labels(K_vals, cfg):
    """Return x tick labels that match K_MODE and SAMPLING_MODE."""
    if cfg.get("K_MODE", "per_class") == "total":
        return [f"K={k}" + chr(10) + f"({k*10}s total)" for k in K_vals]
    if cfg.get("SAMPLING_MODE", "contiguous") == "natural":
        return [f"K={k}" + chr(10) + "(~K×cls block)" for k in K_vals]
    return [f"K={k}" + chr(10) + f"({k*10}s/cls)" for k in K_vals]


def budget_short_label(K, cfg):
    """Compact label for a single K value in titles and legends."""
    if cfg.get("K_MODE", "per_class") == "total":
        return f"K={K} ({K*10}s total content)"
    if cfg.get("SAMPLING_MODE", "contiguous") == "natural":
        return f"K={K} (~K×classes natural block)"
    return f"K={K} ({K*10}s/class)"
