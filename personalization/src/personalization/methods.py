"""Methods kept in the BioPM personalization pipeline.

Public methods: B0, M2, M3, M4, M5, M6. M2 uses a private prototype-probability helper to
preserve its original hybrid interpolation definition. The helper is not
exposed as a standalone method, CLI option, registry entry, or plot label.
"""
import warnings
import numpy as np
from scipy.special import softmax
from sklearn.semi_supervised import LabelSpreading
from sklearn.exceptions import ConvergenceWarning

from .metrics import _fit_lr, _fit_lr_with_diagnostics, _macro_f1, _probs_to_full, _gini_full, _val_slice
from .b0_cache import get_or_compute_b0_probs, _predict_b0_probs_for_X_z, get_or_train_b0_model, b0_model_path

def _label_spreading_diagnostics(estimator, warns=None):
    conv_warns = [w for w in (warns or []) if issubclass(w.category, ConvergenceWarning)]
    n_iter = getattr(estimator, "n_iter_", None)
    return {
        "label_spreading_status": "fit_completed",
        "label_spreading_n_iter": int(n_iter) if n_iter is not None else None,
        "convergence_warning": bool(conv_warns),
        "convergence_warning_msg": str(conv_warns[0].message) if conv_warns else None,
    }

def method_B0(cache, data, cfg, device="cpu"):
    """
    Cached source-only logistic regression baseline.

    B0 trains on source subjects only (pids != held-out pid), uses fixed
    C=cfg["B0_FIXED_C"] by default, and never uses target support or query
    labels. The trained model is cached per PID; query probabilities are
    cached per (PID, seed) because the fixed query set can vary by seed.
    """
    pred_labels, probs_full, b0_meta = get_or_compute_b0_probs(cache, data, cfg)
    return pred_labels, probs_full, {
        "source": "cached_fixed_C_B0",
        "B0_FIXED_C": cfg["B0_FIXED_C"],
        "B0_USE_CV": cfg.get("B0_USE_CV", False),
        "b0_cache_used": bool(b0_meta.get("cache_hit", False)),
        "C": b0_meta.get("C", cfg["B0_FIXED_C"]),
        "best_C": b0_meta.get("C", cfg["B0_FIXED_C"]),
        "lr_classes": b0_meta.get("lr_classes", []),
        "n_query": b0_meta.get("n_query"),
        "lr_n_iter": b0_meta.get("lr_n_iter"),
        "lr_converged": b0_meta.get("lr_converged"),
        "lr_max_iter": b0_meta.get("lr_max_iter"),
        "lr_solver": b0_meta.get("lr_solver"),
        "convergence_warning": b0_meta.get("convergence_warning", False),
        "convergence_warning_msg": b0_meta.get("convergence_warning_msg"),
    }

def _compute_ncm_probabilities(cache, data, cfg, device="cpu"):
    """
    Nearest Class Mean with CL2N normalisation (SimpleShot variant).

    Algorithm:
        1. L2-normalise all embeddings (already done in cache).
        2. Per observed class: L2-normalised mean of K support embeddings.
        3. Missing classes: global prototype (L2-normed mean over training).
        4. Classify by cosine similarity (= dot product on unit vectors).
        5. Temperature-free softmax over similarities → probabilities.

    This helper is intentionally private and exists only to compute prototype probabilities for M2.
    """
    support_X_l2 = cache["support_X_l2"]
    support_y    = cache["support_y"]
    query_X_l2   = cache["query_X_l2"]
    train_X_l2   = cache["train_X_l2"]
    train_y      = cache["train_y"]
    all_classes  = data["classes"]
    sub_classes     = cache["meta"]["classes_in_subject"]
    support_classes = sorted(np.unique(support_y).tolist())

    # Global prototypes from training subjects
    global_protos = {}
    for cls in all_classes:
        mask = train_y == cls
        if mask.sum() > 0:
            mu = train_X_l2[mask].mean(axis=0)
            global_protos[cls] = mu / (np.linalg.norm(mu) + 1e-12)
        else:
            global_protos[cls] = np.zeros(
                train_X_l2.shape[1], dtype=np.float32)

    # Subject-specific prototypes; fallback to global for missing classes
    protos = {}
    for cls in all_classes:
        if cls in support_classes:
            mask = support_y == cls
            if mask.sum() > 0:
                mu = support_X_l2[mask].mean(axis=0)
                protos[cls] = mu / (np.linalg.norm(mu) + 1e-12)
            else:
                protos[cls] = global_protos[cls]
        else:
            protos[cls] = global_protos[cls]

    proto_matrix = np.stack(
        [protos[cls] for cls in all_classes], axis=0)     # (C, D)
    sim          = query_X_l2 @ proto_matrix.T             # (N, C)
    probs_full   = softmax(sim, axis=1).astype(np.float32)
    pred_labels  = np.array(all_classes)[np.argmax(probs_full, axis=1)]

    return pred_labels, probs_full, {
        "global_fallback_classes": [c for c in all_classes
                                    if c not in support_classes],
    }

def method_M2(cache, data, cfg, device="cpu"):
    """
    Hybrid interpolation: p_final = (1-lambda)*p_B0 + lambda*p_NCM.

    B0 query probabilities come from the shared B0 probability cache, so M2
    does not retrain the source model or run B0 CV. Lambda selection still uses
    the validation slice of support; B0 validation probabilities are computed
    from the cached PID-level B0 model on already-LOSO-scaled validation data.
    """
    all_classes = data["classes"]
    lambdas = cfg["M2_LAMBDAS"]
    pid = cache["pid"]

    # Query distributions: cached B0 + current K-specific NCM.
    _, p_global, b0_meta = get_or_compute_b0_probs(cache, data, cfg)
    _, p_ncm, _ = _compute_ncm_probabilities(cache, data, cfg)

    sX_z = cache["support_X_z"]
    sy = cache["support_y"]
    sX_l2 = cache["support_X_l2"]
    trn_X_z, trn_y, val_X_z, val_y, trn_X_l2, val_X_l2 = _val_slice(
        sX_z, sy, sX_l2, seed=cache["meta"]["seed"])

    best_lambda, best_val_f1, val_used = 0.5, -1.0, False
    if val_X_z is not None and len(val_y) > 0:
        val_used = True
        _, p_g_val, _ = _predict_b0_probs_for_X_z(pid, val_X_z, data, cfg)
        val_cache_q = {**cache,
                       "support_X_z": trn_X_z,
                       "support_y": trn_y,
                       "support_X_l2": trn_X_l2,
                       "query_X_z": val_X_z,
                       "query_X_l2": val_X_l2}
        _, p_n_val, _ = _compute_ncm_probabilities(val_cache_q, data, cfg)
        val_classes = sorted(np.unique(val_y).tolist())
        for lam in lambdas:
            p_mix = (1.0 - lam) * p_g_val + lam * p_n_val
            pred = np.array(all_classes)[np.argmax(p_mix, axis=1)]
            f1 = _macro_f1(val_y, pred, val_classes)
            if f1 > best_val_f1:
                best_val_f1 = f1
                best_lambda = lam

    probs_full = ((1.0 - best_lambda) * p_global +
                  best_lambda * p_ncm).astype(np.float32)
    pred_labels = np.array(all_classes)[np.argmax(probs_full, axis=1)]

    return pred_labels, probs_full, {
        "best_lambda": best_lambda,
        "best_val_f1": best_val_f1,
        "val_used": val_used,
        "b0_source": "cached_fixed_C_B0",
        "b0_cache_used": bool(b0_meta.get("cache_hit", False)),
        "B0_FIXED_C": cfg["B0_FIXED_C"],
    }

def method_M3(cache, data, cfg, device="cpu"):
    """
    Logistic regression fitted on K support windows only.
    C selected from cfg['M3_C_VALUES'] via held-out validation slice.
    Tests whether gradient-based adaptation beats closed-form prototypes.

    Citation (primary — 'Baseline' variant):
        Chen, W.Y. et al. A Closer Look at Few-Shot Classification.
        ICLR, 2019. (We implement 'Baseline', not 'Baseline++';
        'Baseline++' is the cosine-similarity classifier, closer to M4.)
    """
    support_X_z = cache["support_X_z"]
    support_y   = cache["support_y"]
    query_X_z   = cache["query_X_z"]
    all_classes = data["classes"]
    sub_classes = cache["meta"]["classes_in_subject"]

    trn_X_z, trn_y, val_X_z, val_y, _, _ = _val_slice(
        support_X_z, support_y, seed=cache["meta"]["seed"])

    best_C, best_val_f1, val_used = cfg["M3_C_VALUES"][0], -1.0, False

    if val_X_z is not None and len(np.unique(trn_y)) >= 2:
        val_used    = True
        val_classes = sorted(np.unique(val_y).tolist())
        for C in cfg["M3_C_VALUES"]:
            try:
                lr_cv = _fit_lr(trn_X_z, trn_y, C, cfg)
                pp    = lr_cv.predict_proba(val_X_z)
                pf    = _probs_to_full(pp, list(lr_cv.classes_), all_classes)
                pred  = np.array(all_classes)[np.argmax(pf, axis=1)]
                f1    = _macro_f1(val_y, pred, val_classes)
                if f1 > best_val_f1:
                    best_val_f1 = f1
                    best_C      = C
            except Exception:
                continue

    if len(np.unique(support_y)) < 2:
        # Degenerate: fall back to B0
        return method_B0(cache, data, cfg)

    lr_final, _m3_lr_diag = _fit_lr_with_diagnostics(support_X_z, support_y, best_C, cfg)
    probs_partial = lr_final.predict_proba(query_X_z).astype(np.float32)
    probs_full    = _probs_to_full(probs_partial, list(lr_final.classes_),
                                   all_classes)
    pred_labels   = np.array(all_classes)[np.argmax(probs_full, axis=1)]

    return pred_labels, probs_full, {
        "best_C":    best_C,
        "best_val_f1": best_val_f1,
        "val_used":  val_used,
        "fallback":  None,
        **_m3_lr_diag,
    }

def method_M4(cache, data, cfg, device="cpu"):
    """
    Weight imprinting: replace global classifier weight vectors for
    OBSERVED classes with L2-normalised prototypes from K support windows.
    UNOBSERVED classes retain their global weight vectors (re-normalised).
    Bias dropped; temperature τ estimated from original weight norms.

    Key correctness properties:
        - τ computed from lr_global.coef_ BEFORE any copy or mutation.
        - All weight vectors (imprinted and global) re-normalised to unit norm.
        - Bias dropped (scale mismatch between LR bias and cosine scores).
        - scores = τ * (query_X_l2 @ W_normed.T)

    Citation (primary):
        Qi, H., Brown, M. & Lowe, D.G. Low-Shot Learning with Imprinted
        Weights. CVPR, 2018.
    Citation (secondary — HAR application):
        Ganesha, A. et al. FSID: a novel approach to HAR using few-shot
        weight imprinting. Scientific Reports, 2025.
    """
    support_X_l2 = cache["support_X_l2"]
    support_y    = cache["support_y"]
    query_X_l2   = cache["query_X_l2"]
    train_X_z    = cache["train_X_z"]
    train_y      = cache["train_y"]
    all_classes     = data["classes"]
    sub_classes     = cache["meta"]["classes_in_subject"]
    support_classes = sorted(np.unique(support_y).tolist())

    # ── Source-only LR for global weight geometry ────────────────────────
    # Methodology-preserving optimization: under the default fixed-C B0 regime,
    # the cached B0 source LR is trained on the same LOSO source subjects with
    # the same C=1.0 and LR settings that M4 used here. Reuse it per PID.
    # If B0 CV or a non-1.0 fixed C is enabled, fall back to the original M4
    # source-LR fit so M4's definition remains C=1.0.
    _m4_used_cached_source_lr = False
    if (not cfg.get("B0_USE_CV", False)) and float(cfg.get("B0_FIXED_C", 1.0)) == 1.0:
        lr_global, _m4_b0_obj = get_or_train_b0_model(cache["pid"], data, cfg)
        _m4_used_cached_source_lr = True
        _m4_n_iter = getattr(lr_global, "n_iter_", None)
        _m4_n_iter_list = _m4_n_iter.tolist() if _m4_n_iter is not None else None
        _m4_n_iter_max = int(np.max(_m4_n_iter)) if _m4_n_iter is not None else _m4_b0_obj.get("lr_n_iter")
        _m4_lr_diag = {
            "lr_n_iter": _m4_n_iter_list if _m4_n_iter_list is not None else _m4_b0_obj.get("lr_n_iter"),
            "lr_n_iter_max": _m4_n_iter_max,
            "lr_max_iter": cfg.get("LR_MAX_ITER"),
            "lr_converged": _m4_b0_obj.get("lr_converged"),
            "lr_solver": cfg.get("LR_SOLVER"),
            "lr_C": 1.0,
            "convergence_warning": False,
            "convergence_warning_msg": None,
            "source_lr_source": "cached_B0_source_lr",
        }
    else:
        lr_global, _m4_lr_diag = _fit_lr_with_diagnostics(train_X_z, train_y, C=1.0, cfg=cfg)
        _m4_lr_diag["source_lr_source"] = "fresh_M4_source_lr"

    # ── Compute τ from ORIGINAL weights BEFORE any copying or mutation ───
    tau = float(np.clip(
        np.mean(np.linalg.norm(lr_global.coef_, axis=1)),
        1.0, 50.0
    ))

    # ── Copy weight matrix for mutation ───────────────────────────────────
    W          = lr_global.coef_.copy()    # (n_lr_classes, D)
    lr_classes = list(lr_global.classes_)

    # ── Imprint: replace observed-class rows with L2-normed prototypes ───
    for cls in sub_classes:
        mask = support_y == cls
        if mask.sum() == 0:
            continue
        mu = support_X_l2[mask].mean(axis=0)
        mu_normed = mu / (np.linalg.norm(mu) + 1e-12)
        if cls in lr_classes:
            W[lr_classes.index(cls)] = mu_normed

    # ── Re-normalise ALL rows to unit norm (imprinted + kept global) ─────
    W_normed = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)

    # ── Score: temperature-scaled cosine similarity, bias dropped ────────
    scores        = tau * (query_X_l2 @ W_normed.T)
    probs_partial = softmax(scores, axis=1).astype(np.float32)
    probs_full    = _probs_to_full(probs_partial, lr_classes, all_classes)
    pred_labels   = np.array(all_classes)[np.argmax(probs_full, axis=1)]

    _m4_global_kept_classes = [c for c in all_classes if c not in support_classes]
    _m4_source_model_cache_path = (
        b0_model_path(cache["pid"], cfg) if _m4_used_cached_source_lr else None
    )
    _m4_source_model_classes = [int(c) for c in lr_classes]
    _m4_lr_n_iter = _m4_lr_diag.get("lr_n_iter")
    _m4_lr_converged = _m4_lr_diag.get("lr_converged")

    return pred_labels, probs_full, {
        "tau":                tau,
        "imprinted_classes":  support_classes,
        "global_kept_for":    _m4_global_kept_classes,
        "used_cached_source_lr": _m4_used_cached_source_lr,

        # Explicit M4 audit metadata. These duplicate some generic keys so
        # downstream analysis can identify the M4 source-model path clearly
        # without changing old result compatibility.
        "m4_source_model_cache_used":      bool(_m4_used_cached_source_lr),
        "m4_source_model_cache_path":      _m4_source_model_cache_path,
        "m4_source_model_C":               1.0,
        "m4_source_model_classes":         _m4_source_model_classes,
        "m4_imprinted_classes":            [int(c) for c in support_classes],
        "m4_global_kept_classes":          [int(c) for c in _m4_global_kept_classes],
        "m4_lr_n_iter":                    _m4_lr_n_iter,
        "m4_lr_converged":                 _m4_lr_converged,
        "m4_cache_metadata_validated":     bool(_m4_used_cached_source_lr),

        **_m4_lr_diag,
    }

def method_M5(cache, data, cfg, device="cpu"):
    """
    Transductive label spreading (Zhou et al. 2004).
    Builds k-NN graph over combined support (labeled) + query (unlabeled)
    L2-normed embeddings. Propagates labels from support to query nodes.

    Transductive: sees query EMBEDDINGS (not labels) at inference time.
    For missing classes: no labeled seeds — those windows receive labels
    via propagation only (known limitation, documented in method_meta).

    Citation (primary):
        Zhou, D. et al. Learning with Local and Global Consistency.
        NeurIPS, 2004.
    Citation (related — LaplacianShot extends this with EM optimisation):
        Ziko, I.M. et al. Laplacian Regularized Few-Shot Learning.
        ICML, 2020.
    """
    support_X_l2 = cache["support_X_l2"]
    support_y    = cache["support_y"]
    query_X_l2   = cache["query_X_l2"]
    all_classes     = data["classes"]
    sub_classes     = cache["meta"]["classes_in_subject"]
    support_classes = sorted(np.unique(support_y).tolist())

    n_support = len(support_y)
    n_query   = len(query_X_l2)
    k         = cfg["M5_K_NEIGHBORS"]
    alpha     = cfg["M5_ALPHA"]

    # Combined feature matrix: support (labeled) then query (unlabeled)
    X_combined = np.vstack([support_X_l2, query_X_l2])

    # Map class labels to 0-indexed for LabelSpreading
    class_to_idx  = {cls: i for i, cls in enumerate(all_classes)}
    y_support_idx = np.array([class_to_idx[c] for c in support_y])
    y_combined    = np.concatenate([
        y_support_idx,
        -1 * np.ones(n_query, dtype=int)   # -1 = unlabeled
    ])

    ls = LabelSpreading(
        kernel="knn", n_neighbors=k, alpha=alpha,
        max_iter=1000, tol=1e-4, n_jobs=1,
    )
    with warnings.catch_warnings(record=True) as _m5_warns:
        warnings.simplefilter("always", ConvergenceWarning)
        ls.fit(X_combined, y_combined)
    _m5_diag = _label_spreading_diagnostics(ls, _m5_warns)

    ls_classes_idx = list(ls.classes_)
    ls_classes     = [all_classes[i] for i in ls_classes_idx]
    probs_ls       = ls.label_distributions_[n_support:]
    probs_full     = _probs_to_full(
        probs_ls.astype(np.float32), ls_classes, all_classes)

    # Renormalise (LabelSpreading may not sum exactly to 1)
    rs = probs_full.sum(axis=1, keepdims=True)
    rs = np.where(rs == 0, 1.0, rs)
    probs_full = (probs_full / rs).astype(np.float32)

    pred_labels = np.array(all_classes)[np.argmax(probs_full, axis=1)]

    return pred_labels, probs_full, {
        "k_neighbors":            k,
        "alpha":                  alpha,
        "ls_classes":             ls_classes,
        "missing_from_support":   [c for c in all_classes
                                   if c not in support_classes],
        **_m5_diag,
    }

def method_M6(cache, data, cfg, device="cpu"):
    """
    One-round pseudo-label self-training (Lee, 2013).

    Algorithm:
        1. Run B0 on query embeddings; threshold at M6_CONFIDENCE_THRESHOLD.
        2. Combine high-confidence pseudo-labeled query windows with K
           real support windows.
        3. Select C via held-out validation slice (consistent with M2/M3).
        4. Refit LR on combined set; predict on query.

    Over-correction detection saved in method_meta:
        - pseudo_class_counts : per-class pseudo-label counts over ALL classes
        - pseudo_gini         : Gini coefficient over ALL dataset classes
                                (absent classes contribute 0 count)

    Citation (primary):
        Lee, D.-H. Pseudo-Label: The Simple and Efficient Semi-Supervised
        Learning Method for Deep Neural Networks. ICML Workshop, 2013.
    Citation (secondary):
        Tang, C.I. et al. SelfHAR: Improving HAR through Self-training
        with Unlabeled Data. IMWUT, 2021.
        Sohn, K. et al. FixMatch. NeurIPS, 2020. (confidence thresholding)
    """
    support_X_z  = cache["support_X_z"]
    support_y    = cache["support_y"]
    query_X_z    = cache["query_X_z"]
    all_classes  = data["classes"]
    threshold    = cfg["M6_CONFIDENCE_THRESHOLD"]

    # ── Step 1: cached B0 predictions on query ──────────────────────────
    _b0_pred_all, p_global, _b0_meta = get_or_compute_b0_probs(cache, data, cfg)
    max_conf       = p_global.max(axis=1)
    pseudo_mask    = max_conf >= threshold
    pseudo_pred    = np.array(all_classes)[np.argmax(p_global, axis=1)]
    pseudo_labels  = pseudo_pred[pseudo_mask]

    n_pseudo = int(pseudo_mask.sum())

    # ── Over-correction diagnostics ───────────────────────────────────────
    # Count pseudo-labels over ALL dataset classes (absent classes = 0)
    pseudo_class_counts = {
        cls: int(np.sum(pseudo_labels == cls)) for cls in all_classes
    }
    # Gini over ALL classes (absent classes penalise the score)
    pseudo_gini = _gini_full(pseudo_labels, all_classes)

    # ── Step 2: Combine real support + pseudo-labels ──────────────────────
    if n_pseudo > 0:
        pseudo_X_z = query_X_z[pseudo_mask]
        combined_X = np.vstack([support_X_z, pseudo_X_z])
        combined_y = np.concatenate([support_y, pseudo_labels])
    else:
        combined_X = support_X_z
        combined_y = support_y

    combined_classes = sorted(np.unique(combined_y).tolist())

    # ── Step 3: C grid search via validation slice ────────────────────────
    trn_X_z, trn_y, val_X_z, val_y, _, _ = _val_slice(
        combined_X, combined_y, seed=cache["meta"]["seed"])

    best_C, best_val_f1, val_used = cfg["M6_C_VALUES"][0], -1.0, False

    if (val_X_z is not None
            and len(np.unique(trn_y)) >= 2
            and len(val_y) > 0):
        val_used    = True
        val_classes = sorted(np.unique(val_y).tolist())
        for C in cfg["M6_C_VALUES"]:
            try:
                lr_cv = _fit_lr(trn_X_z, trn_y, C, cfg)
                pp    = lr_cv.predict_proba(val_X_z)
                pf    = _probs_to_full(pp, list(lr_cv.classes_), all_classes)
                pred  = np.array(all_classes)[np.argmax(pf, axis=1)]
                f1    = _macro_f1(val_y, pred, val_classes)
                if f1 > best_val_f1:
                    best_val_f1 = f1
                    best_C      = C
            except Exception:
                continue

    # ── Step 4: Refit and predict ─────────────────────────────────────────
    if len(combined_classes) < 2:
        return _b0_pred_all, p_global, \
               {"n_pseudo": 0, "fallback": "B0_single_class",
                "pseudo_class_counts": pseudo_class_counts,
                "pseudo_gini": pseudo_gini,
                "pseudo_fraction": 0.0,
                "b0_source": "cached_fixed_C_B0",
                "b0_cache_used": bool(_b0_meta.get("cache_hit", False))}

    lr_self, _m6_lr_diag = _fit_lr_with_diagnostics(combined_X, combined_y, best_C, cfg)
    probs_partial = lr_self.predict_proba(query_X_z).astype(np.float32)
    probs_full    = _probs_to_full(probs_partial, list(lr_self.classes_),
                                   all_classes)
    pred_labels   = np.array(all_classes)[np.argmax(probs_full, axis=1)]

    return pred_labels, probs_full, {
        "n_pseudo":           n_pseudo,
        "pseudo_fraction":    n_pseudo / max(len(query_X_z), 1),
        "pseudo_class_counts":pseudo_class_counts,
        "pseudo_gini":        pseudo_gini,
        "best_C":             best_C,
        "best_val_f1":        best_val_f1,
        "val_used":           val_used,
        "threshold":          threshold,
        "b0_source":          "cached_fixed_C_B0",
        "b0_cache_used":      bool(_b0_meta.get("cache_hit", False)),
        **_m6_lr_diag,
    }


METHOD_REGISTRY = {
    "B0": (method_B0, "cpu"),
    "M2": (method_M2, "cpu"),
    "M3": (method_M3, "cpu"),
    "M4": (method_M4, "cpu"),
    "M5": (method_M5, "cpu"),
    "M6": (method_M6, "cpu"),
}
