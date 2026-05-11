
import warnings
import inspect
import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

def _macro_f1(y_true, y_pred, labels):
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))

def _probs_to_full(probs_partial, classes_partial, all_classes):
    N = probs_partial.shape[0]
    C = len(all_classes)
    probs_full = np.zeros((N, C), dtype=np.float32)
    for i, cls in enumerate(classes_partial):
        if cls in all_classes:
            probs_full[:, all_classes.index(cls)] = probs_partial[:, i]
    row_sums = probs_full.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1.0, row_sums)
    return probs_full / row_sums

def _row_normalise(cm):
    rs = cm.sum(axis=1, keepdims=True)
    rs = np.where(rs == 0, 1, rs)
    return cm / rs

def _gini_full(pseudo_labels, all_classes):
    counts = np.array([np.sum(np.asarray(pseudo_labels) == cls) for cls in all_classes], dtype=float)
    n = len(counts); total = counts.sum()
    if total == 0: return 0.0
    counts_sorted = np.sort(counts)
    cumsum = np.cumsum(counts_sorted)
    return float((n + 1 - 2 * cumsum.sum() / total) / n)

def _val_slice(X_z, y, X_l2=None, val_frac=0.10, min_val_windows=2, seed=42):
    n = len(y)
    n_val = max(1, int(n * val_frac))
    if n <= n_val or n_val < min_val_windows:
        if X_l2 is not None:
            return X_z, y, None, None, X_l2, None
        return X_z, y, None, None, None, None
    rng = np.random.RandomState(seed)
    shuf = rng.permutation(n)
    X_z = X_z[shuf]; y = y[shuf]
    if X_l2 is not None: X_l2 = X_l2[shuf]
    trn_X_z = X_z[:-n_val]; val_X_z = X_z[-n_val:]
    trn_y = y[:-n_val]; val_y = y[-n_val:]
    trn_X_l2 = X_l2[:-n_val] if X_l2 is not None else None
    val_X_l2 = X_l2[-n_val:] if X_l2 is not None else None
    return trn_X_z, trn_y, val_X_z, val_y, trn_X_l2, val_X_l2

def _fit_lr(X, y, C, cfg):
    """Fit LogisticRegression across sklearn versions.

    scikit-learn >=1.7 removed the multi_class keyword. Older versions still
    accept it. Keep CFG["LR_MULTI_CLASS"] in fingerprints/metadata for
    reproducibility, but pass it only when the installed sklearn exposes the
    parameter.
    """
    kwargs = {
        "C": C,
        "max_iter": cfg["LR_MAX_ITER"],
        "solver": cfg["LR_SOLVER"],
        "random_state": cfg["GLOBAL_SEED"],
    }
    if "multi_class" in inspect.signature(LogisticRegression).parameters:
        kwargs["multi_class"] = cfg.get("LR_MULTI_CLASS", "multinomial")
    lr = LogisticRegression(**kwargs)
    lr.fit(X, y)
    return lr

def _fit_lr_with_diagnostics(X, y, C, cfg):
    with warnings.catch_warnings(record=True) as _warns:
        warnings.simplefilter("always", ConvergenceWarning)
        clf = _fit_lr(X, y, C, cfg)
    conv_warns = [w for w in _warns if issubclass(w.category, ConvergenceWarning)]
    n_iter = getattr(clf, "n_iter_", None)
    n_iter_list = n_iter.tolist() if n_iter is not None else None
    n_iter_max = int(np.max(n_iter)) if n_iter is not None else None
    diag = {
        "lr_n_iter": n_iter_list,
        "lr_n_iter_max": n_iter_max,
        "lr_max_iter": cfg.get("LR_MAX_ITER"),
        "lr_converged": (n_iter_max < cfg.get("LR_MAX_ITER") if n_iter_max is not None else None),
        "lr_solver": cfg.get("LR_SOLVER"),
        "lr_C": C,
        "convergence_warning": bool(conv_warns),
        "convergence_warning_msg": str(conv_warns[0].message) if conv_warns else None,
    }
    if conv_warns:
        diag["lr_converged"] = False
    return clf, diag
