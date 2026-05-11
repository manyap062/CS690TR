
import numpy as np
from sklearn.preprocessing import StandardScaler, normalize
from .config import REMAP_4CLASS, REMAP_2CLASS, ACTIVITY_NAMES

def apply_label_remap(labels, granularity):
    if granularity == 12:
        return labels.copy(), list(range(12))
    remap = REMAP_4CLASS if granularity == 4 else REMAP_2CLASS
    remapped = np.array([remap[int(l)] for l in labels], dtype=int)
    return remapped, sorted(np.unique(remapped).tolist())

def _apply_label_remap(labels, granularity):
    return apply_label_remap(labels, granularity)

def load_data(cfg, verbose=True):
    npz_path = cfg.get("FEATURES_PATH") or cfg["NPZ_PATH"]
    npz = np.load(npz_path)
    feature_key = cfg.get("FEATURES_KEY", "features")
    label_key = cfg.get("LABELS_KEY", "labels")
    pid_key = cfg.get("PIDS_KEY", "pids")
    required = {feature_key: "features", label_key: "labels", pid_key: "pids"}
    missing = [key for key in required if key not in npz]
    if missing:
        raise KeyError(
            f"Preprocessed feature file {npz_path!r} is missing required array(s): {missing}. "
            f"Available arrays: {list(npz.files)}. Update FEATURES_KEY/LABELS_KEY/PIDS_KEY if needed."
        )
    features_raw = npz[feature_key].astype(np.float32)
    labels_12 = npz[label_key].astype(int)
    pids_raw = npz[pid_key].astype(int)
    N, D = features_raw.shape
    if not cfg["USE_GRAVITY"] and D >= 900:
        features_raw = features_raw.copy()
        features_raw[:, -900:] = 0.0
        if verbose: print("[ABLATION] USE_GRAVITY=False — last 900 dims zeroed.")
    labels_raw, active_classes = apply_label_remap(labels_12, cfg["LABEL_GRANULARITY"])
    if verbose and cfg["LABEL_GRANULARITY"] != 12:
        print(f"[ABLATION] LABEL_GRANULARITY={cfg['LABEL_GRANULARITY']} — labels remapped to {active_classes}")
    subjects = sorted(np.unique(pids_raw).tolist())
    classes = active_classes
    win_per_sub = {pid: int((pids_raw == pid).sum()) for pid in subjects}
    classes_per_sub = {}
    missing_class_subjects = []
    for pid in subjects:
        mask = pids_raw == pid
        sub_cls = sorted(np.unique(labels_raw[mask]).tolist())
        classes_per_sub[pid] = sub_cls
        if len(sub_cls) < len(classes):
            missing_class_subjects.append(pid)
    data = {
        "features": features_raw,
        "labels": labels_raw,
        "labels_12": labels_12,
        "pids": pids_raw,
        "subjects": subjects,
        "classes": classes,
        "n_subjects": len(subjects),
        "n_classes": len(classes),
        "win_per_sub": win_per_sub,
        "classes_per_sub": classes_per_sub,
        "missing_class_subjects": missing_class_subjects,
        "N": N, "D": D,
        "features_path": npz_path,
        "feature_key": feature_key,
        "label_key": label_key,
        "pid_key": pid_key,
    }
    if verbose:
        print("=" * 60)
        print(f"  DATASET SANITY CHECK — {cfg['BODY_LOCATION']}")
        print("=" * 60)
        print(f"  Total windows (N)     : {N:,}")
        print(f"  Feature dimension (D) : {D}")
        if cfg["EXPECTED_D"] is not None:
            status = "[OK]" if D == cfg["EXPECTED_D"] else "[WARNING]"
            print(f"  {status} D={D} (expected {cfg['EXPECTED_D']})")
        print(f"  Subjects              : {len(subjects)}")
        print(f"  Activity classes      : {len(classes)}  → {classes}")
        if missing_class_subjects:
            print("  Partial-class subjects:")
            for pid in missing_class_subjects:
                missing = sorted(set(classes) - set(classes_per_sub[pid]))
                print(f"    [!] S{pid:02d}: {len(classes_per_sub[pid])}/{len(classes)} classes — missing {missing} — {win_per_sub[pid]} windows")
        n_nan = int(np.isnan(features_raw).sum()); n_inf = int(np.isinf(features_raw).sum())
        print(f"  NaN: {n_nan}   Inf: {n_inf}   {'[OK]' if n_nan+n_inf==0 else '[WARNING] Check pipeline'}")
        print("=" * 60)
    return data

def fit_loso_normaliser(train_X_raw):
    scaler = StandardScaler()
    train_X_z = scaler.fit_transform(train_X_raw)
    train_X_l2 = normalize(train_X_z, norm="l2")
    return scaler, train_X_z.astype(np.float32), train_X_l2.astype(np.float32)

def apply_normaliser(scaler, X_raw):
    X_z = scaler.transform(X_raw)
    X_l2 = normalize(X_z, norm="l2")
    return X_z.astype(np.float32), X_l2.astype(np.float32)

def run_global_inspection_if_enabled(data, cfg):
    if not cfg.get("RUN_GLOBAL_INSPECT", False):
        print("[SKIP] Global inspection scaler disabled. Set CFG['RUN_GLOBAL_INSPECT']=True to run it.")
        return None
    scaler = StandardScaler()
    features_z_global = scaler.fit_transform(data["features"])
    features_l2_global = normalize(features_z_global, norm="l2")
    print("Global Z-score statistics (inspection only):")
    print(f"  Mean : {features_z_global.mean():.6f}")
    print(f"  Std  : {features_z_global.std():.6f}")
    return {"scaler": scaler, "features_z_global": features_z_global, "features_l2_global": features_l2_global}
