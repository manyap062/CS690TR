#!/usr/bin/env python3
"""
CS690R Final Project BioPM personalization experiment.

Pipeline:
  1. sanity_check()- 5 fold per-subject CV to verify features
  2. run_loso_experiment()- LOSO loop
  3. plot_results()- accuracy vs K curves& per-subject analysis

Usage:
  python starter_project/my_project.py --features features/biopm_features.npz
  python starter_project/my_project.py --sanity_only
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
#FEATURES_PATH = "features/biopm_features.npz"
FEATURES_PATH = "features/back.npz"
OUTPUT_DIR    = "results/"

def load_features(path):
    """Load BioPM features from .npz file."""
    data = np.load(path)
    X    = data['features'].astype(np.float32)   # (N, 1028)
    y    = data['labels'].astype(int)             # (N,)
    pids = data['pids'].astype(int)               # (N,)
    print(f"Loaded {X.shape[0]} windows, {X.shape[1]}-d features")
    print(f"  Labels:   {sorted(np.unique(y).tolist())}")
    print(f"  Subjects: {sorted(np.unique(pids).tolist())}")
    return X, y, pids


# Step 1: Sanity check, 5 fold subject-wise CV
def sanity_check(X, y, pids):
    """
    Four diagnostics to understand feature quality.
    Comment out any section you don't need.

    Target: ~65-79% acc (Feng paper, left-wrist SVM).
    """
    import time
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score
    from collections import Counter


    subjects  = np.array(sorted(np.unique(pids)))
    n_folds   = 5
    fold_size = len(subjects) // n_folds
    N_TRAIN_MAX = 8000   # subsample cap per fold for slow models

    def cv_score_subsampled(X_feat, label, clf_fn, n_train=N_TRAIN_MAX, seed=0):
        """5-fold subject-wise CV with per-fold train subsampling for speed.
        Test set is always full (predictions are cheap)."""
        rng = np.random.default_rng(seed)
        accs, f1s = [], []
        for fold in range(n_folds):
            test_subs  = subjects[fold * fold_size:(fold + 1) * fold_size]
            train_mask = ~np.isin(pids, test_subs)
            test_mask  =  np.isin(pids, test_subs)
            scaler = StandardScaler()
            X_tr_full = scaler.fit_transform(X_feat[train_mask])
            X_te      = scaler.transform(X_feat[test_mask])
            y_tr_full = label[train_mask]
            idx = rng.choice(len(X_tr_full), size=min(n_train, len(X_tr_full)), replace=False)
            clf = clf_fn()
            clf.fit(X_tr_full[idx], y_tr_full[idx])
            pred = clf.predict(X_te)
            accs.append(accuracy_score(label[test_mask], pred))
            f1s.append(f1_score(label[test_mask], pred, average='macro'))
        return np.mean(accs), np.std(accs), np.mean(f1s), np.std(f1s)

    print("\nTest 1: class balance")
    counts = Counter(y)
    total  = len(y)
    for cls in sorted(counts):
        print(f"  Label {cls:>2}: {counts[cls]:>5} windows  ({counts[cls]/total*100:.1f}%)")

    print(f"\nTest 2: SVM variants (with subsampled training for speed)")
    models = [
        ('LinearSVC C=0.1',      lambda: LinearSVC(C=0.1, max_iter=10000, dual=False, tol=1e-3)),
        ('LinearSVC C=1',        lambda: LinearSVC(C=1.0, max_iter=10000, dual=False, tol=1e-3)),
        ('HistGradientBoosting', lambda: HistGradientBoostingClassifier(max_iter=200, early_stopping=True)),
    ]
    print(f"  {'Model':<30} {'Acc':>6} {'±':>6}  {'F1':>6} {'±':>6}  {'wall':>7}")
    for name, clf_fn in models:
        print(f"  Running {name}", flush=True)
        t0 = time.time()
        acc, acc_std, f1, f1_std = cv_score_subsampled(X, y, clf_fn)
        dt = time.time() - t0
        print(f"  {name:<30} {acc:.3f}  {acc_std:.3f}   {f1:.3f}  {f1_std:.3f}  {dt:>6.1f}s")

    print(f"\nTest 3: feature subsets (ablation, subsampled)")
    subsets = {
        'full (1028-d)':        X,
        'tokens only (128-d)':  X[:, :128],
        'gravity only (900-d)': X[:, 128:],
    }
    for name, X_sub in subsets.items():
        print(f"  Running LR on {name}", flush=True)
        t0 = time.time()
        acc, acc_std, f1, f1_std = cv_score_subsampled(
            X_sub, y, lambda: LogisticRegression(C=0.1, max_iter=2000, solver='lbfgs'))
        dt = time.time() - t0
        print(f"  {name:<25} acc={acc:.3f}±{acc_std:.3f}  macro-F1={f1:.3f}±{f1_std:.3f}  ({dt:.1f}s)")

# Step 2: LOSO personalization experiment

def run_loso_experiment(X, y, pids,
                        K_values=(5, 10, 20, 50, 100),
                        n_seeds=5):
    """
    For each subject S (LOO):
      - Train population LR on other 29 subjects
      - From S's windows, sample K as personalization data; rest = test set
      - Condition 1: predict with population model directly
      - Condition 2 (personalized): retrain LR on 29 subjects + K from S
      - Repeat n_seeds times with different random samples of K windows

    Return dict with (subject_id, K, seed, condition) keys and accuracy
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score



def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--features",     default=FEATURES_PATH)
    p.add_argument("--output_dir",   default=OUTPUT_DIR)
    p.add_argument("--sanity_only",  action="store_true",
                   help="Only run sanity check")
    p.add_argument("--K_values",     nargs="+", type=int,
                   default=[5, 10, 20, 50, 100])
    p.add_argument("--n_seeds",      type=int, default=5)
    return p.parse_args()


def main():
    args = parse_args()

    print("CS690R BioPM Personalization Experiment")

    if not os.path.exists(args.features):
        print(f"features file not found: {args.features}")
        sys.exit(1)

    X, y, pids = load_features(args.features)

    sanity_check(X, y, pids)

    if args.sanity_only:
        return

    # results = run_loso_experiment(X, y, pids,
    #                               K_values=tuple(args.K_values),
    #                               n_seeds=args.n_seeds)

    # os.makedirs(args.output_dir, exist_ok=True)
    # np.save(os.path.join(args.output_dir, "loso_results.npy"), results)

    print(f"\nResults saved to {args.output_dir}")


if __name__ == "__main__":
    main()
