from __future__ import annotations
import argparse
from pathlib import Path
import re
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, roc_auc_score, average_precision_score
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def _load_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"[ERR] file not found: {path}")
    if path.suffixes[-2:] == [".gz"]:
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _feature_cols(df: pd.DataFrame) -> List[str]:
    pat = re.compile(r"^(score|rank)_[1-9]\d*$")
    cols = [c for c in df.columns if pat.match(c)]
    if not cols:
        sys.exit("[ERR] could not find any feature columns like 'score_1' or 'rank_1' in the input tables.")
    cols_score = sorted([c for c in cols if c.startswith("score_")],
                        key=lambda s: int(s.split("_")[1]))
    cols_rank  = sorted([c for c in cols if c.startswith("rank_")],
                        key=lambda s: int(s.split("_")[1]))
    return cols_score + cols_rank


def _build_xy(df_ctx: pd.DataFrame, df_mem: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    feats_ctx = _feature_cols(df_ctx)
    feats_mem = _feature_cols(df_mem)

    if feats_ctx != feats_mem:
        sys.exit(f"[ERR] feature columns mismatch between context and memory:\n"
                 f"  context: {feats_ctx}\n  memory : {feats_mem}")

    X_ctx = df_ctx[feats_ctx].to_numpy(dtype=float)
    X_mem = df_mem[feats_mem].to_numpy(dtype=float)

    y_ctx = np.zeros(len(X_ctx), dtype=np.int64)
    y_mem = np.ones(len(X_mem),  dtype=np.int64)

    X = np.vstack([X_ctx, X_mem])
    y = np.concatenate([y_ctx, y_mem])
    return X, y, feats_ctx


def main():
    ap = argparse.ArgumentParser(description="Train logistic regression from saved vectors.")
    ap.add_argument("--vectors_dir", required=True, help="Directory containing the saved vector files.")
    ap.add_argument("--context_name", default="context_instance_features_desc_order.csv.gz",
                    help="Filename for context vectors (default: context_instance_features_desc_order.csv.gz).")
    ap.add_argument("--memory_name",  default="memory_instance_features_desc_order.csv.gz",
                    help="Filename for memory vectors (default: memory_instance_features_desc_order.csv.gz).")
    ap.add_argument("--standardize", choices=["on", "off"], default="on",
                    help="Apply StandardScaler on features (default: on).")
    ap.add_argument("--class_weight", choices=["balanced", "none"], default="balanced",
                    help="Use class_weight in LogisticRegression (default: balanced).")
    ap.add_argument("--test_size", type=float, default=0.2,
                    help="Test size portion for initial split (default: 0.2).")
    ap.add_argument("--dev_fraction_of_holdout", type=float, default=0.5,
                    help="Fraction of the holdout to use as dev (default: 0.5 → 80/10/10).")
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    vectors_dir = Path(args.vectors_dir)
    f_ctx = vectors_dir / args.context_name
    f_mem = vectors_dir / args.memory_name

    print(f"[INFO] loading\n  context: {f_ctx}\n  memory : {f_mem}")
    df_ctx = _load_table(f_ctx)
    df_mem = _load_table(f_mem)

    # Build X,y (labels: context=0, memory=1)
    X, y, feat_names = _build_xy(df_ctx, df_mem)
    print(f"[INFO] shapes: X={X.shape}, y={y.shape}  (context={np.sum(y==0)}, memory={np.sum(y==1)})")

    # Shuffle split (stratified)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state
    )
    X_dev, X_te, y_dev, y_te = train_test_split(
        X_tmp, y_tmp, test_size=args.dev_fraction_of_holdout, stratify=y_tmp, random_state=args.random_state
    )

    # Optional standardization
    if args.standardize == "on":
        scaler = StandardScaler().fit(X_tr)
        X_tr = scaler.transform(X_tr)
        X_dev = scaler.transform(X_dev)
        X_te = scaler.transform(X_te)

    # Model
    cw = None if args.class_weight == "none" else "balanced"
    clf = LogisticRegression(max_iter=1000, solver="lbfgs", class_weight=cw)
    clf.fit(X_tr, y_tr)

    # Scores for AUC
    def _scores(clf, Z):
        if hasattr(clf, "predict_proba"):
            P = clf.predict_proba(Z)
            if P is not None and P.ndim == 2 and P.shape[1] >= 2:
                return P[:, 1]
        if hasattr(clf, "decision_function"):
            s = clf.decision_function(Z)
            return s.ravel()
        return clf.predict(Z).astype(float)

    # Evaluate
    from collections import Counter
    y_dev_hat = clf.predict(X_dev)
    y_te_hat  = clf.predict(X_te)
    s_dev = _scores(clf, X_dev)
    s_te  = _scores(clf, X_te)

    # Metrics
    def _safe_auc(y_true, scores):
        try:
            return float(roc_auc_score(y_true, scores))
        except Exception:
            return float("nan")

    acc_dev = float(accuracy_score(y_dev, y_dev_hat))
    acc_te  = float(accuracy_score(y_te,  y_te_hat))
    bal_dev = float(balanced_accuracy_score(y_dev, y_dev_hat))
    bal_te  = float(balanced_accuracy_score(y_te,  y_te_hat))
    auc_dev = _safe_auc(y_dev, s_dev)
    auc_te  = _safe_auc(y_te,  s_te)
    ap_dev  = float(average_precision_score(y_dev, s_dev)) if np.isfinite(auc_dev) else float("nan")
    ap_te   = float(average_precision_score(y_te,  s_te)) if np.isfinite(auc_te)  else float("nan")

    print(f"[RESULT] dev  accuracy: {acc_dev:.6f}  balanced_acc: {bal_dev:.6f}  auc_roc: {auc_dev:.6f}  pr_auc: {ap_dev:.6f}")
    print(f"[RESULT] test accuracy: {acc_te:.6f}  balanced_acc: {bal_te:.6f}  auc_roc: {auc_te:.6f}  pr_auc: {ap_te:.6f}")
    print(f"[CHECK]  dev labels: {Counter(y_dev)}, preds: {Counter(y_dev_hat)}")
    print(f"[CHECK]  test labels: {Counter(y_te)}, preds: {Counter(y_te_hat)}")


if __name__ == "__main__":
    main()
