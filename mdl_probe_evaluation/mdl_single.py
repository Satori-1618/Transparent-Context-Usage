# repo_root/mdl_probe_evaluation/mdl_single.py
#!/usr/bin/env python3
"""
MDL-probe (prequential coding) on explanation features


- Single-context datasets: Top-K from the single segment (e.g., 'context' or 'irrel_ctx').
- Dual-context datasets: Top-K from seg-1 + Top-K from seg-2 (concatenated).
- Labels are the two JSON sides resolved via core.resolve(...).

Outputs:
  * stdout: a single number (controlled by --output: bits | acc | total_bits)
  * results/mdl_probe/<exp-id>/mdl_probe.csv for provenance

Where exp-id = <model>_<base-or-default>_<dataset>_<method>_k<TOPK>_<vector_mode>_<order>

Credits: Legacy pipeline by @sagnikrayc (see README and CONTRIBUTORS.md).
"""

from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import numpy as np

try:
    from explanation_evaluation.core import resolve, make_loader, AttrX
except ModuleNotFoundError:
    sys.exit("[ERR] Import failure: make sure 'explanation_evaluation/core.py' is available.")


RAW_SCORE_KEYS = ("scores_raw", "attr_raw", "raw_scores", "scores_orig")
DUAL_DATASETS = {
    "double_conflicting", "double_conflicting_swap", "mixed", "irrelevant_swap"
}

def _extract_scores(rec: dict, *, score_source: str) -> np.ndarray:
    """Return the score vector according to score_source."""
    def _raw_or_none():
        for k in RAW_SCORE_KEYS:
            v = rec.get(k)
            if isinstance(v, (list, tuple, np.ndarray)):
                return np.asarray(v, dtype=float)
        return None

    if score_source == "normalized":
        if "scores" not in rec:
            raise RuntimeError("normalized requested but 'scores' missing")
        return np.asarray(rec["scores"], dtype=float)

    if score_source == "raw":
        v = _raw_or_none()
        if v is None:
            raise RuntimeError(
                f"raw requested; none of {list(RAW_SCORE_KEYS)} present. "
                f"Available keys: {list(rec.keys())[:20]}..."
            )
        return v

    # auto
    v = _raw_or_none()
    if v is not None:
        return v
    if "scores" in rec:
        return np.asarray(rec["scores"], dtype=float)
    raise RuntimeError("No usable score field found (raw or normalized).")

def _topk_segment(rec: dict, *, k: int, order: str, seg_label: str, score_source: str) -> Tuple[List[float], List[int]]:
    """
    Return (scores, global_ranks) for top-k tokens in seg_label.
    Selection: top-k by the chosen score_source.
    Vector order: 'desc' by selected scores or 'prompt' by original char position.
    Padding: scores→0.0, ranks→k+1 if <k tokens in the segment.
    """
    seg_idx = [i for i, seg in enumerate(rec.get("segment", [])) if seg == seg_label]
    if not seg_idx:
        return [0.0] * k, [k + 1] * k

    scores_all_full = _extract_scores(rec, score_source=score_source)
    scores_all = np.array([scores_all_full[i] for i in seg_idx], dtype=float)
    ranks_all  = np.array([rec["pos_rank"][i] for i in seg_idx], dtype=int)
    char_pos_full = rec.get("char_pos", [0] * len(scores_all_full))
    pos_all = np.array([char_pos_full[i] for i in seg_idx], dtype=int)

    top_sel = np.argsort(scores_all)[::-1][:k]
    sel_scores = scores_all[top_sel]
    sel_ranks  = ranks_all[top_sel]
    sel_pos    = pos_all[top_sel]

    order_idx  = np.argsort(sel_pos) if order == "prompt" else np.argsort(sel_scores)[::-1]
    top_scores = sel_scores[order_idx].tolist()
    top_ranks  = sel_ranks[order_idx].tolist()

    pad = k - len(top_scores)
    if pad > 0:
        top_scores += [0.0] * pad
        top_ranks  += [k + 1] * pad
    return top_scores, top_ranks

def _infer_seg_label(records: List[dict]) -> str:
    if not records:
        return "context"
    labels = set(records[0].get("segment", []))
    for cand in ("context", "irrel_ctx", "orig_ctx", "context1", "context2"):
        if cand in labels:
            return cand
    return next(iter(labels)) if labels else "context"

def _build_vectors_single(recs: List[dict], *, k: int, mode: str, order: str, seg: str, score_source: str) -> np.ndarray:
    vecs: List[List[float]] = []
    use_src = score_source if mode.lower() in ("score_only", "score_and_rank") else "normalized"
    for rec in recs:
        s, r = _topk_segment(rec, k=k, order=order, seg_label=seg, score_source=use_src)
        if mode == "score_only":
            vec = s
        elif mode == "rank_only":
            vec = r
        elif mode == "score_and_rank":
            vec = s + r
        else:
            raise ValueError("vector_mode must be score_only | rank_only | score_and_rank")
        vecs.append(vec)
    return np.asarray(vecs, dtype=np.float64, order="C")

def _build_vectors_dual(recs: List[dict], *, k: int, mode: str, order: str, seg1: str, seg2: str, score_source: str) -> np.ndarray:
    """Concatenate top-K for seg1 and top-K for seg2 (ranked separately)."""
    vecs: List[List[float]] = []
    use_src = score_source if mode.lower() in ("score_only", "score_and_rank") else "normalized"
    for rec in recs:
        s1, r1 = _topk_segment(rec, k=k, order=order, seg_label=seg1, score_source=use_src)
        s2, r2 = _topk_segment(rec, k=k, order=order, seg_label=seg2, score_source=use_src)
        if mode == "score_only":
            vec = s1 + s2
        elif mode == "rank_only":
            vec = r1 + r2
        elif mode == "score_and_rank":
            vec = s1 + s2 + r1 + r2
        else:
            raise ValueError("vector_mode must be score_only | rank_only | score_and_rank")
        vecs.append(vec)
    return np.asarray(vecs, dtype=np.float64, order="C")

def _choose_seg_labels(dataset: str, sample_rec: dict, fallback: Tuple[str, str]) -> Tuple[str, str]:
    """Pick segment names for Context-1 and Context-2 from record content."""
    segs = set(sample_rec.get("segment", []))

    def pick(cands: List[str], default: str) -> str:
        for c in cands:
            if c in segs:
                return c
        return default

    if dataset in ("double_conflicting", "double_conflicting_swap", "mixed"):
        c1 = pick(["context1", "orig_ctx"], fallback[0])
        c2 = pick(["context2", "context"], fallback[1])
        if c1 == c2 and "context" in segs:
            c2 = "context"
        return c1, c2

    # irrelevant_swap: context vs irrelevant
    c1 = pick(["irrel_ctx", "irrelevant", "irrelevant_ctx"], fallback[0])
    c2 = pick(["context", "orig_ctx", "conflict_ctx"], fallback[1])
    if c1 == c2 and "context" in segs:
        c2 = "context"
    return c1, c2


def _prequential_once(X: np.ndarray, y: np.ndarray, *, warmup: int, clf_kind: str, seed: int) -> dict:
    """
    Online prequential coding with StandardScaler + SGD/MLP.

    Ensures:
      • X is float64 C-contiguous; y is int64
      • First update trains on a warmup chunk
      • For SGD, uses shuffle=False and passes classes on first call
      • Bits are computed per-example before the example is added to the model
    """

    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)

    n = len(X)
    if n == 0:
        return {
            "coded_examples": 0,
            "total_bits": float("nan"),
            "avg_bits_per_example": float("nan"),
            "accuracy": float("nan"),
            "warmup_used": 0,
        }


    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    X, y = X[idx], y[idx]


    warmup = int(warmup)
    warmup = max(64, min(warmup, max(64, n // 5)))
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xw = scaler.fit_transform(X[:warmup])


    if clf_kind == "mlp":
        base = MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            alpha=1e-4,
            random_state=seed,
            max_iter=1,
            warm_start=True,
        )

        base.fit(Xw, y[:warmup])

        def _predict_proba(Z):
            return base.predict_proba(Z)

        def _predict(Z):
            return base.predict(Z)

        def _update(Zb, yb):

            base.fit(Zb, yb)

    else:  # "sgd" (default)
        base = SGDClassifier(
            loss="log_loss",
            alpha=1e-4,
            random_state=seed,
            shuffle=False,
        )

        base.partial_fit(Xw, y[:warmup], classes=np.array([0, 1], dtype=np.int64))

        def _predict_proba(Z):
            return base.predict_proba(Z)

        def _predict(Z):
            return base.predict(Z)

        def _update(Zb, yb):
            base.partial_fit(Zb, yb)

    # ---- prequential coding loop ---------------------------------------------
    bits_total = 0.0
    coded = 0
    correct = 0

    BATCH = 128
    bufX, bufy = [], []

    for i in range(warmup, n):
        xi = X[i : i + 1]
        xi_s = scaler.transform(xi)


        py = float(_predict_proba(xi_s)[0, int(y[i])])
        if not np.isfinite(py):
            py = 1e-12
        py = min(max(py, 1e-12), 1.0 - 1e-12)
        bits_total += -math.log(py, 2)
        coded += 1


        pred = int(_predict(xi_s)[0])
        correct += int(pred == int(y[i]))


        bufX.append(xi[0])
        bufy.append(int(y[i]))

        if len(bufX) >= BATCH:
            arr = np.ascontiguousarray(np.vstack(bufX), dtype=np.float64)
            yb  = np.asarray(bufy, dtype=np.int64)
            scaler.partial_fit(arr)
            _update(scaler.transform(arr), yb)
            bufX, bufy = [], []


    if bufX:
        arr = np.ascontiguousarray(np.vstack(bufX), dtype=np.float64)
        yb  = np.asarray(bufy, dtype=np.int64)
        scaler.partial_fit(arr)
        _update(scaler.transform(arr), yb)

    return {
        "coded_examples": coded,
        "total_bits": bits_total,
        "avg_bits_per_example": (bits_total / coded) if coded else float("nan"),
        "accuracy": (correct / coded) if coded else float("nan"),
        "warmup_used": warmup,
    }


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["conflicting", "irrelevant", "double_conflicting", "double_conflicting_swap", "mixed", "irrelevant_swap"])
    ap.add_argument("--method", required=True, choices=["abl", "grad", "attn", "mi"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--base_dataset", default="")
    ap.add_argument("--limit", type=int, default=1000)

    # feature building (as in mi_single)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--vector_mode", choices=["score_only", "rank_only", "score_and_rank"], default="score_only")
    ap.add_argument("--order", choices=["desc", "prompt"], default="desc")
    ap.add_argument("--score_source", choices=["normalized", "raw", "auto"], default="auto")
    ap.add_argument("--drop_nan_records", choices=["off", "segment", "global"], default="segment")

    # mdl-probe config
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=512)
    ap.add_argument("--clf", choices=["sgd", "mlp"], default="sgd")
    ap.add_argument("--seed", type=int, default=42)

    # output selection
    ap.add_argument("--output", choices=["bits", "acc", "total_bits"], default="bits")
    ap.add_argument("--save_csv", action="store_true")
    ap.add_argument("--results_root", default="results/mdl_probe")

    return ap.parse_args()

def main():
    args = parse_args()

    # resolve the pair of JSONs
    fA, fB, _groups, _paired = resolve(args.dataset, args.model, args.method, args.base_dataset)
    ext = AttrX(model_id=args.model)


    loader = make_loader(args.dataset, ext)
    recA = loader(fA)
    recB = loader(fB)



    recA, recB = recA[: args.limit], recB[: args.limit]

    # construct features and labels
    is_dual = args.dataset in DUAL_DATASETS
    if is_dual:

        sample = recA[0] if recA else (recB[0] if recB else {"segment": []})
        seg1, seg2 = _choose_seg_labels(args.dataset, sample, fallback=("context1", "context2"))


        def _finite_multi(rec):
            use_src = args.score_source if args.vector_mode in ("score_only", "score_and_rank") else "normalized"
            try:
                arr = _extract_scores(rec, score_source=use_src)
            except Exception:
                return False
            if args.drop_nan_records == "global":
                return np.isfinite(arr).all()
            if args.drop_nan_records == "segment":
                keep = [i for i, g in enumerate(rec.get("segment", [])) if g in (seg1, seg2)]
                if not keep: return True
                return np.isfinite(arr[keep]).all()
            return True

        if args.drop_nan_records in ("global", "segment"):
            recA = [r for r in recA if _finite_multi(r)]
            recB = [r for r in recB if _finite_multi(r)]

        XA = _build_vectors_dual(recA, k=args.topk, mode=args.vector_mode, order=args.order, seg1=seg1, seg2=seg2, score_source=args.score_source)
        XB = _build_vectors_dual(recB, k=args.topk, mode=args.vector_mode, order=args.order, seg1=seg1, seg2=seg2, score_source=args.score_source)
        yA = np.zeros(len(XA), dtype=np.int64)
        yB = np.ones(len(XB), dtype=np.int64)
        X = np.vstack([XA, XB]) if len(XA) and len(XB) else (XA if len(XA) else XB)
        y = np.concatenate([yA, yB]) if len(yA) and len(yB) else (yA if len(yA) else yB)
    else:
        seg = _infer_seg_label(recA)
        def _finite_single(rec):
            use_src = args.score_source if args.vector_mode in ("score_only", "score_and_rank") else "normalized"
            try:
                arr = _extract_scores(rec, score_source=use_src)
            except Exception:
                return False
            if args.drop_nan_records == "global":
                return np.isfinite(arr).all()
            if args.drop_nan_records == "segment":
                keep = [i for i, g in enumerate(rec.get("segment", [])) if g == seg]
                if not keep: return True
                return np.isfinite(arr[keep]).all()
            return True

        if args.drop_nan_records in ("global", "segment"):
            recA = [r for r in recA if _finite_single(r)]
            recB = [r for r in recB if _finite_single(r)]

        XA = _build_vectors_single(recA, k=args.topk, mode=args.vector_mode, order=args.order, seg=seg, score_source=args.score_source)
        XB = _build_vectors_single(recB, k=args.topk, mode=args.vector_mode, order=args.order, seg=seg, score_source=args.score_source)
        yA = np.zeros(len(XA), dtype=np.int64)  # A-side → 0
        yB = np.ones(len(XB), dtype=np.int64)   # B-side → 1
        X = np.vstack([XA, XB]); y = np.concatenate([yA, yB])

    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if X.size == 0 or y.size == 0:
        sys.exit("[ERR] No features or labels remain.")

    # multiple prequential runs
    rng = np.random.RandomState(args.seed)
    seeds = [int(s) for s in rng.randint(0, 2**31 - 1, size=args.runs)]
    results = [_prequential_once(X, y, warmup=args.warmup, clf_kind=args.clf, seed=s) for s in seeds]

    def _mean(key):
        vals = [r[key] for r in results if not math.isnan(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    out = {
        "avg_bits_per_example": _mean("avg_bits_per_example"),
        "std_bits_per_example": float(np.std([r["avg_bits_per_example"] for r in results if not math.isnan(r["avg_bits_per_example"])])) if results else float("nan"),
        "avg_accuracy": _mean("accuracy"),
        "std_accuracy": float(np.std([r["accuracy"] for r in results if not math.isnan(r["accuracy"])])) if results else float("nan"),
        "avg_total_bits": _mean("total_bits"),
        "avg_coded_examples": _mean("coded_examples"),
        "runs": len(results),
        "warmup": args.warmup,
        "topk": args.topk,
        "vector_mode": args.vector_mode,
        "order": args.order,
        "score_source": args.score_source,
        "drop_nan_records": args.drop_nan_records,
        "clf": args.clf,
    }


    if args.output == "acc":
        print(f"{out['avg_accuracy']:.6f}")
    elif args.output == "total_bits":
        print(f"{out['avg_total_bits']:.6f}")
    else:  # bits (per example)
        print(f"{out['avg_bits_per_example']:.6f}")


    if args.save_csv:
        exp_id = f"{Path(args.model).name}_{args.base_dataset or 'default'}_" \
                 f"{args.dataset}_{args.method}_k{args.topk}_{args.vector_mode}_{args.order}".replace('/', '-')
        out_dir = Path(args.results_root) / exp_id
        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([out]).to_csv(out_dir / "mdl_probe.csv", index=False)

if __name__ == "__main__":
    main()
