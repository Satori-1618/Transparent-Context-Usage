#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mutual-information (MI) single-number evaluator.

- Uses the same dataset names and loader plumbing as single_metric.py:
    datasets: conflicting | irrelevant | double_conflicting | mixed
              | double_conflicting_swap | irrelevant_swap
- Works for any explanation method: abl | grad | attn | mi

Feature construction:
  • single-context datasets (conflicting, irrelevant):
      build Top-K feature vector for the (single) context segment.
      Labels: A-side JSON → 0, B-side JSON → 1
      (A is context/irrel_ctx; B is memory.)

  • two-context datasets (double_conflicting*, mixed, irrelevant_swap):
      build Top-K vectors for seg1 and seg2 separately, then concatenate.
      Labels: A-side JSON → 0, B-side JSON → 1
      (Seg names are discovered from the records; typically context1/context2.)

Scores:
  - By default we auto-pick "raw" score field if present (scores_raw/attr_raw/…),
    otherwise we fall back to normalized "scores".
  - Vector modes:
        score_only       → [top-K scores]      (per segment; concat for dual)
        rank_only        → [top-K ranks]       (1 = highest among segment)
        score_and_rank   → [scores + ranks]

NaN/Inf handling:
  - Disabled by default; can enable with --drop_nan_records {segment|global}.

MI estimator:
  - Simple kNN plug-in estimator on standardized features.
  - Output metric: --output {mi|nmi|nmi_raw|Hy}, units --units {bits|nats}
    * mi      : I(X;Y)
    * nmi     : clipped I(X;Y)/H(Y) in [0,1]
    * nmi_raw : raw ratio I/H(Y) (can be <0 or >1 in practice)
    * Hy      : H(Y)

Examples:
  # MI (bits) for double_conflicting, using gradient attributions (Top-10 scores)
  python -m explanation_evaluation.mi_single \
    --dataset double_conflicting --method grad \
    --model EleutherAI/pythia-6.9b --topk 10 --vector_mode score_only --units bits

  # Normalized MI on mixed (Top-5, score+rank), neighbors=7
  python -m explanation_evaluation.mi_single \
    --dataset mixed --method abl --model Qwen/Qwen2.5-7B \
    --topk 5 --vector_mode score_and_rank --neighbors 7 --output nmi
"""

from __future__ import annotations
import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np


from explanation_evaluation.core import resolve, make_loader, AttrX

# ------------------------------ constants ---------------------------------
DUAL_DATASETS = {
    "double_conflicting",
    "double_conflicting_swap",
    "mixed",
    "irrelevant_swap",
}
SINGLE_DATASETS = {"conflicting", "irrelevant"}

RAW_SCORE_KEYS = ("scores_raw", "attr_raw", "raw_scores", "scores_orig")


# ----------------------------- feature utils ------------------------------
def _extract_scores(rec: dict, *, score_source: str) -> np.ndarray:
    """
    Select score field:
      score_source='raw'         → prefer scores in RAW_SCORE_KEYS (array-like)
      score_source='normalized'  → use rec['scores']
      score_source='auto'        → raw if present else rec['scores']
    Returns np.ndarray[float].
    """
    def _has_raw():
        for k in RAW_SCORE_KEYS:
            v = rec.get(k, None)
            if isinstance(v, (list, tuple, np.ndarray)):
                return np.asarray(v, dtype=float)
        return None

    if score_source == "normalized":
        if "scores" not in rec:
            raise RuntimeError("normalized scores requested but 'scores' not in record")
        return np.asarray(rec["scores"], dtype=float)

    if score_source == "raw":
        v = _has_raw()
        if v is None:
            raise RuntimeError(f"raw scores requested but none of {RAW_SCORE_KEYS} present")
        return v


    v = _has_raw()
    if v is not None:
        return v
    if "scores" in rec:
        return np.asarray(rec["scores"], dtype=float)
    raise RuntimeError("no usable score field found (raw or normalized)")


def _topk_for_segment(
    rec: dict,
    *,
    k: int,
    seg_label: str,
    order: str,
    score_source: str,
) -> Tuple[List[float], List[int]]:
    """
    Return (scores_topk, global_ranks_topk) for the chosen `seg_label`.
    Selection is by **segment-local Top-K** using the selected score_source.
    When a segment has <K tokens → pad scores with 0.0, ranks with (K+1).
    """
    seg_idx = [i for i, seg in enumerate(rec.get("segment", [])) if seg == seg_label]
    if not seg_idx:
        return [0.0] * k, [k + 1] * k

    all_scores_full = _extract_scores(rec, score_source=score_source)
    all_scores = np.array([all_scores_full[i] for i in seg_idx], dtype=float)


    all_ranks = np.array([rec["pos_rank"][i] for i in seg_idx], dtype=int)


    char_pos_full = rec.get("char_pos", [0] * len(all_scores_full))
    all_pos = np.array([char_pos_full[i] for i in seg_idx], dtype=int)


    sel = np.argsort(all_scores)[::-1][:k]
    s_sel = all_scores[sel]
    r_sel = all_ranks[sel]
    p_sel = all_pos[sel]


    order_idx = np.argsort(p_sel) if order == "prompt" else np.argsort(s_sel)[::-1]
    s_top = s_sel[order_idx].tolist()
    r_top = r_sel[order_idx].tolist()


    pad = k - len(s_top)
    if pad > 0:
        s_top += [0.0] * pad
        r_top += [k + 1] * pad
    return s_top, r_top


def _build_vecs_single(
    recs: List[dict],
    *,
    k: int,
    seg: str,
    order: str,
    vector_mode: str,
    score_source: str,
) -> np.ndarray:
    vecs = []
    use_src = score_source if vector_mode in ("score_only", "score_and_rank") else "normalized"
    for r in recs:
        s, rk = _topk_for_segment(r, k=k, seg_label=seg, order=order, score_source=use_src)
        if vector_mode == "score_only":
            vec = s
        elif vector_mode == "rank_only":
            vec = rk
        elif vector_mode == "score_and_rank":
            vec = s + rk
        else:
            raise ValueError("vector_mode must be score_only | rank_only | score_and_rank")
        vecs.append(vec)
    return np.asarray(vecs, dtype=np.float32)


def _build_vecs_dual(
    recs: List[dict],
    *,
    k: int,
    seg1: str,
    seg2: str,
    order: str,
    vector_mode: str,
    score_source: str,
) -> np.ndarray:
    vecs = []
    use_src = score_source if vector_mode in ("score_only", "score_and_rank") else "normalized"
    for r in recs:
        s1, rk1 = _topk_for_segment(r, k=k, seg_label=seg1, order=order, score_source=use_src)
        s2, rk2 = _topk_for_segment(r, k=k, seg_label=seg2, order=order, score_source=use_src)
        if vector_mode == "score_only":
            vec = s1 + s2
        elif vector_mode == "rank_only":
            vec = rk1 + rk2
        elif vector_mode == "score_and_rank":
            vec = s1 + s2 + rk1 + rk2
        else:
            raise ValueError("vector_mode must be score_only | rank_only | score_and_rank")
        vecs.append(vec)
    return np.asarray(vecs, dtype=np.float32)


def _infer_single_seg(records: List[dict]) -> str:
    if not records:
        return "context"
    labels = set(records[0].get("segment", []))
    for cand in ("context", "irrel_ctx"):
        if cand in labels:
            return cand

    for cand in ("context1", "orig_ctx"):
        if cand in labels:
            return cand
    return next(iter(labels)) if labels else "context"


def _choose_dual_segs(records: List[dict]) -> Tuple[str, str]:
    """Pick two segment labels for dual datasets (prefer context1/context2)."""
    if not records:
        return ("context1", "context2")
    labels = set(records[0].get("segment", []))
    if {"context1", "context2"} <= labels:
        return ("context1", "context2")

    if {"orig_ctx", "irrel_ctx"} <= labels:
        return ("orig_ctx", "irrel_ctx")

    ordered = [l for l in ("context1", "context2", "orig_ctx", "irrel_ctx") if l in labels]
    if len(ordered) == 2:
        return tuple(ordered)

    labs = [l for l in labels if l != "other"]
    if len(labs) >= 2:
        return labs[0], labs[1]
    return ("context1", "context2")


# ------------------------------ filtering ---------------------------------
def _record_finite_single(rec: dict, *, seg: str, score_source: str, vector_mode: str, policy: str) -> bool:
    if policy == "off":
        return True
    use_src = score_source if vector_mode in ("score_only", "score_and_rank") else "normalized"
    try:
        full = _extract_scores(rec, score_source=use_src)
    except Exception:
        return False
    arr = np.asarray(full, dtype=float)
    if policy == "global":
        return np.all(np.isfinite(arr))
    idx = [i for i, g in enumerate(rec.get("segment", [])) if g == seg]
    return True if not idx else np.all(np.isfinite(arr[idx]))


def _record_finite_dual(rec: dict, *, segs: Tuple[str, str], score_source: str, vector_mode: str, policy: str) -> bool:
    if policy == "off":
        return True
    use_src = score_source if vector_mode in ("score_only", "score_and_rank") else "normalized"
    try:
        full = _extract_scores(rec, score_source=use_src)
    except Exception:
        return False
    arr = np.asarray(full, dtype=float)
    if policy == "global":
        return np.all(np.isfinite(arr))
    idx = [i for i, g in enumerate(rec.get("segment", [])) if g in segs]
    return True if not idx else np.all(np.isfinite(arr[idx]))


def _filter_single(recs: List[dict], *, seg: str, score_source: str, vector_mode: str, policy: str):
    keep = [r for r in recs if _record_finite_single(r, seg=seg, score_source=score_source, vector_mode=vector_mode, policy=policy)]
    return keep


def _filter_dual(recs: List[dict], *, segs: Tuple[str, str], score_source: str, vector_mode: str, policy: str):
    keep = [r for r in recs if _record_finite_dual(r, segs=segs, score_source=score_source, vector_mode=vector_mode, policy=policy)]
    return keep


# ------------------------------- MI core -----------------------------------
def _standardize(X: np.ndarray) -> np.ndarray:
    X = X.astype(float)
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def _label_entropy_nats(y: np.ndarray) -> float:
    p = float(y.mean())
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def _mi_knn(X: np.ndarray, y: np.ndarray, *, k: int = 5, jitter: float = 1e-8) -> float:
    """
    k-NN plug-in estimate of I(X;Y) in nats.
    """
    from sklearn.neighbors import NearestNeighbors

    Xs = _standardize(X)
    if jitter and jitter > 0:
        rng = np.random.RandomState(0)
        Xs = Xs + jitter * rng.standard_normal(size=Xs.shape)

    yb = y.astype(int)
    p = float(yb.mean())
    if p <= 0 or p >= 1:
        return 0.0

    H = _label_entropy_nats(yb)

    k_use = min(k + 1, len(Xs))
    nn = NearestNeighbors(n_neighbors=k_use, metric="euclidean").fit(Xs)
    _, idx = nn.kneighbors(Xs)
    neigh = idx[:, 1:1 + k]
    p_hat = yb[neigh].mean(axis=1)

    eps = 1e-12
    Hcond = float(np.mean(-(p_hat * np.log(p_hat + eps) + (1 - p_hat) * np.log(1 - p_hat + eps))))
    return float(H - Hcond)


def _to_bits(nats: float) -> float:
    LOG2 = np.log(2.0)
    return nats / LOG2 if np.isfinite(nats) else nats


# --------------------------------- CLI -------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Mutual information of Top-K attribution vectors (single-number output).")
    ap.add_argument("--model", required=True, help="HF model id used for attribution (slug used in filenames).")
    ap.add_argument("--method", required=True, choices=["abl", "grad", "attn", "mi"])
    ap.add_argument("--dataset", required=True,
                    choices=[
                        "conflicting", "irrelevant",
                        "double_conflicting", "double_conflicting_swap",
                        "mixed", "irrelevant_swap",
                    ])
    ap.add_argument("--base_dataset", default="", help="Optional tag used in your result folder pattern.")
    ap.add_argument("--limit", type=int, default=1000, help="Max rows per side to load.")
    ap.add_argument("--topk", type=int, default=10, help="Top-K per segment.")
    ap.add_argument("--vector_mode", choices=["score_only", "rank_only", "score_and_rank"], default="score_only")
    ap.add_argument("--order", choices=["desc", "prompt"], default="desc", help="Order inside the Top-K block.")
    ap.add_argument("--score_source", choices=["auto", "normalized", "raw"], default="auto")
    ap.add_argument("--drop_nan_records", choices=["off", "segment", "global"], default="off")

    ap.add_argument("--neighbors", type=int, default=5, help="k for kNN MI.")
    ap.add_argument("--units", choices=["bits", "nats"], default="bits")
    ap.add_argument("--output", choices=["mi", "nmi", "nmi_raw", "Hy"], default="mi",
                    help="Which single number to print.")

    return ap.parse_args()


# --------------------------------- main ------------------------------------
def main():
    args = parse_args()

    # Locate the two attribution JSON files for (A, B)
    fA, fB, _groups, _paired = resolve(args.dataset, args.model, args.method, args.base_dataset)

    # Load processed attribution records
    ext = AttrX(model_id=args.model)

    loader = make_loader(args.dataset, ext)

    recA = loader(fA)
    recB = loader(fB)


    recA, recB = recA[: args.limit], recB[: args.limit]

    # Build features X and labels y
    if args.dataset in DUAL_DATASETS:
        seg1, seg2 = _choose_dual_segs(recA if recA else recB)
        if args.drop_nan_records != "off":
            recA = _filter_dual(recA, segs=(seg1, seg2), score_source=args.score_source,
                                vector_mode=args.vector_mode, policy=args.drop_nan_records)
            recB = _filter_dual(recB, segs=(seg1, seg2), score_source=args.score_source,
                                vector_mode=args.vector_mode, policy=args.drop_nan_records)
        XA = _build_vecs_dual(recA, k=args.topk, seg1=seg1, seg2=seg2, order=args.order,
                              vector_mode=args.vector_mode, score_source=args.score_source)
        XB = _build_vecs_dual(recB, k=args.topk, seg1=seg1, seg2=seg2, order=args.order,
                              vector_mode=args.vector_mode, score_source=args.score_source)
    elif args.dataset in SINGLE_DATASETS:
        seg = _infer_single_seg(recA if recA else recB)
        if args.drop_nan_records != "off":
            recA = _filter_single(recA, seg=seg, score_source=args.score_source,
                                  vector_mode=args.vector_mode, policy=args.drop_nan_records)
            recB = _filter_single(recB, seg=seg, score_source=args.score_source,
                                  vector_mode=args.vector_mode, policy=args.drop_nan_records)
        XA = _build_vecs_single(recA, k=args.topk, seg=seg, order=args.order,
                                vector_mode=args.vector_mode, score_source=args.score_source)
        XB = _build_vecs_single(recB, k=args.topk, seg=seg, order=args.order,
                                vector_mode=args.vector_mode, score_source=args.score_source)
    else:
        raise ValueError(f"Unknown dataset flag: {args.dataset}")

    # Concatenate and label: A → 0, B → 1
    yA = np.zeros(len(XA), dtype=np.int64)
    yB = np.ones(len(XB), dtype=np.int64)
    if len(XA) == 0 and len(XB) == 0:
        raise SystemExit("0.0")
    X = XA if len(XB) == 0 else (XB if len(XA) == 0 else np.vstack([XA, XB]))
    y = yA if len(XB) == 0 else (yB if len(XA) == 0 else np.concatenate([yA, yB]))

    # MI in nats
    mi_nats = _mi_knn(X, y, k=int(args.neighbors), jitter=1e-8)
    Hy = _label_entropy_nats(y)
    nmi_raw = (mi_nats / Hy) if Hy > 0 else 0.0
    nmi_clip = (np.clip(mi_nats, 0.0, Hy) / Hy) if Hy > 0 else 0.0

    # Choose the single value to print
    if args.output == "mi":
        val = _to_bits(mi_nats) if args.units == "bits" else mi_nats
    elif args.output == "nmi":
        val = nmi_clip
    elif args.output == "nmi_raw":
        val = nmi_raw
    else:  # "Hy"
        val = _to_bits(Hy) if args.units == "bits" else Hy


    print(repr(float(val)))


if __name__ == "__main__":
    main()
