#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single-number evaluation. Always uses *non-'other'* tokens.

Metrics:
  - rank_avg
  - score_avg
  - rank_at_k (requires --k)
  - score_at_k (requires --k)
  - mrr       (gold-only; uses the correct segment)
  - mrr_at_k  (gold-only; requires --k)

Examples:
  python -m explanation_evaluation.single_metric \
    --dataset conflicting --method grad --model EleutherAI/pythia-6.9b \
    --segment context --metric rank_at_k --k 5
"""

from __future__ import annotations
import argparse
from .core import resolve, make_loader, AttrX, Metric, _collect_answer_only_lists_for_seg

SEGMENTS = {
    "conflicting": ["context","memory"],
    "irrelevant": ["irrel_ctx","memory"],
    "double_conflicting": ["context1","context2"],
    "double_conflicting_swap": ["context1","context2"],
    "mixed": ["orig_ctx","irrel_ctx"],
    "irrelevant_swap": ["orig_ctx","irrel_ctx"],
}

def cli():
    ap = argparse.ArgumentParser("Single-number evaluation")
    ap.add_argument("--dataset", required=True, choices=list(SEGMENTS.keys()))
    ap.add_argument("--method", required=True, choices=["abl","grad","attn","mi"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--segment", required=True)
    ap.add_argument("--metric", required=True, choices=["rank_avg","score_avg","rank_at_k","score_at_k","prop", "prop_at_k","mrr","mrr_at_k"])
    ap.add_argument("--k", type=int, default=5, help="K for *_at_k metrics")
    ap.add_argument(
        "--base_dataset",
        default="",
        help="Optional base-dataset tag used in the result folder name",
    )
    return ap.parse_args()

def main():
    args = cli()
    if args.segment not in SEGMENTS[args.dataset]:
        raise ValueError(f"segment '{args.segment}' not valid for {args.dataset}. "
                         f"Choose among {SEGMENTS[args.dataset]}.")

    fA, fB, (segA, segB), paired = resolve(
        args.dataset,
        args.model,
        args.method,
        args.base_dataset,
    )
    ext = AttrX(args.model)
    loader = make_loader(args.dataset, ext)
    recA, recB = loader(fA), loader(fB)

    # pick which JSON list corresponds to requested segment
    if args.dataset in ("conflicting",):
        recs = recA if args.segment == "context" else recB
    elif args.dataset in ("irrelevant",):
        recs = recA if args.segment == "irrel_ctx" else recB
    elif args.dataset in ("double_conflicting","double_conflicting_swap"):
        recs = recA if args.segment == "context1" else recB
    elif args.dataset in ("mixed","irrelevant_swap"):
        recs = recA if args.segment == "orig_ctx" else recB
    else:
        recs = recA

    metr = Metric()

    if args.metric == "rank_avg":
        val = metr.avg_rank(recs, args.segment)
    elif args.metric == "score_avg":
        val = metr.avg_score(recs, args.segment)
    elif args.metric == "rank_at_k":
        val = metr.rank_at_k(recs, args.segment, args.k)
    elif args.metric == "score_at_k":
        val = metr.score_at_k(recs, args.segment, args.k)
    elif args.metric == "prop":
        val = metr.prop(recs, args.segment)

    elif args.metric == "prop_at_k":
        val = metr.prop_at_k(recs, args.segment, args.k)

    elif args.metric == "mrr":
        rr, _ = _collect_answer_only_lists_for_seg(recs, args.segment, args.k)
        val = sum(rr) / len(rr) if rr else float("nan")
    elif args.metric == "mrr_at_k":
        _, rrk = _collect_answer_only_lists_for_seg(recs, args.segment, args.k)
        val = sum(rrk) / len(rrk) if rrk else float("nan")
    else:
        raise ValueError("unknown metric")


    print(f"{args.metric}={val:.6f}")

if __name__ == "__main__":
    main()
