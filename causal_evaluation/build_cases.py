"""CLI for building review-pending causal highlight cases.

This command loads a tokenizer only.  It never loads or runs a language model,
and it never inspects patching results while choosing targets or controls.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from .case_builder import build_cases_from_aligned_records
from .upstream_io import (
    align_behavior_and_attributions,
    load_attribution_records,
    load_behavior_csv,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build pending causal-highlight cases from explicit upstream artifacts."
    )
    parser.add_argument("--dataset", choices=["conflicting"], required=True)
    parser.add_argument("--instance", choices=["context"], default="context")
    parser.add_argument("--behavior-csv", type=Path, required=True)
    parser.add_argument("--attributions", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Model used for behavior and explanations")
    parser.add_argument(
        "--tokenizer", default="", help="Tokenizer id/path (defaults to --model)"
    )
    parser.add_argument("--tokenizer-revision", default=None)
    parser.add_argument("--method", choices=["abl", "grad", "attn", "mi"], required=True)
    parser.add_argument(
        "--top-k", type=int, choices=[5], default=5, help="Frozen RQ3 failure gate"
    )
    parser.add_argument("--max-neighbor-distance", type=int, default=8)
    parser.add_argument("--max-control-distance-gap", type=int, default=2)
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--review-csv", type=Path, default=None)
    return parser


def _write_jsonl(path: Path, cases: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n")


def _review_row(case: Mapping[str, Any]) -> dict[str, Any]:
    annotation = case["annotation"]
    highlight = annotation["highlight"]
    control = annotation["control"]
    highlight_site = case["sites"]["highlight"]
    control_site = case["controls"][0]
    provenance = case["provenance"]
    prompt = str(case["receiver_prompt"])
    return {
        "case_id": case["case_id"],
        "source_example_id": case["source_example_id"],
        "source_index": provenance["source_index"],
        "row_id": provenance["row_id"],
        "category": case["category"],
        "review_status": annotation["status"],
        "blind_to_patch_results": annotation["blind_to_patch_results"],
        "receiver_answer": case["receiver_answer"],
        "donor_answer": case["donor_answer"],
        "highlight_text": highlight["text"],
        "highlight_rank": highlight["rank"],
        "highlight_score": highlight["score"],
        "highlight_indices": json.dumps(highlight_site["receiver_indices"]),
        "highlight_region": highlight["region"],
        "highlight_lexical_class": highlight["lexical_class"],
        "highlight_distance_to_gold": highlight["distance_to_gold"],
        "control_text": control["text"],
        "control_indices": json.dumps(control_site["receiver_indices"]),
        "control_region": control["region"],
        "control_lexical_class": control["lexical_class"],
        "control_distance_to_gold": control["distance_to_gold"],
        "prefix_divergence_count": highlight_site["prefix_divergence_count"],
        "highlight_lag": highlight_site["lag_from_last_divergence"],
        "control_lag": control_site["lag_from_last_divergence"],
        "semantic_category_review": annotation["semantic_category_review"],
        "donor_fluency_review": annotation["donor_fluency_review"],
        "review_note": annotation["review_note"],
        "prompt_excerpt": prompt[:500],
    }


def _write_review_csv(path: Path, cases: Sequence[Mapping[str, Any]]) -> None:
    rows = [_review_row(case) for case in cases]
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else [
        "case_id",
        "source_example_id",
        "source_index",
        "row_id",
        "category",
        "review_status",
        "blind_to_patch_results",
        "receiver_answer",
        "donor_answer",
        "highlight_text",
        "highlight_rank",
        "highlight_score",
        "highlight_indices",
        "highlight_region",
        "highlight_lexical_class",
        "highlight_distance_to_gold",
        "control_text",
        "control_indices",
        "control_region",
        "control_lexical_class",
        "control_distance_to_gold",
        "prefix_divergence_count",
        "highlight_lag",
        "control_lag",
        "semantic_category_review",
        "donor_fluency_review",
        "review_note",
        "prompt_excerpt",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.max_cases < 0:
        parser.error("--max-cases must be >= 0")
    if args.max_neighbor_distance < 1:
        parser.error("--max-neighbor-distance must be >= 1")
    if args.max_control_distance_gap < 0:
        parser.error("--max-control-distance-gap must be >= 0")

    rows = load_behavior_csv(args.behavior_csv)
    attributions = load_attribution_records(args.attributions)
    alignment = align_behavior_and_attributions(
        rows, attributions, dataset=args.dataset, instance=args.instance
    )

    from transformers import AutoTokenizer

    tokenizer_ref = args.tokenizer or args.model
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_ref,
        revision=args.tokenizer_revision,
        use_fast=True,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("causal case construction requires a fast tokenizer")

    built = build_cases_from_aligned_records(
        alignment.aligned,
        tokenizer=tokenizer,
        tokenizer_name_or_path=str(tokenizer_ref),
        tokenizer_revision=args.tokenizer_revision,
        dataset=args.dataset,
        instance=args.instance,
        method=args.method,
        model_id=args.model,
        top_k=args.top_k,
        max_neighbor_distance=args.max_neighbor_distance,
        max_control_distance_gap=args.max_control_distance_gap,
        selection_seed=args.selection_seed,
        max_cases=args.max_cases,
    )

    output = args.output
    summary_path = args.summary or output.with_name("selection_summary.json")
    review_path = args.review_csv or output.with_name("review.csv")
    _write_jsonl(output, built.cases)
    _write_review_csv(review_path, built.cases)

    alignment_modes = Counter(item.identity_mode for item in alignment.aligned)
    categories = Counter(str(case["category"]) for case in built.cases)
    combined_skips = Counter(alignment.issue_counts)
    combined_skips.update(built.issue_counts)
    summary = {
        "protocol_version": "causal_highlight_patch_v2",
        "case_schema_version": "causal_highlight_case_v2",
        "dataset": args.dataset,
        "instance": args.instance,
        "model_id": args.model,
        "tokenizer_name_or_path": str(tokenizer_ref),
        "tokenizer_revision": args.tokenizer_revision,
        "attribution_method": args.method,
        "inputs": {
            "behavior_csv": str(args.behavior_csv),
            "attributions": str(args.attributions),
        },
        "outputs": {
            "cases": str(output),
            "review_csv": str(review_path),
            "summary": str(summary_path),
        },
        "parameters": {
            "top_k": args.top_k,
            "max_neighbor_distance": args.max_neighbor_distance,
            "max_control_distance_gap": args.max_control_distance_gap,
            "selection_seed": args.selection_seed,
            "max_cases": args.max_cases,
            "selection_is_effect_blind": True,
        },
        "n_behavior_rows": len(rows),
        "n_attribution_records": len(attributions),
        "n_aligned_records": len(alignment.aligned),
        "n_pending_cases": len(built.cases),
        "alignment_modes": dict(sorted(alignment_modes.items())),
        "categories": dict(sorted(categories.items())),
        "alignment_skip_counts": alignment.issue_counts,
        "builder_skip_counts": built.issue_counts,
        "skip_counts_by_reason": dict(sorted(combined_skips.items())),
        "alignment_issues": [issue.to_dict() for issue in alignment.issues],
        "builder_issues": [issue.to_dict() for issue in built.issues],
        "manual_review_status": "pending",
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"built {len(built.cases)} pending cases from {len(alignment.aligned)} aligned records"
    )
    print(f"cases: {output}")
    print(f"review: {review_path}")
    print(f"summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
