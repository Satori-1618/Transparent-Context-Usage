"""CLI for building review-pending causal highlight cases.

SPDX-License-Identifier: MIT
Copyright (c) 2026 Felix Borck

This command loads a tokenizer only.  It never loads or runs a language model,
and it never inspects patching results while choosing targets or controls.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from .case_builder import build_cases_from_aligned_records
from .schema import (
    CONFIRMATORY_CONTROL_DISTANCE_CALIPER,
    CONFIRMATORY_PROTOCOL_VERSION,
    case_sha256,
)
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
    parser.add_argument("--model-revision", default=None)
    parser.add_argument(
        "--tokenizer", default="", help="Tokenizer id/path (defaults to --model)"
    )
    parser.add_argument("--tokenizer-revision", default=None)
    parser.add_argument("--method", choices=["abl", "grad", "attn", "mi"], required=True)
    parser.add_argument(
        "--top-k", type=int, choices=[5], default=5, help="Frozen RQ3 failure gate"
    )
    parser.add_argument("--max-neighbor-distance", type=int, default=8)
    parser.add_argument(
        "--max-control-distance-gap",
        type=int,
        default=CONFIRMATORY_CONTROL_DISTANCE_CALIPER,
        help=(
            "Predeclared same-side distance caliper; confirmatory approval requires "
            f"{CONFIRMATORY_CONTROL_DISTANCE_CALIPER}"
        ),
    )
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--review-csv", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _effective_revision(obj: object) -> str | None:
    config = getattr(obj, "config", None)
    value = getattr(config, "_commit_hash", None) if config is not None else None
    if value:
        return str(value)
    init_kwargs = getattr(obj, "init_kwargs", None)
    if isinstance(init_kwargs, Mapping):
        value = init_kwargs.get("_commit_hash")
        if value:
            return str(value)
        snapshots: set[str] = set()
        for candidate_path in init_kwargs.values():
            if not isinstance(candidate_path, str):
                continue
            parts = Path(candidate_path).parts
            for index, part in enumerate(parts[:-1]):
                candidate = parts[index + 1]
                if (
                    part == "snapshots"
                    and len(candidate) == 40
                    and all(char in "0123456789abcdef" for char in candidate.lower())
                ):
                    snapshots.add(candidate.lower())
        if len(snapshots) == 1:
            return next(iter(snapshots))
        value = init_kwargs.get("revision")
        if value:
            return str(value)
    return None


def _write_jsonl(path: Path, cases: Sequence[Mapping[str, Any]]) -> None:
    payload = "".join(
        json.dumps(case, ensure_ascii=False, sort_keys=True) + "\n" for case in cases
    )
    _atomic_write_text(path, payload)


def review_row_for_case(case: Mapping[str, Any]) -> dict[str, Any]:
    """Return the canonical blinded-review row for one frozen pending case."""
    annotation = case["annotation"]
    highlight = annotation["highlight"]
    control = annotation["control"]
    highlight_site = case["sites"]["highlight"]
    control_site = case["controls"][0]
    provenance = case["provenance"]
    prompt = str(case["receiver_prompt"])
    return {
        "case_id": case["case_id"],
        "pending_case_sha256": case_sha256(case),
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
        "highlight_nearest_gold_occurrence": highlight[
            "nearest_gold_occurrence"
        ],
        "highlight_side_of_gold": highlight["side_of_gold"],
        "highlight_target_token_index": highlight["target_token_index"],
        "control_text": control["text"],
        "control_indices": json.dumps(control_site["receiver_indices"]),
        "control_region": control["region"],
        "control_lexical_class": control["lexical_class"],
        "control_distance_to_gold": control["distance_to_gold"],
        "control_nearest_gold_occurrence": control[
            "nearest_gold_occurrence"
        ],
        "control_side_of_gold": control["side_of_gold"],
        "control_signed_distance_gap": control["signed_distance_gap"],
        "control_absolute_distance_gap": control["absolute_distance_gap"],
        "declared_distance_caliper": provenance["max_control_distance_gap"],
        "top_k_indices": json.dumps(provenance["top_k_indices"]),
        "behavior_artifact_sha256": provenance["behavior_artifact_sha256"],
        "attribution_artifact_sha256": provenance[
            "attribution_artifact_sha256"
        ],
        "prefix_divergence_count": highlight_site["prefix_divergence_count"],
        "highlight_lag": highlight_site["lag_from_last_divergence"],
        "control_lag": control_site["lag_from_last_divergence"],
        "semantic_category_review": annotation["semantic_category_review"],
        "donor_fluency_review": annotation["donor_fluency_review"],
        "control_match_review": annotation["control_match_review"],
        "review_note": annotation["review_note"],
        "prompt_excerpt": prompt[:500],
        "receiver_prompt": prompt,
        "donor_prompt": str(case["donor_prompt"]),
    }


def _write_review_csv(path: Path, cases: Sequence[Mapping[str, Any]]) -> None:
    rows = [review_row_for_case(case) for case in cases]
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0]) if rows else [
        "case_id",
        "pending_case_sha256",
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
        "highlight_nearest_gold_occurrence",
        "highlight_side_of_gold",
        "highlight_target_token_index",
        "control_text",
        "control_indices",
        "control_region",
        "control_lexical_class",
        "control_distance_to_gold",
        "control_nearest_gold_occurrence",
        "control_side_of_gold",
        "control_signed_distance_gap",
        "control_absolute_distance_gap",
        "declared_distance_caliper",
        "top_k_indices",
        "behavior_artifact_sha256",
        "attribution_artifact_sha256",
        "prefix_divergence_count",
        "highlight_lag",
        "control_lag",
        "semantic_category_review",
        "donor_fluency_review",
        "control_match_review",
        "review_note",
        "prompt_excerpt",
        "receiver_prompt",
        "donor_prompt",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _assert_output_policy(paths: Sequence[Path], *, overwrite: bool) -> None:
    resolved = [path.resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise SystemExit("case, review, and summary outputs must be different files")
    existing = [path for path in resolved if path.exists()]
    if existing and not overwrite:
        raise SystemExit(
            f"builder outputs already exist: {', '.join(str(path) for path in existing)}; "
            "pass --overwrite to replace them"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.max_cases < 0:
        parser.error("--max-cases must be >= 0")
    if args.max_neighbor_distance < 1:
        parser.error("--max-neighbor-distance must be >= 1")
    if args.max_control_distance_gap < 0:
        parser.error("--max-control-distance-gap must be >= 0")

    output = args.output
    summary_path = args.summary or output.with_name("selection_summary.json")
    review_path = args.review_csv or output.with_name("review.csv")
    input_paths = {args.behavior_csv.resolve(), args.attributions.resolve()}
    colliding_outputs = [
        path
        for path in (output, summary_path, review_path)
        if path.resolve() in input_paths
    ]
    if colliding_outputs:
        parser.error("case, review, and summary outputs must differ from both inputs")
    _assert_output_policy(
        (output, summary_path, review_path), overwrite=bool(args.overwrite)
    )

    rows = load_behavior_csv(args.behavior_csv)
    attributions = load_attribution_records(args.attributions)
    behavior_artifact_sha256 = _sha256_file(args.behavior_csv)
    attribution_artifact_sha256 = _sha256_file(args.attributions)
    alignment = align_behavior_and_attributions(
        rows, attributions, dataset=args.dataset, instance=args.instance
    )

    from transformers import AutoTokenizer

    tokenizer_ref = args.tokenizer or args.model
    tokenizer_revision = args.tokenizer_revision or args.model_revision
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_ref,
        revision=tokenizer_revision,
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
        tokenizer_revision=tokenizer_revision,
        tokenizer_revision_effective=_effective_revision(tokenizer),
        dataset=args.dataset,
        instance=args.instance,
        method=args.method,
        model_id=args.model,
        model_revision=args.model_revision,
        behavior_artifact_name=args.behavior_csv.name,
        behavior_artifact_sha256=behavior_artifact_sha256,
        attribution_artifact_name=args.attributions.name,
        attribution_artifact_sha256=attribution_artifact_sha256,
        top_k=args.top_k,
        max_neighbor_distance=args.max_neighbor_distance,
        max_control_distance_gap=args.max_control_distance_gap,
        selection_seed=args.selection_seed,
        max_cases=args.max_cases,
    )

    if args.overwrite and summary_path.exists():
        summary_path.unlink()
    _write_jsonl(output, built.cases)
    _write_review_csv(review_path, built.cases)

    alignment_modes = Counter(item.identity_mode for item in alignment.aligned)
    categories = Counter(str(case["category"]) for case in built.cases)
    combined_skips = Counter(alignment.issue_counts)
    combined_skips.update(built.issue_counts)
    summary = {
        "protocol_version": CONFIRMATORY_PROTOCOL_VERSION,
        "case_schema_version": "causal_highlight_case_v2",
        "dataset": args.dataset,
        "instance": args.instance,
        "model_id": args.model,
        "model_revision_requested": args.model_revision,
        "tokenizer_name_or_path": str(tokenizer_ref),
        "tokenizer_revision": tokenizer_revision,
        "tokenizer_revision_effective": _effective_revision(tokenizer),
        "attribution_method": args.method,
        "inputs": {
            "behavior_csv": {
                "path": str(args.behavior_csv),
                "sha256": behavior_artifact_sha256,
            },
            "attributions": {
                "path": str(args.attributions),
                "sha256": attribution_artifact_sha256,
            },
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
    _atomic_write_text(
        summary_path,
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
    )
    print(
        f"built {len(built.cases)} pending cases from {len(alignment.aligned)} aligned records"
    )
    print(f"cases: {output}")
    print(f"review: {review_path}")
    print(f"summary: {summary_path}")
    if not built.cases:
        print("status=FAIL reason=no strict causal cases were built")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
