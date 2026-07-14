"""Freeze blinded manual review decisions into a causal-case manifest.

SPDX-License-Identifier: MIT
Copyright (c) 2026 Felix Borck.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .build_cases import review_row_for_case
from .schema import (
    CATEGORIES,
    CausalHighlightCase,
    case_review_surface_sha256,
    case_sha256,
    case_to_dict,
    confirmatory_contract_issues,
    load_cases,
    validate_case,
)


REVIEW_DECISIONS = {"pass", "fail"}
REVIEW_STATUSES = {"approved", "rejected"}
REQUIRED_COLUMNS = {
    "case_id",
    "pending_case_sha256",
    "category",
    "review_status",
    "blind_to_patch_results",
    "semantic_category_review",
    "donor_fluency_review",
    "control_match_review",
    "review_note",
}
MUTABLE_REVIEW_COLUMNS = {
    "category",
    "review_status",
    "semantic_category_review",
    "donor_fluency_review",
    "control_match_review",
    "review_note",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Apply complete, blinded review.csv decisions to pending causal cases. "
            "This command never reads patching results."
        )
    )
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--review-csv", type=Path, required=True)
    parser.add_argument("--reviewer", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument(
        "--approved-only",
        action="store_true",
        help="Write only approved cases; otherwise retain rejected cases for auditability",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _load_review_rows(path: Path) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"review CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or [])
        missing = sorted(REQUIRED_COLUMNS.difference(columns))
        if missing:
            raise ValueError(f"review CSV is missing columns: {missing}")
        rows: dict[str, dict[str, str]] = {}
        for line_number, raw in enumerate(reader, start=2):
            case_id = str(raw.get("case_id", "")).strip()
            if not case_id:
                raise ValueError(f"empty case_id in review CSV line {line_number}")
            if case_id in rows:
                raise ValueError(f"duplicate case_id in review CSV: {case_id!r}")
            rows[case_id] = {str(key): str(value or "").strip() for key, value in raw.items()}
    return rows


def _is_true(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _validate_review_row(case_id: str, row: Mapping[str, str]) -> None:
    status = row["review_status"].lower()
    if status not in REVIEW_STATUSES:
        raise ValueError(
            f"{case_id}: review_status must be approved or rejected, got {status!r}"
        )
    category = row["category"]
    if category not in CATEGORIES:
        raise ValueError(f"{case_id}: category must be one of {CATEGORIES!r}")
    if not _is_true(row["blind_to_patch_results"]):
        raise ValueError(f"{case_id}: blind_to_patch_results must remain true")
    decisions = {
        name: row[name].lower()
        for name in (
            "semantic_category_review",
            "donor_fluency_review",
            "control_match_review",
        )
    }
    invalid = {name: value for name, value in decisions.items() if value not in REVIEW_DECISIONS}
    if invalid:
        raise ValueError(f"{case_id}: review decisions must be pass or fail: {invalid}")
    if status == "approved" and any(value != "pass" for value in decisions.values()):
        raise ValueError(f"{case_id}: approved cases require all three review checks to pass")


def apply_review_rows(
    cases: Sequence[CausalHighlightCase],
    review_rows: Mapping[str, Mapping[str, str]],
    *,
    reviewer: str,
    review_csv_sha256: str,
    reviewed_at_utc: str,
) -> list[CausalHighlightCase]:
    case_ids = {case.case_id for case in cases}
    row_ids = set(review_rows)
    missing = sorted(case_ids.difference(row_ids))
    extra = sorted(row_ids.difference(case_ids))
    if missing or extra:
        raise ValueError(
            "review CSV must contain exactly one row per case "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )

    reviewed = []
    for case in cases:
        if case.annotation.get("blind_to_patch_results") is not True:
            raise ValueError(
                f"{case.case_id}: source case was not marked blind to patch results"
            )
        row = review_rows[case.case_id]
        _validate_review_row(case.case_id, row)
        pending_case_digest = case_sha256(case)
        if row["pending_case_sha256"].lower() != pending_case_digest:
            raise ValueError(
                f"{case.case_id}: pending_case_sha256 does not match the frozen case"
            )
        expected_review_row = review_row_for_case(case_to_dict(case))
        for column, expected_value in expected_review_row.items():
            if column in MUTABLE_REVIEW_COLUMNS:
                continue
            actual_value = row.get(column)
            if actual_value is None:
                raise ValueError(
                    f"{case.case_id}: review CSV is missing frozen column {column!r}"
                )
            if column == "blind_to_patch_results":
                if _is_true(actual_value) and expected_value is True:
                    continue
            if str(actual_value).strip() != str(expected_value).strip():
                raise ValueError(
                    f"{case.case_id}: frozen review field {column!r} does not "
                    "match the pending case"
                )
        status = row["review_status"].lower()
        if status == "approved":
            confirmatory_issues = confirmatory_contract_issues(case)
            if confirmatory_issues:
                preview = "; ".join(confirmatory_issues[:5])
                raise ValueError(
                    f"{case.case_id}: approved case fails the confirmatory contract: "
                    f"{preview}"
                )
        annotation = {
            **dict(case.annotation),
            "status": status,
            "blind_to_patch_results": True,
            "category_label_source": "blinded_manual_review",
            "semantic_category_review": row["semantic_category_review"].lower(),
            "donor_fluency_review": row["donor_fluency_review"].lower(),
            "control_match_review": row["control_match_review"].lower(),
            "review_note": row["review_note"],
            "reviewer": reviewer,
            "reviewed_at_utc": reviewed_at_utc,
        }
        unbound_provenance = dict(case.provenance)
        unbound_provenance.pop("manual_review", None)
        reviewed_surface = replace(
            case,
            category=row["category"],
            annotation=annotation,
            provenance=unbound_provenance,
        )
        reviewed_surface_digest = case_review_surface_sha256(reviewed_surface)
        provenance = {
            **unbound_provenance,
            "manual_review": {
                "reviewer": reviewer,
                "reviewed_at_utc": reviewed_at_utc,
                "review_csv_sha256": review_csv_sha256,
                "pending_case_sha256": pending_case_digest,
                "review_surface_sha256": reviewed_surface_digest,
                "blind_to_patch_results": True,
            },
        }
        updated = replace(
            case,
            category=row["category"],
            annotation=annotation,
            provenance=provenance,
        )
        validate_case(updated)
        if status == "approved":
            final_issues = confirmatory_contract_issues(updated)
            if final_issues:
                preview = "; ".join(final_issues[:5])
                raise ValueError(
                    f"{case.case_id}: reviewed case fails the confirmatory contract: "
                    f"{preview}"
                )
        reviewed.append(updated)
    return reviewed


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    reviewer = str(args.reviewer).strip()
    if not reviewer:
        parser.error("--reviewer must not be empty")
    output = args.output.resolve()
    summary_path = (args.summary or args.output.with_name(f"{args.output.stem}.summary.json")).resolve()
    if output == args.cases.resolve() or output == args.review_csv.resolve():
        parser.error("--output must differ from both input files")
    if summary_path in {output, args.cases.resolve(), args.review_csv.resolve()}:
        parser.error("--summary must differ from the output and both input files")
    existing = [path for path in (output, summary_path) if path.exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            f"review outputs already exist: {', '.join(str(path) for path in existing)}; "
            "pass --overwrite to replace them"
        )

    cases = load_cases(args.cases)
    rows = _load_review_rows(args.review_csv)
    reviewed_at = datetime.now(timezone.utc).isoformat()
    review_hash = _sha256_file(args.review_csv)
    all_reviewed = apply_review_rows(
        cases,
        rows,
        reviewer=reviewer,
        review_csv_sha256=review_hash,
        reviewed_at_utc=reviewed_at,
    )
    selected = [
        case for case in all_reviewed if case.annotation["status"] == "approved"
    ]
    written_cases = selected if args.approved_only else all_reviewed
    if not written_cases:
        raise SystemExit("no cases remain for the requested output")

    payload = "".join(
        json.dumps(case_to_dict(case), ensure_ascii=False, sort_keys=True) + "\n"
        for case in written_cases
    )
    if args.overwrite and summary_path.exists():
        summary_path.unlink()
    _atomic_write_text(output, payload)
    review_status_counts = Counter(
        case.annotation["status"] for case in all_reviewed
    )
    output_status_counts = Counter(
        case.annotation["status"] for case in written_cases
    )
    summary: dict[str, Any] = {
        "protocol_version": "causal_highlight_patch_v2",
        "review_protocol": "complete_blinded_manual_review_v1",
        "reviewer": reviewer,
        "reviewed_at_utc": reviewed_at,
        "blind_to_patch_results": True,
        "approved_only_output": bool(args.approved_only),
        "review_status_counts": dict(sorted(review_status_counts.items())),
        "input_cases": {
            "path": str(args.cases),
            "sha256": _sha256_file(args.cases),
            "n": len(cases),
        },
        "review_csv": {
            "path": str(args.review_csv),
            "sha256": review_hash,
            "n": len(rows),
        },
        "output_cases": {
            "path": str(output),
            "sha256": _sha256_file(output),
            "n": len(written_cases),
            "status_counts": dict(sorted(output_status_counts.items())),
            "case_hashes": {
                case.case_id: case_sha256(case) for case in written_cases
            },
        },
        "n_approved_in_review": len(selected),
    }
    _atomic_write_text(
        summary_path,
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(
        f"reviewed={len(cases)} approved={len(selected)} written={len(written_cases)} "
        f"output={output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
