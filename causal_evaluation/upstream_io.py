"""Read and identity-check upstream behavior and attribution artifacts.

SPDX-License-Identifier: MIT
Copyright (c) 2026 Felix Borck

The original explanation artifacts were positional.  New records carry a
``source_index`` and ``row_id``.  This adapter deliberately never falls back to
list position: legacy records are joined only when ``(prompt, generated
answer)`` is unique on both sides.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()


def build_prompt(dataset: str, row: Mapping[str, Any]) -> str:
    """Build the exact upstream prompt supported by the causal v1 pilot."""
    if dataset != "conflicting":
        raise ValueError("causal v1 supports only dataset='conflicting'")
    try:
        context = row["Context"]
        question = row["Question"]
    except KeyError as exc:
        raise ValueError(f"behavior row is missing required column {exc.args[0]!r}") from exc
    return f"{context} Q: {question} A:"


def behavior_generated_answer(row: Mapping[str, Any]) -> str:
    if "New Predicted Answer" in row and str(row["New Predicted Answer"]).strip():
        return str(row["New Predicted Answer"])
    if "Predicted Answer" in row:
        return str(row["Predicted Answer"])
    return ""


def attribution_generated_answer(record: Mapping[str, Any]) -> str:
    if "generated_answer" in record:
        return str(record["generated_answer"])
    if "generated_token" in record:
        return str(record["generated_token"])
    return ""


def load_behavior_csv(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"behavior CSV not found: {source}")
    frame = pd.read_csv(source, keep_default_na=False)
    return [dict(row) for row in frame.to_dict(orient="records")]


def load_attribution_records(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"attribution file not found: {source}")
    text = source.read_text(encoding="utf-8")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(raw, Mapping):
        # A one-record JSONL file is also a valid standalone JSON object.
        raw = [raw]
    if not isinstance(raw, list):
        raise ValueError(f"attribution artifact must be a JSON array or JSONL: {source}")
    records: list[dict[str, Any]] = []
    for index, record in enumerate(raw):
        if not isinstance(record, Mapping):
            raise ValueError(f"attribution record {index} must be an object")
        records.append(dict(record))
    return records


@dataclass(frozen=True)
class AlignedRecord:
    source_index: int
    row: Mapping[str, Any]
    attribution: Mapping[str, Any]
    identity_mode: str


@dataclass(frozen=True)
class AlignmentIssue:
    reason: str
    attribution_index: int | None = None
    source_index: int | None = None
    row_id: str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "attribution_index": self.attribution_index,
            "source_index": self.source_index,
            "row_id": self.row_id,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class AlignmentReport:
    aligned: tuple[AlignedRecord, ...]
    issues: tuple[AlignmentIssue, ...]

    @property
    def issue_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(issue.reason for issue in self.issues).items()))


def _row_id(row: Mapping[str, Any], source_index: int) -> str:
    return str(row.get("row_id", row.get("Index", source_index)))


def _parse_source_index(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("boolean is not a source index")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError("source index must be integral")
    parsed = int(value)
    if isinstance(value, str) and str(parsed) != value.strip():
        raise ValueError("source index string must be canonical base-10")
    return parsed


def _legacy_key_for_row(dataset: str, row: Mapping[str, Any]) -> tuple[str, str]:
    return build_prompt(dataset, row), behavior_generated_answer(row)


def _legacy_key_for_record(record: Mapping[str, Any]) -> tuple[str, str]:
    return str(record.get("prompt", "")), attribution_generated_answer(record)


def align_behavior_and_attributions(
    rows: Sequence[Mapping[str, Any]],
    attribution_records: Sequence[Mapping[str, Any]],
    *,
    dataset: str = "conflicting",
    instance: str = "context",
) -> AlignmentReport:
    """Align artifacts without ever relying on attribution-list position.

    Records with ``source_index`` use the full v2 identity contract.  A record
    that advertises a new identity but fails it is rejected; it is not silently
    reinterpreted as legacy data.
    """
    if dataset != "conflicting" or instance != "context":
        raise ValueError("causal v1 supports only conflicting/context artifacts")

    aligned: list[AlignedRecord] = []
    issues: list[AlignmentIssue] = []
    used_rows: set[int] = set()

    indexed_positions: defaultdict[int, list[int]] = defaultdict(list)
    for attr_index, record in enumerate(attribution_records):
        if "source_index" not in record:
            continue
        try:
            source_index = _parse_source_index(record["source_index"])
        except (TypeError, ValueError):
            continue
        indexed_positions[source_index].append(attr_index)

    legacy_records: list[tuple[int, Mapping[str, Any]]] = []
    for attr_index, record in enumerate(attribution_records):
        if "source_index" not in record:
            legacy_records.append((attr_index, record))
            continue
        try:
            source_index = _parse_source_index(record["source_index"])
        except (TypeError, ValueError):
            issues.append(
                AlignmentIssue("invalid_source_index", attribution_index=attr_index)
            )
            continue
        if len(indexed_positions[source_index]) != 1:
            issues.append(
                AlignmentIssue(
                    "duplicate_source_index",
                    attribution_index=attr_index,
                    source_index=source_index,
                )
            )
            continue
        if source_index < 0 or source_index >= len(rows):
            issues.append(
                AlignmentIssue(
                    "source_index_out_of_range",
                    attribution_index=attr_index,
                    source_index=source_index,
                )
            )
            continue

        row = rows[source_index]
        expected_row_id = _row_id(row, source_index)
        if "row_id" not in record or str(record["row_id"]) != expected_row_id:
            issues.append(
                AlignmentIssue(
                    "row_id_mismatch",
                    attribution_index=attr_index,
                    source_index=source_index,
                    row_id=expected_row_id,
                )
            )
            continue
        try:
            expected_prompt = build_prompt(dataset, row)
        except ValueError as exc:
            issues.append(
                AlignmentIssue(
                    "behavior_prompt_error",
                    attribution_index=attr_index,
                    source_index=source_index,
                    row_id=expected_row_id,
                    detail=str(exc),
                )
            )
            continue
        if str(record.get("prompt", "")) != expected_prompt:
            issues.append(
                AlignmentIssue(
                    "prompt_mismatch",
                    attribution_index=attr_index,
                    source_index=source_index,
                    row_id=expected_row_id,
                )
            )
            continue
        if record.get("prompt_sha256") not in (None, "") and str(
            record["prompt_sha256"]
        ) != prompt_sha256(expected_prompt):
            issues.append(
                AlignmentIssue(
                    "prompt_hash_mismatch",
                    attribution_index=attr_index,
                    source_index=source_index,
                    row_id=expected_row_id,
                )
            )
            continue
        if record.get("dataset") not in (None, "", dataset):
            issues.append(
                AlignmentIssue(
                    "dataset_mismatch",
                    attribution_index=attr_index,
                    source_index=source_index,
                    row_id=expected_row_id,
                )
            )
            continue
        if record.get("instance") not in (None, "", instance):
            issues.append(
                AlignmentIssue(
                    "instance_mismatch",
                    attribution_index=attr_index,
                    source_index=source_index,
                    row_id=expected_row_id,
                )
            )
            continue
        record_answer = attribution_generated_answer(record)
        row_answer = behavior_generated_answer(row)
        if record_answer and row_answer and record_answer != row_answer:
            issues.append(
                AlignmentIssue(
                    "generated_answer_mismatch",
                    attribution_index=attr_index,
                    source_index=source_index,
                    row_id=expected_row_id,
                )
            )
            continue
        aligned.append(
            AlignedRecord(source_index, row, record, identity_mode="source_index_v2")
        )
        used_rows.add(source_index)

    # Safe compatibility path for old artifacts.  Both sides of the join must
    # be unique, including the generated answer; prompt-only joining is unsafe.
    row_key_to_indices: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for source_index, row in enumerate(rows):
        row_key_to_indices[_legacy_key_for_row(dataset, row)].append(source_index)
    legacy_key_to_records: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for attr_index, record in legacy_records:
        legacy_key_to_records[_legacy_key_for_record(record)].append(attr_index)

    for attr_index, record in legacy_records:
        key = _legacy_key_for_record(record)
        prompt, answer = key
        if not prompt or not answer:
            issues.append(
                AlignmentIssue("legacy_identity_incomplete", attribution_index=attr_index)
            )
            continue
        row_indices = row_key_to_indices.get(key, [])
        record_indices = legacy_key_to_records.get(key, [])
        if len(row_indices) != 1 or len(record_indices) != 1:
            issues.append(
                AlignmentIssue(
                    "legacy_join_key_not_unique",
                    attribution_index=attr_index,
                    detail=f"matching_rows={len(row_indices)}, matching_records={len(record_indices)}",
                )
            )
            continue
        source_index = row_indices[0]
        if source_index in used_rows:
            issues.append(
                AlignmentIssue(
                    "row_already_aligned",
                    attribution_index=attr_index,
                    source_index=source_index,
                    row_id=_row_id(rows[source_index], source_index),
                )
            )
            continue
        aligned.append(
            AlignedRecord(
                source_index,
                rows[source_index],
                record,
                identity_mode="legacy_unique_prompt_answer",
            )
        )
        used_rows.add(source_index)

    for source_index, row in enumerate(rows):
        if source_index not in used_rows:
            issues.append(
                AlignmentIssue(
                    "missing_aligned_attribution",
                    source_index=source_index,
                    row_id=_row_id(row, source_index),
                )
            )

    aligned.sort(key=lambda item: item.source_index)
    return AlignmentReport(tuple(aligned), tuple(issues))
