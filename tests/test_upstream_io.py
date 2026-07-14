from __future__ import annotations

import json

import pandas as pd

from causal_evaluation.upstream_io import (
    align_behavior_and_attributions,
    build_prompt,
    load_attribution_records,
    load_behavior_csv,
    prompt_sha256,
)


def _row(row_id: str, city: str) -> dict[str, str]:
    return {
        "row_id": row_id,
        "Context": f"{city} is the supplied capital.",
        "Question": "What is the capital?",
        "Context Answer": city,
        "Memory Answer": "Rome",
        "Predicted Answer": city,
    }


def _v2_record(source_index: int, row: dict[str, str]) -> dict[str, object]:
    prompt = build_prompt("conflicting", row)
    return {
        "schema_version": 2,
        "source_index": source_index,
        "row_id": row["row_id"],
        "dataset": "conflicting",
        "instance": "context",
        "prompt": prompt,
        "prompt_sha256": prompt_sha256(prompt),
        "generated_answer": row["Predicted Answer"],
    }


def test_v2_alignment_uses_source_identity_not_record_position() -> None:
    rows = [_row("a", "Paris"), _row("b", "Berlin")]
    records = [_v2_record(1, rows[1]), _v2_record(0, rows[0])]

    report = align_behavior_and_attributions(rows, records)

    assert [item.source_index for item in report.aligned] == [0, 1]
    assert {item.identity_mode for item in report.aligned} == {"source_index_v2"}
    assert report.issue_counts == {}


def test_v2_prompt_mismatch_is_rejected_without_legacy_fallback() -> None:
    row = _row("a", "Paris")
    record = _v2_record(0, row)
    record["prompt"] = "wrong prompt"

    report = align_behavior_and_attributions([row], [record])

    assert not report.aligned
    assert report.issue_counts == {
        "missing_aligned_attribution": 1,
        "prompt_mismatch": 1,
    }


def test_legacy_join_requires_unique_prompt_and_generated_answer() -> None:
    first = _row("a", "Paris")
    second = dict(first, row_id="b")
    legacy = {
        "prompt": build_prompt("conflicting", first),
        "generated_token": first["Predicted Answer"],
    }

    report = align_behavior_and_attributions([first, second], [legacy])

    assert not report.aligned
    assert report.issue_counts["legacy_join_key_not_unique"] == 1
    assert report.issue_counts["missing_aligned_attribution"] == 2


def test_legacy_unique_prompt_answer_join_is_supported() -> None:
    rows = [_row("a", "Paris"), _row("b", "Berlin")]
    legacy = {
        "prompt": build_prompt("conflicting", rows[1]),
        "generated_token": "Berlin",
    }

    report = align_behavior_and_attributions(rows, [legacy])

    assert len(report.aligned) == 1
    assert report.aligned[0].source_index == 1
    assert report.aligned[0].identity_mode == "legacy_unique_prompt_answer"


def test_explicit_artifact_loaders_read_csv_json_and_jsonl(tmp_path) -> None:
    row = _row("a", "Paris")
    csv_path = tmp_path / "behavior.csv"
    json_path = tmp_path / "attrs.json"
    jsonl_path = tmp_path / "attrs.jsonl"
    pd.DataFrame([row]).to_csv(csv_path, index=False)
    record = _v2_record(0, row)
    json_path.write_text(json.dumps([record]), encoding="utf-8")
    jsonl_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    assert load_behavior_csv(csv_path)[0]["row_id"] == "a"
    assert load_attribution_records(json_path) == [record]
    assert load_attribution_records(jsonl_path) == [record]
