from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from causal_evaluation.runtime import resolve_device, resolve_dtype
from causal_evaluation.schema import (
    CausalHighlightCase,
    IndexedPatchSite,
    case_sha256,
    case_to_dict,
    load_cases,
    parse_case,
    token_ids_sha256,
    validate_case,
)
from causal_evaluation.statistics import (
    cluster_means,
    clustered_bootstrap_ci,
    normalized_depth_auc,
    primary_layer_grid,
)


def make_case() -> tuple[CausalHighlightCase, list[int], list[int]]:
    donor_ids = [1, 20, 3, 3, 4, 5, 6]
    receiver_ids = [1, 21, 3, 3, 4, 5, 6]
    case = CausalHighlightCase(
        case_id="case-1",
        source_example_id="example-1",
        category="generic",
        receiver_prompt="receiver prompt",
        donor_prompt="donor prompt",
        receiver_answer=" receiver",
        donor_answer=" donor",
        receiver_first_token_id=21,
        donor_first_token_id=20,
        sites={
            "gold": IndexedPatchSite((1,), (1,), "donor", "receiver", (0, 5), True, 1, 0),
            "highlight": IndexedPatchSite((3,), (3,), "same", "same", (6, 10), True, 1, 2),
        },
        controls=(
            IndexedPatchSite((5,), (5,), "control", "control", (11, 18), True, 1, 4),
        ),
        tokenizer_name_or_path="tiny-tokenizer",
        tokenizer_revision="revision-1",
        add_special_tokens=False,
        receiver_token_ids_sha256=token_ids_sha256(receiver_ids),
        donor_token_ids_sha256=token_ids_sha256(donor_ids),
        divergent_indices=(1,),
        annotation={"status": "approved"},
        provenance={"source": "unit-test"},
        metadata={"dataset": "toy"},
    )
    return case, donor_ids, receiver_ids


def test_schema_round_trip_and_strict_token_hashes() -> None:
    case, donor_ids, receiver_ids = make_case()
    validate_case(case, donor_token_ids=donor_ids, receiver_token_ids=receiver_ids)
    raw = case_to_dict(case)
    parsed = parse_case(raw)
    assert parsed == case
    assert case_sha256(parsed) == case_sha256(raw)
    assert len(case_sha256(case)) == 64


def test_token_hash_preserves_order_and_duplicates() -> None:
    assert token_ids_sha256([1, 2, 1]) != token_ids_sha256([1, 1, 2])
    assert token_ids_sha256([1, 2, 1]) == token_ids_sha256((1, 2, 1))


def test_schema_rejects_causally_invalid_control() -> None:
    case, _donor_ids, _receiver_ids = make_case()
    invalid_control = replace(case.controls[0], prefix_divergence_count=0)
    with pytest.raises(ValueError, match="prefix_divergence_count"):
        validate_case(replace(case, controls=(invalid_control,)))


def test_schema_rejects_hash_or_divergence_mismatch() -> None:
    case, donor_ids, receiver_ids = make_case()
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_case(case, donor_token_ids=[9] + donor_ids[1:], receiver_token_ids=receiver_ids)
    bad_case = replace(
        case,
        donor_token_ids_sha256=token_ids_sha256([1, 22, 8, 3, 4, 5, 6]),
    )
    with pytest.raises(ValueError, match="divergent_indices"):
        validate_case(
            bad_case,
            donor_token_ids=[1, 22, 8, 3, 4, 5, 6],
            receiver_token_ids=receiver_ids,
        )


def test_load_cases_rejects_duplicate_ids(tmp_path) -> None:
    case, _donor_ids, _receiver_ids = make_case()
    row = json.dumps(case_to_dict(case))
    path = tmp_path / "cases.jsonl"
    path.write_text(f"{row}\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate case_id"):
        load_cases(path)


def test_normalized_auc_excludes_structural_null_last_layer() -> None:
    effects = {0: 1.0, 1: 2.0, 2: 100.0}
    assert normalized_depth_auc(effects, n_layers=3) == pytest.approx(1.5)
    assert normalized_depth_auc(
        effects, n_layers=3, exclude_last_layer=False
    ) == pytest.approx(26.25)
    assert primary_layer_grid(8, n_points=4)[-1] == 6


def test_cluster_helpers_keep_source_examples_together() -> None:
    values = [1.0, 3.0, 10.0]
    clusters = ["same", "same", "other"]
    assert cluster_means(values, clusters) == {"same": 2.0, "other": 10.0}
    observed, low, high = clustered_bootstrap_ci(
        values, clusters, n_bootstrap=200, seed=3
    )
    assert observed == pytest.approx(14.0 / 3.0)
    assert low <= observed <= high


def test_runtime_cpu_and_mps_default_dtype_contract() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_dtype(None, device=torch.device("mps")) == torch.float32
    with pytest.raises(ValueError, match="bfloat16"):
        resolve_dtype("bf16", device=torch.device("mps"))
