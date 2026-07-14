from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from causal_evaluation.apply_reviews import apply_review_rows, main
from causal_evaluation.build_cases import review_row_for_case
from causal_evaluation.schema import (
    CONFIRMATORY_CONTROL_RULE,
    CONFIRMATORY_PROTOCOL_VERSION,
    CausalHighlightCase,
    IndexedPatchSite,
    case_sha256,
    case_to_dict,
    confirmatory_contract_issues,
    load_cases,
    token_ids_sha256,
)


MODEL_REVISION = "a" * 40
TOKENIZER_REVISION = "b" * 40
DATASET_REVISION = "c" * 40


def make_pending_case() -> CausalHighlightCase:
    receiver_ids = [1, 2, 3, 4, 9, 10, 11, 12]
    donor_ids = [1, 5, 3, 4, 9, 10, 11, 12]
    return CausalHighlightCase(
        case_id="review-case",
        source_example_id="review-source",
        category="other",
        receiver_prompt="receiver prompt",
        donor_prompt="donor prompt",
        receiver_answer="receiver",
        donor_answer="donor",
        receiver_first_token_id=7,
        donor_first_token_id=8,
        sites={
            "gold": IndexedPatchSite((1,), (1,), "donor", "receiver"),
            "highlight": IndexedPatchSite(
                (2,), (2,), "highlight", "highlight", whole_word=True,
                prefix_divergence_count=1, lag_from_last_divergence=1,
            ),
        },
        controls=(
            IndexedPatchSite(
                (3,), (3,), "control", "control", whole_word=True,
                prefix_divergence_count=1, lag_from_last_divergence=2,
            ),
        ),
        tokenizer_name_or_path="tiny-model",
        tokenizer_revision=TOKENIZER_REVISION,
        add_special_tokens=True,
        receiver_token_ids_sha256=token_ids_sha256(receiver_ids),
        donor_token_ids_sha256=token_ids_sha256(donor_ids),
        divergent_indices=(1,),
        annotation={
            "status": "pending",
            "blind_to_patch_results": True,
            "semantic_category_review": "pending",
            "donor_fluency_review": "pending",
            "control_match_review": "pending",
            "review_note": "Pending blinded review.",
            "highlight": {
                "rank": 1,
                "score": 0.9,
                "target_token_index": 2,
                "token_indices": [2],
                "text": "highlight",
                "region": "context",
                "lexical_class": "alpha_content",
                "distance_to_gold": 1,
                "nearest_gold_occurrence": 0,
                "side_of_gold": "after",
            },
            "control": {
                "token_indices": [3],
                "text": "control",
                "region": "context",
                "lexical_class": "alpha_content",
                "distance_to_gold": 2,
                "nearest_gold_occurrence": 0,
                "side_of_gold": "after",
                "signed_distance_gap": 1,
                "absolute_distance_gap": 1,
            },
        },
        provenance={
            "protocol_version": CONFIRMATORY_PROTOCOL_VERSION,
            "dataset": "conflicting",
            "instance": "context",
            "source_index": 0,
            "row_id": "review-row",
            "base_dataset": "tiny-base",
            "dataset_repo_id": "example/tiny-dataset",
            "dataset_revision_requested": DATASET_REVISION,
            "dataset_revision_effective": DATASET_REVISION,
            "dataset_source_filename": "tiny.csv",
            "dataset_source_sha256": "d" * 64,
            "model_id": "tiny-model",
            "attribution_model_id": "tiny-model",
            "attribution_method": "mi",
            "behavior_artifact_name": "behavior.csv",
            "behavior_artifact_sha256": "1" * 64,
            "attribution_artifact_name": "attributions.json",
            "attribution_artifact_sha256": "2" * 64,
            "model_revision_requested": MODEL_REVISION,
            "model_revision_effective": MODEL_REVISION,
            "behavior_model_revision_requested": MODEL_REVISION,
            "behavior_model_revision_effective": MODEL_REVISION,
            "builder_model_revision_requested": MODEL_REVISION,
            "tokenizer_revision_requested": TOKENIZER_REVISION,
            "tokenizer_revision_effective": TOKENIZER_REVISION,
            "behavior_tokenizer_revision_requested": TOKENIZER_REVISION,
            "behavior_tokenizer_revision_effective": TOKENIZER_REVISION,
            "builder_tokenizer_revision_requested": TOKENIZER_REVISION,
            "builder_tokenizer_revision_effective": TOKENIZER_REVISION,
            "explanation": {
                "schema_version": 3,
                "method": "mi",
                "target_rank": 1,
                "target_score": 0.9,
                "target": {
                    "objective": "first_generated_token",
                    "generation_step": 0,
                    "query_position": "last_prompt_token",
                    "target_token_id": 7,
                    "attribution_method": "mi",
                    "selected_layer": 0,
                    "selected_head": 0,
                    "head_selection": "mechlight_contrastive_direct_logit_eq13",
                    "head_selection_schema_version": 1,
                    "head_selection_objective": "first_candidate_token_logit_difference",
                    "head_selection_model_id": "tiny-model",
                    "head_selection_loader_model_id": "tiny-model",
                    "head_selection_model_revision_requested": MODEL_REVISION,
                    "head_selection_model_revision_effective": MODEL_REVISION,
                    "head_selection_tokenizer_revision_requested": TOKENIZER_REVISION,
                    "head_selection_tokenizer_revision_effective": TOKENIZER_REVISION,
                    "head_selection_target_side": "positive",
                    "head_selection_layers": [0, 1],
                    "head_selection_prompt_add_special_tokens": True,
                    "head_selection_candidate_add_special_tokens": False,
                    "head_selection_candidate_leading_space": True,
                    "head_selection_file_sha256": "e" * 64,
                    "head_selection_input_sha256": "f" * 64,
                    "head_selection_input_row_count": 1,
                    "head_selection_source_index": 0,
                    "head_selection_prompt_sha256": hashlib.sha256(
                        b"receiver prompt"
                    ).hexdigest(),
                    "head_selection_target_token_id": 7,
                    "head_selection_alternative_token_id": 8,
                },
            },
            "receiver_prompt_sha256": hashlib.sha256(
                b"receiver prompt"
            ).hexdigest(),
            "donor_prompt_sha256": hashlib.sha256(
                b"donor prompt"
            ).hexdigest(),
            "top_k": 5,
            "top_k_indices": [2, 4, 5, 6, 7],
            "top_k_attribution": [
                {"rank": rank, "index": index, "token": f"t{index}", "score": score}
                for rank, (index, score) in enumerate(
                    zip([2, 4, 5, 6, 7], [0.9, 0.8, 0.7, 0.6, 0.5]),
                    start=1,
                )
            ],
            "control_rule": CONFIRMATORY_CONTROL_RULE,
            "max_control_distance_gap": 2,
            "gold_occurrence": 0,
            "selection_is_effect_blind": True,
            "manual_review_required": True,
        },
        metadata={},
    )


def complete_review_row(**updates: str) -> dict[str, str]:
    row = {
        key: str(value)
        for key, value in review_row_for_case(
            case_to_dict(make_pending_case())
        ).items()
    }
    row.update({
        "category": "nearby_descriptor_entity",
        "review_status": "approved",
        "blind_to_patch_results": "true",
        "semantic_category_review": "pass",
        "donor_fluency_review": "pass",
        "control_match_review": "pass",
        "review_note": "Checked without access to patch outputs.",
    })
    row.update(updates)
    return row


def _with_target_update(
    case: CausalHighlightCase,
    **updates,
) -> CausalHighlightCase:
    provenance = dict(case.provenance)
    explanation = dict(provenance["explanation"])
    explanation["target"] = {**dict(explanation["target"]), **updates}
    provenance["explanation"] = explanation
    return replace(case, provenance=provenance)


def test_confirmatory_contract_accepts_the_fully_pinned_caliper_case() -> None:
    assert confirmatory_contract_issues(make_pending_case()) == ()


@pytest.mark.parametrize(
    ("target_update", "message"),
    [
        ({"head_selection_model_revision_effective": ""}, "40-character"),
        ({"head_selection_target_side": "negative"}, "target_side"),
        ({"head_selection_layers": [1]}, "selected_layer"),
        ({"head_selection_file_sha256": "bad"}, "file_sha256"),
        (
            {"head_selection_prompt_add_special_tokens": False},
            "prompt_add_special_tokens",
        ),
        ({"head_selection_prompt_sha256": "0" * 64}, "prompt_sha256"),
    ],
)
def test_confirmatory_contract_rejects_incomplete_head_provenance(
    target_update: dict,
    message: str,
) -> None:
    issues = confirmatory_contract_issues(
        _with_target_update(make_pending_case(), **target_update)
    )
    assert any(message in issue for issue in issues)


def test_confirmatory_contract_recomputes_distances_and_requires_caliper_two() -> None:
    base = make_pending_case()
    annotation = {
        **dict(base.annotation),
        "highlight": {"distance_to_gold": 2, "nearest_gold_occurrence": 0},
    }
    provenance = {**dict(base.provenance), "max_control_distance_gap": 0}

    issues = confirmatory_contract_issues(
        replace(base, annotation=annotation, provenance=provenance)
    )

    assert any("frozen token spans" in issue for issue in issues)
    assert any("predeclared confirmatory caliper 2" in issue for issue in issues)


def test_confirmatory_contract_rejects_unequal_control_width() -> None:
    base = make_pending_case()
    wide_control = replace(
        base.controls[0],
        donor_indices=(3, 4),
        receiver_indices=(3, 4),
        donor_text="control span",
        receiver_text="control span",
    )
    annotation = {
        **dict(base.annotation),
        "control": {
            **dict(base.annotation["control"]),
            "token_indices": [3, 4],
            "text": "control span",
        },
    }

    issues = confirmatory_contract_issues(
        replace(base, controls=(wide_control,), annotation=annotation)
    )

    assert any("equal token width" in issue for issue in issues)


def test_confirmatory_contract_rejects_mutated_source_artifact_hash() -> None:
    base = make_pending_case()
    provenance = {
        **dict(base.provenance),
        "behavior_artifact_sha256": "changed-after-selection",
    }

    issues = confirmatory_contract_issues(replace(base, provenance=provenance))

    assert any("behavior_artifact_sha256" in issue for issue in issues)


def test_apply_reviews_cli_freezes_complete_blinded_decision(tmp_path: Path) -> None:
    case_path = tmp_path / "cases.pending.jsonl"
    case_path.write_text(
        json.dumps(case_to_dict(make_pending_case()), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    review_path = tmp_path / "review.csv"
    row = complete_review_row()
    with review_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    output_path = tmp_path / "cases.reviewed.jsonl"

    assert main(
        [
            "--cases", str(case_path),
            "--review-csv", str(review_path),
            "--reviewer", "Reviewer A",
            "--output", str(output_path),
        ]
    ) == 0

    reviewed = load_cases(output_path)
    assert len(reviewed) == 1
    assert reviewed[0].category == "nearby_descriptor_entity"
    assert reviewed[0].annotation["status"] == "approved"
    assert reviewed[0].annotation["control_match_review"] == "pass"
    assert reviewed[0].provenance["manual_review"]["blind_to_patch_results"] is True
    summary = json.loads(
        (tmp_path / "cases.reviewed.summary.json").read_text(encoding="utf-8")
    )
    assert summary["n_approved_in_review"] == 1
    assert summary["output_cases"]["status_counts"] == {"approved": 1}


def test_approval_requires_all_review_checks_to_pass() -> None:
    case = make_pending_case()
    rows = {case.case_id: complete_review_row(control_match_review="fail")}
    with pytest.raises(ValueError, match="all three review checks"):
        apply_review_rows(
            [case],
            rows,
            reviewer="Reviewer A",
            review_csv_sha256="0" * 64,
            reviewed_at_utc="2026-07-14T00:00:00+00:00",
        )


def test_approval_rejects_review_bound_to_a_different_pending_case() -> None:
    case = make_pending_case()
    rows = {
        case.case_id: complete_review_row(pending_case_sha256="0" * 64)
    }
    with pytest.raises(ValueError, match="pending_case_sha256"):
        apply_review_rows(
            [case],
            rows,
            reviewer="Reviewer A",
            review_csv_sha256="0" * 64,
            reviewed_at_utc="2026-07-14T00:00:00+00:00",
        )


def test_approval_rejects_modified_frozen_review_columns() -> None:
    case = make_pending_case()
    rows = {
        case.case_id: complete_review_row(receiver_prompt="misleading prompt")
    }
    with pytest.raises(ValueError, match="frozen review field 'receiver_prompt'"):
        apply_review_rows(
            [case],
            rows,
            reviewer="Reviewer A",
            review_csv_sha256="0" * 64,
            reviewed_at_utc="2026-07-14T00:00:00+00:00",
        )


def test_review_surface_hash_rejects_post_review_case_mutation() -> None:
    case = make_pending_case()
    reviewed = apply_review_rows(
        [case],
        {case.case_id: complete_review_row()},
        reviewer="Reviewer A",
        review_csv_sha256="0" * 64,
        reviewed_at_utc="2026-07-14T00:00:00+00:00",
    )[0]
    annotation = {
        **dict(reviewed.annotation),
        "highlight": {
            **dict(reviewed.annotation["highlight"]),
            "region": "question",
        },
        "control": {
            **dict(reviewed.annotation["control"]),
            "region": "question",
        },
    }

    issues = confirmatory_contract_issues(
        replace(reviewed, annotation=annotation)
    )

    assert any("review surface hash" in issue for issue in issues)


def test_confirmatory_contract_rejects_reordered_top_k_scores() -> None:
    case = make_pending_case()
    provenance = dict(case.provenance)
    top_k = [dict(entry) for entry in provenance["top_k_attribution"]]
    top_k[1]["score"] = 1.1
    provenance["top_k_attribution"] = top_k

    issues = confirmatory_contract_issues(replace(case, provenance=provenance))

    assert any("top_k_attribution" in issue for issue in issues)


def test_approval_rejects_non_mi_or_unpinned_cases() -> None:
    base = make_pending_case()
    case = replace(
        base,
        provenance={**dict(base.provenance), "attribution_method": "attn"},
    )
    with pytest.raises(ValueError, match="confirmatory contract"):
        apply_review_rows(
            [case],
            {
                case.case_id: complete_review_row(
                    pending_case_sha256=case_sha256(case)
                )
            },
            reviewer="Reviewer A",
            review_csv_sha256="0" * 64,
            reviewed_at_utc="2026-07-14T00:00:00+00:00",
        )
