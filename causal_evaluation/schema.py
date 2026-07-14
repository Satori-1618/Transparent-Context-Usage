"""Versioned, auditable case schema for causal highlight evaluation.

SPDX-License-Identifier: MIT
Derived from AoM commit 1dc727d3b71420ea1af6ab1fb4dade90b8a1a749.
Copyright (c) 2026 Felix Borck.  Retain this notice with substantial copies.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence


SCHEMA_VERSION = "causal_highlight_case_v2"
SITE_NAMES = ("gold", "highlight")
CATEGORIES = (
    "nearby_descriptor_entity",
    "generic",
    "question_focus",
    "other",
)
CONFIRMATORY_ATTRIBUTION_METHOD = "mi"
CONFIRMATORY_EXPLANATION_SCHEMA_VERSION = 3
CONFIRMATORY_HEAD_SELECTION = "mechlight_contrastive_direct_logit_eq13"
CONFIRMATORY_HEAD_SELECTION_OBJECTIVE = "first_candidate_token_logit_difference"
CONFIRMATORY_CONTROL_DISTANCE_CALIPER = 2
CONFIRMATORY_PROTOCOL_VERSION = "causal_highlight_patch_v2"
CONFIRMATORY_CONTROL_RULE = (
    "same_width_region_lexical_class_same_gold_occurrence_same_gold_side_"
    "equal_prefix_divergence_nearest_distance_with_declared_caliper"
)
Category = Literal[
    "nearby_descriptor_entity",
    "generic",
    "question_focus",
    "other",
]


def token_ids_sha256(token_ids: Sequence[int]) -> str:
    """Hash a token-id sequence with one canonical JSON representation."""

    ids = _parse_int_sequence(token_ids, name="token_ids", allow_empty=True)
    payload = json.dumps(list(ids), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class IndexedPatchSite:
    donor_indices: tuple[int, ...]
    receiver_indices: tuple[int, ...]
    donor_text: str = ""
    receiver_text: str = ""
    char_span: tuple[int, int] | None = None
    whole_word: bool = True
    prefix_divergence_count: int = 0
    lag_from_last_divergence: int | None = None


@dataclass(frozen=True)
class CausalHighlightCase:
    case_id: str
    source_example_id: str
    category: Category
    receiver_prompt: str
    donor_prompt: str
    receiver_answer: str
    donor_answer: str
    receiver_first_token_id: int
    donor_first_token_id: int
    sites: Mapping[str, IndexedPatchSite]
    controls: tuple[IndexedPatchSite, ...]
    tokenizer_name_or_path: str
    tokenizer_revision: str | None
    add_special_tokens: bool
    receiver_token_ids_sha256: str
    donor_token_ids_sha256: str
    divergent_indices: tuple[int, ...]
    annotation: Mapping[str, Any]
    provenance: Mapping[str, Any]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION


def _is_commit_sha(value: Any) -> bool:
    text = str(value or "").strip().lower()
    return len(text) == 40 and all(character in "0123456789abcdef" for character in text)


def _is_sha256(value: Any) -> bool:
    text = str(value or "").strip().lower()
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def _span_token_distance(
    left_indices: Sequence[int],
    right_indices: Sequence[int],
) -> int:
    if not left_indices or not right_indices:
        raise ValueError("token spans must be non-empty")
    return min(
        abs(int(left) - int(right))
        for left in left_indices
        for right in right_indices
    )


def _span_side(
    site_indices: Sequence[int],
    gold_indices: Sequence[int],
) -> str:
    if max(site_indices) < min(gold_indices):
        return "before"
    if min(site_indices) > max(gold_indices):
        return "after"
    return "overlap"


def confirmatory_contract_issues(case: CausalHighlightCase) -> tuple[str, ...]:
    """Return reasons an approved case is not confirmatory-ready.

    Pending cases intentionally need not satisfy this contract: they can still
    support an explicitly labelled engineering smoke test.  Approval, however,
    is reserved for first-token MechLight explanations built from one immutable
    model/tokenizer chain.
    """

    issues: list[str] = []
    provenance = case.provenance
    explanation = provenance.get("explanation", {})
    if not isinstance(explanation, Mapping):
        explanation = {}
    target = explanation.get("target", {})
    if not isinstance(target, Mapping):
        target = {}
    highlight_review = case.annotation.get("highlight", {})
    control_review = case.annotation.get("control", {})
    if not isinstance(highlight_review, Mapping):
        highlight_review = {}
    if not isinstance(control_review, Mapping):
        control_review = {}
    if len(case.controls) != 1:
        issues.append("confirmatory cases must contain exactly one reviewed control")
    elif len(case.controls[0].receiver_indices) != len(
        case.sites["highlight"].receiver_indices
    ):
        issues.append("highlight and control must have equal token width")
    for review_name, review in (
        ("highlight", highlight_review),
        ("control", control_review),
    ):
        for review_field in ("distance_to_gold", "nearest_gold_occurrence"):
            value = review.get(review_field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                issues.append(
                    f"annotation.{review_name}.{review_field} must be an integer >= 0"
                )
    for review_name, review, site in (
        ("highlight", highlight_review, case.sites["highlight"]),
        (
            "control",
            control_review,
            case.controls[0] if case.controls else None,
        ),
    ):
        if site is None:
            continue
        raw_indices = review.get("token_indices")
        if (
            not isinstance(raw_indices, list)
            or any(isinstance(index, bool) or not isinstance(index, int) for index in raw_indices)
            or tuple(raw_indices) != tuple(site.receiver_indices)
        ):
            issues.append(
                f"annotation.{review_name}.token_indices must match the frozen site"
            )
        if str(review.get("text", "")) != str(site.receiver_text):
            issues.append(
                f"annotation.{review_name}.text must match the frozen site text"
            )
    highlight_region = str(highlight_review.get("region", "")).strip()
    control_region = str(control_review.get("region", "")).strip()
    if not highlight_region or control_region != highlight_region:
        issues.append("highlight and control must have the same non-empty prompt region")
    highlight_class = str(highlight_review.get("lexical_class", "")).strip()
    control_class = str(control_review.get("lexical_class", "")).strip()
    if not highlight_class or control_class != highlight_class:
        issues.append("highlight and control must have the same non-empty lexical class")
    if highlight_review.get("nearest_gold_occurrence") != control_review.get(
        "nearest_gold_occurrence"
    ):
        issues.append("highlight and control must match the same gold occurrence")
    gold_occurrence = provenance.get("gold_occurrence")
    if (
        isinstance(gold_occurrence, bool)
        or not isinstance(gold_occurrence, int)
        or gold_occurrence < 0
    ):
        issues.append("provenance.gold_occurrence must be an integer >= 0")
    elif gold_occurrence != highlight_review.get("nearest_gold_occurrence"):
        issues.append("provenance.gold_occurrence must match the highlighted occurrence")
    if case.controls:
        actual_highlight_distance = _span_token_distance(
            case.sites["highlight"].receiver_indices,
            case.sites["gold"].receiver_indices,
        )
        actual_control_distance = _span_token_distance(
            case.controls[0].receiver_indices,
            case.sites["gold"].receiver_indices,
        )
        if highlight_review.get("distance_to_gold") != actual_highlight_distance:
            issues.append(
                "annotation.highlight.distance_to_gold must match the frozen token spans"
            )
        if control_review.get("distance_to_gold") != actual_control_distance:
            issues.append(
                "annotation.control.distance_to_gold must match the frozen token spans"
            )
        if (
            abs(actual_highlight_distance - actual_control_distance)
            > CONFIRMATORY_CONTROL_DISTANCE_CALIPER
        ):
            issues.append(
                "highlight/control distance gap exceeds the confirmatory caliper"
            )
        actual_highlight_side = _span_side(
            case.sites["highlight"].receiver_indices,
            case.sites["gold"].receiver_indices,
        )
        actual_control_side = _span_side(
            case.controls[0].receiver_indices,
            case.sites["gold"].receiver_indices,
        )
        if actual_highlight_side not in {"before", "after"}:
            issues.append("highlight must be disjoint and on one side of the gold span")
        if actual_control_side != actual_highlight_side:
            issues.append("highlight and control must be on the same side of the gold span")
        if highlight_review.get("side_of_gold") != actual_highlight_side:
            issues.append("annotation.highlight.side_of_gold must match the frozen sites")
        if control_review.get("side_of_gold") != actual_control_side:
            issues.append("annotation.control.side_of_gold must match the frozen sites")
    declared_caliper = provenance.get("max_control_distance_gap")
    if (
        isinstance(declared_caliper, bool)
        or not isinstance(declared_caliper, int)
        or declared_caliper != CONFIRMATORY_CONTROL_DISTANCE_CALIPER
    ):
        issues.append(
            "provenance.max_control_distance_gap must equal the predeclared "
            f"confirmatory caliper {CONFIRMATORY_CONTROL_DISTANCE_CALIPER}"
        )

    if provenance.get("protocol_version") != CONFIRMATORY_PROTOCOL_VERSION:
        issues.append(
            f"provenance.protocol_version must be {CONFIRMATORY_PROTOCOL_VERSION!r}"
        )
    if provenance.get("control_rule") != CONFIRMATORY_CONTROL_RULE:
        issues.append("provenance.control_rule does not match the confirmatory rule")
    if provenance.get("selection_is_effect_blind") is not True:
        issues.append("provenance.selection_is_effect_blind must be true")
    if provenance.get("manual_review_required") is not True:
        issues.append("provenance.manual_review_required must be true")
    top_k = provenance.get("top_k")
    if isinstance(top_k, bool) or top_k != 5:
        issues.append("provenance.top_k must equal the frozen RQ3 cutoff 5")
    for digest_field in (
        "behavior_artifact_sha256",
        "attribution_artifact_sha256",
    ):
        if not _is_sha256(provenance.get(digest_field)):
            issues.append(f"provenance.{digest_field} must be a SHA-256 digest")
    for name_field in (
        "behavior_artifact_name",
        "attribution_artifact_name",
    ):
        if not str(provenance.get(name_field, "")).strip():
            issues.append(f"provenance.{name_field} must be non-empty")

    top_k_indices = provenance.get("top_k_indices")
    valid_top_k_indices = (
        isinstance(top_k_indices, list)
        and len(top_k_indices) == 5
        and len(set(top_k_indices)) == 5
        and all(
            not isinstance(index, bool) and isinstance(index, int) and index >= 0
            for index in top_k_indices
        )
    )
    if not valid_top_k_indices:
        issues.append("provenance.top_k_indices must contain five unique token indices")
        top_k_index_set: set[int] = set()
    else:
        top_k_index_set = set(top_k_indices)
    top_k_attribution = provenance.get("top_k_attribution")
    valid_top_k_attribution = (
        valid_top_k_indices
        and isinstance(top_k_attribution, list)
        and len(top_k_attribution) == 5
    )
    ranked_scores: list[float] = []
    if valid_top_k_attribution:
        for rank, entry in enumerate(top_k_attribution, start=1):
            if not isinstance(entry, Mapping):
                valid_top_k_attribution = False
                break
            score = entry.get("score")
            if (
                entry.get("rank") != rank
                or entry.get("index") != top_k_indices[rank - 1]
                or not isinstance(entry.get("token"), str)
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
            ):
                valid_top_k_attribution = False
                break
            ranked_scores.append(float(score))
        if valid_top_k_attribution and any(
            left < right for left, right in zip(ranked_scores, ranked_scores[1:])
        ):
            valid_top_k_attribution = False
    if not valid_top_k_attribution:
        issues.append(
            "provenance.top_k_attribution must match the five ranked token indices"
        )
    highlight_rank = highlight_review.get("rank")
    target_token_index = highlight_review.get("target_token_index")
    if (
        isinstance(highlight_rank, bool)
        or not isinstance(highlight_rank, int)
        or not 1 <= highlight_rank <= 5
    ):
        issues.append("annotation.highlight.rank must be in [1, 5]")
    elif valid_top_k_indices and target_token_index != top_k_indices[highlight_rank - 1]:
        issues.append("highlight target_token_index must match its frozen top-k rank")
    if (
        isinstance(target_token_index, bool)
        or not isinstance(target_token_index, int)
        or target_token_index not in case.sites["highlight"].receiver_indices
    ):
        issues.append("highlight target_token_index must belong to the highlight site")
    if top_k_index_set.intersection(case.sites["gold"].receiver_indices):
        issues.append("the frozen top-k must exclude the gold answer site")
    if case.controls and top_k_index_set.intersection(
        case.controls[0].receiver_indices
    ):
        issues.append("the matched control must be outside the frozen top-k")
    explanation_rank = explanation.get("target_rank")
    if explanation_rank != highlight_rank:
        issues.append("explanation.target_rank must equal annotation.highlight.rank")
    if (
        valid_top_k_attribution
        and isinstance(highlight_rank, int)
        and not isinstance(highlight_rank, bool)
        and 1 <= highlight_rank <= 5
    ):
        frozen_score = ranked_scores[highlight_rank - 1]
        for score_name, score in (
            ("annotation.highlight.score", highlight_review.get("score")),
            ("explanation.target_score", explanation.get("target_score")),
        ):
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
                or not math.isclose(
                    float(score), frozen_score, rel_tol=0.0, abs_tol=1e-12
                )
            ):
                issues.append(f"{score_name} must match the frozen top-k score")

    if provenance.get("dataset") != "conflicting":
        issues.append("provenance.dataset must be 'conflicting'")
    if provenance.get("instance") != "context":
        issues.append("provenance.instance must be 'context'")
    if case.add_special_tokens is not True:
        issues.append("confirmatory prompt tokenization must add special tokens")

    for label, value in (
        ("provenance.attribution_method", provenance.get("attribution_method")),
        ("provenance.explanation.method", explanation.get("method")),
        ("provenance.explanation.target.attribution_method", target.get("attribution_method")),
    ):
        if value != CONFIRMATORY_ATTRIBUTION_METHOD:
            issues.append(f"{label} must be {CONFIRMATORY_ATTRIBUTION_METHOD!r}")
    if explanation.get("schema_version") != CONFIRMATORY_EXPLANATION_SCHEMA_VERSION:
        issues.append(
            "provenance.explanation.schema_version must be "
            f"{CONFIRMATORY_EXPLANATION_SCHEMA_VERSION}"
        )
    for target_field, expected in (
        ("objective", "first_generated_token"),
        ("generation_step", 0),
        ("query_position", "last_prompt_token"),
        ("head_selection", CONFIRMATORY_HEAD_SELECTION),
        ("head_selection_schema_version", 1),
        ("head_selection_objective", CONFIRMATORY_HEAD_SELECTION_OBJECTIVE),
        ("head_selection_target_side", "positive"),
        ("head_selection_prompt_add_special_tokens", True),
        ("head_selection_candidate_add_special_tokens", False),
        ("head_selection_candidate_leading_space", True),
    ):
        if target.get(target_field) != expected:
            issues.append(
                f"provenance.explanation.target.{target_field} must be {expected!r}"
            )

    for target_field in ("selected_layer", "selected_head", "target_token_id"):
        value = target.get(target_field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            issues.append(
                f"provenance.explanation.target.{target_field} must be an integer >= 0"
            )
    head_selection_layers = target.get("head_selection_layers")
    if (
        not isinstance(head_selection_layers, list)
        or not head_selection_layers
        or any(
            isinstance(layer, bool) or not isinstance(layer, int) or layer < 0
            for layer in head_selection_layers
        )
        or head_selection_layers != sorted(set(head_selection_layers))
    ):
        issues.append(
            "provenance.explanation.target.head_selection_layers must be a "
            "non-empty sorted unique integer list"
        )
    elif target.get("selected_layer") not in head_selection_layers:
        issues.append("selected_layer must belong to head_selection_layers")
    for target_field in (
        "head_selection_target_token_id",
        "head_selection_alternative_token_id",
    ):
        value = target.get(target_field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            issues.append(
                f"provenance.explanation.target.{target_field} must be an integer >= 0"
            )
    if target.get("head_selection_target_token_id") != case.receiver_first_token_id:
        issues.append(
            "head_selection_target_token_id must equal receiver_first_token_id"
        )
    if target.get("head_selection_alternative_token_id") != case.donor_first_token_id:
        issues.append(
            "head_selection_alternative_token_id must equal donor_first_token_id"
        )
    if target.get("head_selection_alternative_token_id") == target.get(
        "head_selection_target_token_id"
    ):
        issues.append("head-selection target and alternative token ids must differ")

    model_id = str(provenance.get("model_id", "")).strip()
    if not model_id:
        issues.append("provenance.model_id must be non-empty")
    if str(provenance.get("attribution_model_id", "")).strip() != model_id:
        issues.append("provenance.attribution_model_id must equal provenance.model_id")
    if str(target.get("head_selection_model_id", "")).strip() != model_id:
        issues.append(
            "provenance.explanation.target.head_selection_model_id must equal provenance.model_id"
        )
    if str(target.get("head_selection_loader_model_id", "")).strip() != model_id:
        issues.append(
            "head_selection_loader_model_id must equal provenance.model_id"
        )
    if case.tokenizer_name_or_path != model_id:
        issues.append("tokenizer_name_or_path must equal provenance.model_id")

    for digest_field in (
        "head_selection_file_sha256",
        "head_selection_input_sha256",
    ):
        if not _is_sha256(target.get(digest_field)):
            issues.append(
                f"provenance.explanation.target.{digest_field} must be a SHA-256 digest"
            )
    input_row_count = target.get("head_selection_input_row_count")
    head_source_index = target.get("head_selection_source_index")
    if (
        isinstance(input_row_count, bool)
        or not isinstance(input_row_count, int)
        or input_row_count < 1
    ):
        issues.append("head_selection_input_row_count must be an integer >= 1")
    if (
        isinstance(head_source_index, bool)
        or not isinstance(head_source_index, int)
        or head_source_index < 0
    ):
        issues.append("head_selection_source_index must be an integer >= 0")
    else:
        if head_source_index != provenance.get("source_index"):
            issues.append("head_selection_source_index must equal provenance.source_index")
        if isinstance(input_row_count, int) and head_source_index >= input_row_count:
            issues.append("head_selection_source_index must be within the selector input")
    receiver_prompt_digest = hashlib.sha256(
        case.receiver_prompt.encode("utf-8")
    ).hexdigest()
    if provenance.get("receiver_prompt_sha256") != receiver_prompt_digest:
        issues.append("receiver_prompt_sha256 must match the frozen receiver prompt")
    if target.get("head_selection_prompt_sha256") != receiver_prompt_digest:
        issues.append("head_selection_prompt_sha256 must match the frozen receiver prompt")
    donor_prompt_digest = hashlib.sha256(case.donor_prompt.encode("utf-8")).hexdigest()
    if provenance.get("donor_prompt_sha256") != donor_prompt_digest:
        issues.append("donor_prompt_sha256 must match the frozen donor prompt")

    dataset_revision_requested = provenance.get("dataset_revision_requested")
    dataset_revision_effective = provenance.get("dataset_revision_effective")
    if not str(provenance.get("dataset_repo_id", "")).strip():
        issues.append("provenance.dataset_repo_id must be non-empty")
    if not str(provenance.get("base_dataset", "")).strip():
        issues.append("provenance.base_dataset must be non-empty")
    if not _is_commit_sha(dataset_revision_requested):
        issues.append("dataset_revision_requested must be a pinned 40-character commit SHA")
    if dataset_revision_effective != dataset_revision_requested:
        issues.append("dataset_revision_effective must equal dataset_revision_requested")
    if not str(provenance.get("dataset_source_filename", "")).strip():
        issues.append("provenance.dataset_source_filename must be non-empty")
    if not _is_sha256(provenance.get("dataset_source_sha256")):
        issues.append("provenance.dataset_source_sha256 must be a SHA-256 digest")

    revision_fields = {
        "model_revision_requested": provenance.get("model_revision_requested"),
        "model_revision_effective": provenance.get("model_revision_effective"),
        "behavior_model_revision_requested": provenance.get(
            "behavior_model_revision_requested"
        ),
        "behavior_model_revision_effective": provenance.get(
            "behavior_model_revision_effective"
        ),
        "builder_model_revision_requested": provenance.get(
            "builder_model_revision_requested"
        ),
        "tokenizer_revision_requested": provenance.get("tokenizer_revision_requested"),
        "tokenizer_revision_effective": provenance.get("tokenizer_revision_effective"),
        "behavior_tokenizer_revision_requested": provenance.get(
            "behavior_tokenizer_revision_requested"
        ),
        "behavior_tokenizer_revision_effective": provenance.get(
            "behavior_tokenizer_revision_effective"
        ),
        "builder_tokenizer_revision_requested": provenance.get(
            "builder_tokenizer_revision_requested"
        ),
        "builder_tokenizer_revision_effective": provenance.get(
            "builder_tokenizer_revision_effective"
        ),
        "head_selection_model_revision_requested": target.get(
            "head_selection_model_revision_requested"
        ),
        "head_selection_model_revision_effective": target.get(
            "head_selection_model_revision_effective"
        ),
        "head_selection_tokenizer_revision_requested": target.get(
            "head_selection_tokenizer_revision_requested"
        ),
        "head_selection_tokenizer_revision_effective": target.get(
            "head_selection_tokenizer_revision_effective"
        ),
    }
    for revision_field, value in revision_fields.items():
        if not _is_commit_sha(value):
            issues.append(
                f"{revision_field} must be a pinned 40-character commit SHA"
            )

    model_revision = str(revision_fields["model_revision_requested"] or "").strip()
    for revision_field in (
        "model_revision_effective",
        "behavior_model_revision_requested",
        "behavior_model_revision_effective",
        "builder_model_revision_requested",
        "head_selection_model_revision_requested",
        "head_selection_model_revision_effective",
    ):
        if str(revision_fields[revision_field] or "").strip() != model_revision:
            issues.append(
                f"{revision_field} must equal model_revision_requested"
            )

    tokenizer_revision = str(
        revision_fields["tokenizer_revision_requested"] or ""
    ).strip()
    for revision_field in (
        "tokenizer_revision_effective",
        "behavior_tokenizer_revision_requested",
        "behavior_tokenizer_revision_effective",
        "builder_tokenizer_revision_requested",
        "builder_tokenizer_revision_effective",
        "head_selection_tokenizer_revision_requested",
        "head_selection_tokenizer_revision_effective",
    ):
        if str(revision_fields[revision_field] or "").strip() != tokenizer_revision:
            issues.append(
                f"{revision_field} must equal tokenizer_revision_requested"
            )
    if str(case.tokenizer_revision or "").strip() != tokenizer_revision:
        issues.append("case.tokenizer_revision must equal tokenizer_revision_requested")

    if case.annotation.get("status") == "approved":
        manual_review = provenance.get("manual_review", {})
        if not isinstance(manual_review, Mapping):
            manual_review = {}
        for digest_field in (
            "pending_case_sha256",
            "review_surface_sha256",
            "review_csv_sha256",
        ):
            if not _is_sha256(manual_review.get(digest_field)):
                issues.append(
                    f"provenance.manual_review.{digest_field} must be a SHA-256 digest"
                )
        if _is_sha256(manual_review.get("review_surface_sha256")) and (
            manual_review.get("review_surface_sha256")
            != case_review_surface_sha256(case)
        ):
            issues.append(
                "manual review surface hash does not match the approved case"
            )

    return tuple(issues)


def _required(raw: Mapping[str, Any], key: str) -> Any:
    if key not in raw:
        raise ValueError(f"missing required field {key!r}")
    return raw[key]


def _mapping(raw: Mapping[str, Any], key: str, *, required: bool = True) -> Mapping[str, Any]:
    value = _required(raw, key) if required else raw.get(key, {})
    if not isinstance(value, Mapping):
        raise ValueError(f"{key} must be an object")
    return value


def _nonempty_string(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _integer(value: Any, *, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(value)


def _parse_indices(
    value: Any,
    *,
    name: str,
    allow_empty: bool = False,
) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be an array of integers")
    indices = tuple(_integer(item, name=f"{name}[]") for item in value)
    if not allow_empty and not indices:
        raise ValueError(f"{name} must be non-empty")
    if tuple(sorted(indices)) != indices:
        raise ValueError(f"{name} must be sorted")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{name} must not contain duplicates")
    return indices


def _parse_int_sequence(
    value: Any,
    *,
    name: str,
    allow_empty: bool = False,
) -> tuple[int, ...]:
    """Parse ordered integer values without index-set uniqueness constraints."""

    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be an array of integers")
    values = tuple(_integer(item, name=f"{name}[]") for item in value)
    if not allow_empty and not values:
        raise ValueError(f"{name} must be non-empty")
    return values


def _parse_optional_int(value: Any, *, name: str) -> int | None:
    if value is None:
        return None
    return _integer(value, name=name)


def _parse_char_span(value: Any, *, name: str) -> tuple[int, int] | None:
    if value is None:
        return None
    span = _parse_indices(value, name=name)
    if len(span) != 2:
        raise ValueError(f"{name} must contain exactly [start, end]")
    if span[0] >= span[1]:
        raise ValueError(f"{name} must satisfy start < end")
    return span


def _parse_site(raw: Mapping[str, Any], *, name: str) -> IndexedPatchSite:
    whole_word = raw.get("whole_word", True)
    if not isinstance(whole_word, bool):
        raise ValueError(f"{name}.whole_word must be boolean")
    return IndexedPatchSite(
        donor_indices=_parse_indices(
            _required(raw, "donor_indices"), name=f"{name}.donor_indices"
        ),
        receiver_indices=_parse_indices(
            _required(raw, "receiver_indices"), name=f"{name}.receiver_indices"
        ),
        donor_text=str(raw.get("donor_text", "")),
        receiver_text=str(raw.get("receiver_text", "")),
        char_span=_parse_char_span(raw.get("char_span"), name=f"{name}.char_span"),
        whole_word=whole_word,
        prefix_divergence_count=_integer(
            raw.get("prefix_divergence_count", 0),
            name=f"{name}.prefix_divergence_count",
        ),
        lag_from_last_divergence=_parse_optional_int(
            raw.get("lag_from_last_divergence"),
            name=f"{name}.lag_from_last_divergence",
        ),
    )


def parse_case(raw: Mapping[str, Any]) -> CausalHighlightCase:
    """Parse and validate one strict schema-v2 mapping."""

    if not isinstance(raw, Mapping):
        raise ValueError("case must be an object")
    sites_raw = _mapping(raw, "sites")
    if set(sites_raw) != set(SITE_NAMES):
        raise ValueError(f"sites must be exactly {SITE_NAMES!r}")
    sites = {
        name: _parse_site(_mapping(sites_raw, name), name=f"sites.{name}")
        for name in SITE_NAMES
    }

    controls_raw = _required(raw, "controls")
    if isinstance(controls_raw, (str, bytes)) or not isinstance(controls_raw, Sequence):
        raise ValueError("controls must be an array")
    controls: list[IndexedPatchSite] = []
    for index, control in enumerate(controls_raw):
        if not isinstance(control, Mapping):
            raise ValueError(f"controls[{index}] must be an object")
        controls.append(_parse_site(control, name=f"controls[{index}]"))

    revision = raw.get("tokenizer_revision")
    if revision is not None and not isinstance(revision, str):
        raise ValueError("tokenizer_revision must be a string or null")
    add_special_tokens = _required(raw, "add_special_tokens")
    if not isinstance(add_special_tokens, bool):
        raise ValueError("add_special_tokens must be boolean")

    case = CausalHighlightCase(
        case_id=_nonempty_string(_required(raw, "case_id"), name="case_id"),
        source_example_id=_nonempty_string(
            _required(raw, "source_example_id"), name="source_example_id"
        ),
        category=_nonempty_string(_required(raw, "category"), name="category"),  # type: ignore[arg-type]
        receiver_prompt=_nonempty_string(
            _required(raw, "receiver_prompt"), name="receiver_prompt"
        ),
        donor_prompt=_nonempty_string(_required(raw, "donor_prompt"), name="donor_prompt"),
        receiver_answer=_nonempty_string(
            _required(raw, "receiver_answer"), name="receiver_answer"
        ),
        donor_answer=_nonempty_string(_required(raw, "donor_answer"), name="donor_answer"),
        receiver_first_token_id=_integer(
            _required(raw, "receiver_first_token_id"), name="receiver_first_token_id"
        ),
        donor_first_token_id=_integer(
            _required(raw, "donor_first_token_id"), name="donor_first_token_id"
        ),
        sites=sites,
        controls=tuple(controls),
        tokenizer_name_or_path=_nonempty_string(
            _required(raw, "tokenizer_name_or_path"), name="tokenizer_name_or_path"
        ),
        tokenizer_revision=revision,
        add_special_tokens=add_special_tokens,
        receiver_token_ids_sha256=_nonempty_string(
            _required(raw, "receiver_token_ids_sha256"), name="receiver_token_ids_sha256"
        ),
        donor_token_ids_sha256=_nonempty_string(
            _required(raw, "donor_token_ids_sha256"), name="donor_token_ids_sha256"
        ),
        divergent_indices=_parse_indices(
            _required(raw, "divergent_indices"), name="divergent_indices"
        ),
        annotation=dict(_mapping(raw, "annotation")),
        provenance=dict(_mapping(raw, "provenance")),
        metadata=dict(_mapping(raw, "metadata", required=False)),
        schema_version=_nonempty_string(
            _required(raw, "schema_version"), name="schema_version"
        ),
    )
    validate_case(case)
    return case


def _validate_digest(value: str, *, name: str) -> None:
    if (
        len(value) != 64
        or value != value.lower()
        or any(char not in "0123456789abcdef" for char in value)
    ):
        raise ValueError(f"{name} must be a lowercase 64-character SHA-256 hex digest")


def _validate_site(site: IndexedPatchSite, *, name: str) -> None:
    donor = _parse_indices(site.donor_indices, name=f"{name}.donor_indices")
    receiver = _parse_indices(site.receiver_indices, name=f"{name}.receiver_indices")
    if len(donor) != len(receiver):
        raise ValueError(f"{name} donor/receiver widths must match")
    if not isinstance(site.whole_word, bool):
        raise ValueError(f"{name}.whole_word must be boolean")
    _integer(site.prefix_divergence_count, name=f"{name}.prefix_divergence_count")
    _parse_optional_int(
        site.lag_from_last_divergence, name=f"{name}.lag_from_last_divergence"
    )
    _parse_char_span(site.char_span, name=f"{name}.char_span")


def validate_case(
    case: CausalHighlightCase,
    *,
    donor_token_ids: Sequence[int] | None = None,
    receiver_token_ids: Sequence[int] | None = None,
) -> None:
    """Validate schema invariants and, optionally, the actual token sequences.

    Passing actual token ids activates strict digest, bounds, alignment, and
    divergence checks.  Either both sequences or neither must be supplied.
    """

    if case.schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported schema_version={case.schema_version!r}; expected {SCHEMA_VERSION!r}"
        )
    for name, value in (
        ("case_id", case.case_id),
        ("source_example_id", case.source_example_id),
        ("receiver_prompt", case.receiver_prompt),
        ("donor_prompt", case.donor_prompt),
        ("receiver_answer", case.receiver_answer),
        ("donor_answer", case.donor_answer),
        ("tokenizer_name_or_path", case.tokenizer_name_or_path),
    ):
        _nonempty_string(value, name=name)
    if case.category not in CATEGORIES:
        raise ValueError(f"category must be one of {CATEGORIES!r}")
    if case.receiver_prompt == case.donor_prompt:
        raise ValueError("receiver_prompt and donor_prompt must differ")
    if case.receiver_answer == case.donor_answer:
        raise ValueError("receiver_answer and donor_answer must differ")
    _integer(case.receiver_first_token_id, name="receiver_first_token_id")
    _integer(case.donor_first_token_id, name="donor_first_token_id")
    if case.receiver_first_token_id == case.donor_first_token_id:
        raise ValueError("receiver_first_token_id and donor_first_token_id must differ")
    if not isinstance(case.add_special_tokens, bool):
        raise ValueError("add_special_tokens must be boolean")
    if set(case.sites) != set(SITE_NAMES):
        raise ValueError(f"sites must be exactly {SITE_NAMES!r}")
    if not case.controls:
        raise ValueError("controls must contain at least one matched control")
    if not isinstance(case.annotation, Mapping):
        raise ValueError("annotation must be an object")
    if case.annotation.get("status") not in {"pending", "approved", "rejected"}:
        raise ValueError("annotation.status must be pending, approved, or rejected")
    if not isinstance(case.provenance, Mapping) or not isinstance(case.metadata, Mapping):
        raise ValueError("provenance and metadata must be objects")
    _validate_digest(case.receiver_token_ids_sha256, name="receiver_token_ids_sha256")
    _validate_digest(case.donor_token_ids_sha256, name="donor_token_ids_sha256")
    divergent = set(_parse_indices(case.divergent_indices, name="divergent_indices"))

    gold = case.sites["gold"]
    highlight = case.sites["highlight"]
    _validate_site(gold, name="sites.gold")
    _validate_site(highlight, name="sites.highlight")
    if not set(gold.receiver_indices).intersection(divergent):
        raise ValueError("gold receiver site must contain a donor/receiver divergence")
    if not highlight.whole_word:
        raise ValueError("highlight must be a whole-word site")
    if highlight.prefix_divergence_count <= 0:
        raise ValueError("highlight.prefix_divergence_count must be > 0")
    if set(gold.receiver_indices) & set(highlight.receiver_indices):
        raise ValueError("gold and highlight receiver sites must be disjoint")
    if set(highlight.receiver_indices) & divergent:
        raise ValueError("highlight receiver site must exclude divergent indices")

    occupied_controls: set[int] = set()
    for index, control in enumerate(case.controls):
        _validate_site(control, name=f"controls[{index}]")
        if not control.whole_word:
            raise ValueError(f"controls[{index}] must be a whole-word site")
        if len(control.receiver_indices) != len(highlight.receiver_indices):
            raise ValueError(f"controls[{index}] must match highlight token width")
        if control.prefix_divergence_count != highlight.prefix_divergence_count:
            raise ValueError(
                f"controls[{index}] must match highlight.prefix_divergence_count"
            )
        control_indices = set(control.receiver_indices)
        if control_indices & divergent:
            raise ValueError(f"controls[{index}] must exclude divergent indices")
        if control_indices & set(gold.receiver_indices):
            raise ValueError(f"controls[{index}] must be disjoint from gold")
        if control_indices & set(highlight.receiver_indices):
            raise ValueError(f"controls[{index}] must be disjoint from highlight")
        if control_indices & occupied_controls:
            raise ValueError("matched controls must be mutually disjoint")
        occupied_controls.update(control_indices)

    if (donor_token_ids is None) != (receiver_token_ids is None):
        raise ValueError("donor_token_ids and receiver_token_ids must be supplied together")
    if donor_token_ids is None or receiver_token_ids is None:
        return

    donor_ids = _parse_int_sequence(donor_token_ids, name="donor_token_ids", allow_empty=True)
    receiver_ids = _parse_int_sequence(
        receiver_token_ids, name="receiver_token_ids", allow_empty=True
    )
    if not donor_ids or not receiver_ids:
        raise ValueError("token-id sequences must be non-empty")
    if len(donor_ids) != len(receiver_ids):
        raise ValueError("donor and receiver token-id sequences must have equal length")
    if token_ids_sha256(donor_ids) != case.donor_token_ids_sha256:
        raise ValueError("donor token-id SHA-256 mismatch")
    if token_ids_sha256(receiver_ids) != case.receiver_token_ids_sha256:
        raise ValueError("receiver token-id SHA-256 mismatch")
    actual_divergent = tuple(
        index for index, (donor, receiver) in enumerate(zip(donor_ids, receiver_ids))
        if donor != receiver
    )
    if actual_divergent != case.divergent_indices:
        raise ValueError("divergent_indices do not match token-id sequences")

    for name, site in (
        ("gold", gold),
        ("highlight", highlight),
        *((f"control_{i}", site) for i, site in enumerate(case.controls)),
    ):
        if max(site.donor_indices) >= len(donor_ids):
            raise ValueError(f"{name} donor index out of range")
        if max(site.receiver_indices) >= len(receiver_ids):
            raise ValueError(f"{name} receiver index out of range")
        if name != "gold":
            donor_site_ids = tuple(donor_ids[i] for i in site.donor_indices)
            receiver_site_ids = tuple(receiver_ids[i] for i in site.receiver_indices)
            if donor_site_ids != receiver_site_ids:
                raise ValueError(f"{name} donor/receiver site tokens must match")


def _site_to_dict(site: IndexedPatchSite) -> dict[str, Any]:
    return {
        "donor_indices": list(site.donor_indices),
        "receiver_indices": list(site.receiver_indices),
        "donor_text": site.donor_text,
        "receiver_text": site.receiver_text,
        "char_span": list(site.char_span) if site.char_span is not None else None,
        "whole_word": site.whole_word,
        "prefix_divergence_count": site.prefix_divergence_count,
        "lag_from_last_divergence": site.lag_from_last_divergence,
    }


def case_to_dict(case: CausalHighlightCase) -> dict[str, Any]:
    """Serialize a validated case into deterministic JSON-compatible values."""

    validate_case(case)
    return {
        "schema_version": case.schema_version,
        "case_id": case.case_id,
        "source_example_id": case.source_example_id,
        "category": case.category,
        "receiver_prompt": case.receiver_prompt,
        "donor_prompt": case.donor_prompt,
        "receiver_answer": case.receiver_answer,
        "donor_answer": case.donor_answer,
        "receiver_first_token_id": case.receiver_first_token_id,
        "donor_first_token_id": case.donor_first_token_id,
        "sites": {name: _site_to_dict(case.sites[name]) for name in SITE_NAMES},
        "controls": [_site_to_dict(site) for site in case.controls],
        "tokenizer_name_or_path": case.tokenizer_name_or_path,
        "tokenizer_revision": case.tokenizer_revision,
        "add_special_tokens": case.add_special_tokens,
        "receiver_token_ids_sha256": case.receiver_token_ids_sha256,
        "donor_token_ids_sha256": case.donor_token_ids_sha256,
        "divergent_indices": list(case.divergent_indices),
        "annotation": dict(case.annotation),
        "provenance": dict(case.provenance),
        "metadata": dict(case.metadata),
    }


def case_sha256(case: CausalHighlightCase | Mapping[str, Any]) -> str:
    """Hash all semantic case fields using canonical sorted JSON."""

    parsed = case if isinstance(case, CausalHighlightCase) else parse_case(case)
    payload = json.dumps(
        case_to_dict(parsed), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def case_review_surface_sha256(
    case: CausalHighlightCase | Mapping[str, Any],
) -> str:
    """Hash the reviewed case while excluding its self-referential review record."""

    parsed = case if isinstance(case, CausalHighlightCase) else parse_case(case)
    raw = case_to_dict(parsed)
    provenance = dict(raw["provenance"])
    provenance.pop("manual_review", None)
    raw["provenance"] = provenance
    payload = json.dumps(
        raw,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_cases(path: str | Path) -> list[CausalHighlightCase]:
    """Load strict JSONL cases, rejecting malformed rows and duplicate ids."""

    source = Path(path)
    cases: list[CausalHighlightCase] = []
    seen: set[str] = set()
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL at {source}:{line_number}: {error}") from error
            if not isinstance(raw, Mapping):
                raise ValueError(f"JSONL row at {source}:{line_number} must be an object")
            try:
                case = parse_case(raw)
            except Exception as error:
                raise ValueError(f"invalid causal case at {source}:{line_number}: {error}") from error
            if case.case_id in seen:
                raise ValueError(
                    f"duplicate case_id at {source}:{line_number}: {case.case_id!r}"
                )
            seen.add(case.case_id)
            cases.append(case)
    if not cases:
        raise ValueError(f"no cases found in {source}")
    return cases


# Clear aliases for callers migrating from the AoM pilot names.
parse_causal_highlight_case = parse_case
load_causal_highlight_cases = load_cases
