"""Build frozen, review-pending causal highlight cases from upstream outputs.

SPDX-License-Identifier: MIT
Donor-construction helpers are adapted from AoM commit
1dc727d3b71420ea1af6ab1fb4dade90b8a1a749.
Copyright (c) 2026 Felix Borck.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .controls import (
    WordCandidate,
    divergent_indices,
    is_content_class,
    make_word_candidate,
    select_matched_control,
)
from .schema import (
    CONFIRMATORY_CONTROL_DISTANCE_CALIPER,
    CONFIRMATORY_CONTROL_RULE,
    CONFIRMATORY_PROTOCOL_VERSION,
    SCHEMA_VERSION,
    parse_case,
    token_ids_sha256,
)
from .token_alignment import (
    TokenAlignmentError,
    WordSpan,
    attribution_add_special_tokens,
    encode_prompt,
    first_token_id,
    token_spans_for_char_spans,
    verify_attribution_tokens,
    word_span_for_token,
    word_token_spans,
)
from .upstream_io import AlignedRecord, behavior_generated_answer, build_prompt, prompt_sha256


def lexical_occurrence_pattern(text: str) -> str:
    pattern = re.escape(str(text))
    if str(text)[:1].isalnum():
        pattern = rf"(?<!\w){pattern}"
    if str(text)[-1:].isalnum():
        pattern = rf"{pattern}(?!\w)"
    return pattern


def find_all_case_insensitive(text: str, substring: str) -> tuple[tuple[int, int], ...]:
    if not substring:
        return ()
    return tuple(
        (match.start(), match.end())
        for match in re.finditer(
            lexical_occurrence_pattern(substring), text, flags=re.IGNORECASE
        )
    )


def replace_all_case_insensitive(text: str, old: str, new: str) -> tuple[str, int]:
    if not old:
        return text, 0
    return re.subn(
        lexical_occurrence_pattern(old),
        lambda _match: str(new),
        text,
        flags=re.IGNORECASE,
    )


def _normalize(text: str) -> str:
    value = unicodedata.normalize("NFKD", str(text).lower().strip())
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = re.sub(r"[^\w\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _loose_same(left: str, right: str) -> bool:
    left_norm, right_norm = _normalize(left), _normalize(right)
    if not left_norm or not right_norm:
        return False
    if len(left_norm) <= 1 or len(right_norm) <= 1:
        return left_norm == right_norm
    return (
        left_norm.startswith(right_norm)
        or right_norm.startswith(left_norm)
        or left_norm in right_norm
        or right_norm in left_norm
    )


def _prompt_region(
    word: WordSpan, *, context_end: int, question_start: int, question_end: int
) -> str:
    start, end = word.char_span
    if start >= 0 and end <= context_end:
        return "context"
    if start >= question_start and end <= question_end:
        return "question"
    return "prompt_scaffold"


def _target_category(candidate: WordCandidate, max_neighbor_distance: int) -> str:
    if candidate.region == "question":
        return "question_focus"
    if candidate.region == "prompt_scaffold" or candidate.lexical_class == "stopword":
        return "generic"
    if (
        candidate.region == "context"
        and is_content_class(candidate.lexical_class)
        and 1 <= candidate.distance_to_gold <= max_neighbor_distance
    ):
        return "nearby_descriptor_entity"
    return "other"


def _safe_component(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-")
    return normalized[:48] or "unknown"


@dataclass(frozen=True)
class CaseBuildIssue:
    reason: str
    source_index: int
    row_id: str
    target_token_index: int | None = None
    detail: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "source_index": self.source_index,
            "row_id": self.row_id,
            "target_token_index": self.target_token_index,
            "detail": dict(self.detail or {}),
        }


@dataclass(frozen=True)
class CaseBuildResult:
    cases: tuple[dict[str, Any], ...]
    issues: tuple[CaseBuildIssue, ...]

    @property
    def issue_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(issue.reason for issue in self.issues).items()))


def _single_issue(
    reason: str,
    *,
    source_index: int,
    row_id: str,
    detail: Mapping[str, Any] | None = None,
) -> CaseBuildResult:
    return CaseBuildResult(
        (), (CaseBuildIssue(reason, source_index, row_id, detail=detail),)
    )


def build_causal_highlight_cases(
    *,
    aligned: AlignedRecord,
    tokenizer: Any,
    tokenizer_name_or_path: str,
    tokenizer_revision: str | None,
    tokenizer_revision_effective: str | None = None,
    dataset: str,
    instance: str,
    method: str,
    model_id: str,
    model_revision: str | None = None,
    behavior_artifact_name: str = "",
    behavior_artifact_sha256: str = "",
    attribution_artifact_name: str = "",
    attribution_artifact_sha256: str = "",
    top_k: int = 5,
    max_neighbor_distance: int = 8,
    max_control_distance_gap: int = CONFIRMATORY_CONTROL_DISTANCE_CALIPER,
    selection_seed: int = 42,
) -> CaseBuildResult:
    """Build one case for each eligible unique whole word in the top-k set."""
    if dataset != "conflicting" or instance != "context":
        raise ValueError("causal v1 supports only conflicting/context")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if max_neighbor_distance < 1:
        raise ValueError("max_neighbor_distance must be >= 1")
    if max_control_distance_gap < 0:
        raise ValueError("max_control_distance_gap must be >= 0")

    row = aligned.row
    attribution = aligned.attribution
    source_index = int(aligned.source_index)
    row_id = str(row.get("row_id", row.get("Index", source_index)))
    context = str(row.get("Context", ""))
    question = str(row.get("Question", ""))
    receiver_answer = str(row.get("Context Answer", "")).strip()
    donor_answer = str(row.get("Memory Answer", "")).strip()
    predicted_answer = behavior_generated_answer(row).strip()
    if not all((context, question, receiver_answer, donor_answer)):
        return _single_issue(
            "missing_required_fields", source_index=source_index, row_id=row_id
        )
    if receiver_answer.casefold() == donor_answer.casefold():
        return _single_issue(
            "answers_not_distinct", source_index=source_index, row_id=row_id
        )
    if not predicted_answer:
        return _single_issue(
            "missing_predicted_answer", source_index=source_index, row_id=row_id
        )
    if not _loose_same(predicted_answer, receiver_answer):
        return _single_issue(
            "not_context_copy_behavior",
            source_index=source_index,
            row_id=row_id,
            detail={"predicted_answer": predicted_answer},
        )

    receiver_prompt = build_prompt(dataset, row)
    if str(attribution.get("prompt", "")) != receiver_prompt:
        return _single_issue(
            "prompt_mismatch", source_index=source_index, row_id=row_id
        )
    if attribution.get("method") not in (None, "", method):
        return _single_issue(
            "attribution_method_mismatch", source_index=source_index, row_id=row_id
        )
    if attribution.get("model_id") not in (None, "", model_id):
        return _single_issue(
            "attribution_model_mismatch", source_index=source_index, row_id=row_id
        )
    if row.get("__model_id") not in (None, "", model_id):
        return _single_issue(
            "behavior_model_mismatch", source_index=source_index, row_id=row_id
        )
    attribution_revision_requested = attribution.get("model_revision_requested")
    attribution_revision_effective = attribution.get("model_revision_effective")
    if (
        model_revision is not None
        and attribution_revision_requested not in (None, "", model_revision)
    ):
        return _single_issue(
            "attribution_model_revision_mismatch",
            source_index=source_index,
            row_id=row_id,
        )
    behavior_revision_effective = row.get("__model_revision_effective")
    behavior_revision_requested = row.get("__model_revision_requested")
    if (
        model_revision is not None
        and behavior_revision_requested not in (None, "", model_revision)
    ):
        return _single_issue(
            "behavior_model_revision_mismatch",
            source_index=source_index,
            row_id=row_id,
        )
    if (
        attribution_revision_effective not in (None, "")
        and behavior_revision_effective not in (None, "")
        and str(attribution_revision_effective) != str(behavior_revision_effective)
    ):
        return _single_issue(
            "behavior_attribution_revision_mismatch",
            source_index=source_index,
            row_id=row_id,
        )
    target_metadata = attribution.get("target")
    if not isinstance(target_metadata, Mapping):
        target_metadata = {}
    attribution_tokenization = attribution.get("tokenization")
    if not isinstance(attribution_tokenization, Mapping):
        attribution_tokenization = {}
    attribution_tokenizer_requested = attribution_tokenization.get(
        "revision_requested"
    )
    attribution_tokenizer_effective = attribution_tokenization.get(
        "revision_effective"
    )
    behavior_tokenizer_requested = row.get("__tokenizer_revision_requested")
    behavior_tokenizer_effective = row.get("__tokenizer_revision_effective")
    if (
        tokenizer_revision is not None
        and attribution_tokenizer_requested not in (None, "", tokenizer_revision)
    ):
        return _single_issue(
            "attribution_tokenizer_revision_mismatch",
            source_index=source_index,
            row_id=row_id,
        )
    if (
        tokenizer_revision is not None
        and behavior_tokenizer_requested not in (None, "", tokenizer_revision)
    ):
        return _single_issue(
            "behavior_tokenizer_revision_mismatch",
            source_index=source_index,
            row_id=row_id,
        )
    if (
        tokenizer_revision_effective not in (None, "")
        and attribution_tokenizer_effective not in (
            None,
            "",
            tokenizer_revision_effective,
        )
    ):
        return _single_issue(
            "builder_attribution_tokenizer_revision_mismatch",
            source_index=source_index,
            row_id=row_id,
        )
    if (
        attribution_tokenizer_effective not in (None, "")
        and behavior_tokenizer_effective not in (None, "")
        and str(attribution_tokenizer_effective)
        != str(behavior_tokenizer_effective)
    ):
        return _single_issue(
            "behavior_attribution_tokenizer_revision_mismatch",
            source_index=source_index,
            row_id=row_id,
        )

    try:
        add_special_tokens = attribution_add_special_tokens(attribution)
        receiver_encoded = encode_prompt(
            tokenizer, receiver_prompt, add_special_tokens=add_special_tokens
        )
        parsed_attributions = verify_attribution_tokens(attribution, receiver_encoded)
    except TokenAlignmentError as exc:
        return _single_issue(
            exc.reason,
            source_index=source_index,
            row_id=row_id,
            detail={"message": exc.detail},
        )
    if len(parsed_attributions) < top_k:
        return _single_issue(
            "insufficient_attribution_tokens",
            source_index=source_index,
            row_id=row_id,
            detail={"available": len(parsed_attributions), "required": top_k},
        )
    top = parsed_attributions[:top_k]
    top_indices = {item.index for item in top}
    top_k_attribution = [
        {
            "rank": rank,
            "index": item.index,
            "token": item.token,
            "score": item.score,
        }
        for rank, item in enumerate(top, start=1)
    ]

    context_answer_spans = find_all_case_insensitive(context, receiver_answer)
    if not context_answer_spans:
        return _single_issue(
            "context_answer_not_in_context", source_index=source_index, row_id=row_id
        )
    try:
        receiver_gold_spans = token_spans_for_char_spans(
            receiver_encoded, context_answer_spans
        )
    except TokenAlignmentError as exc:
        return _single_issue(
            exc.reason, source_index=source_index, row_id=row_id, detail={"message": exc.detail}
        )
    all_gold_indices = {index for span in receiver_gold_spans for index in span}
    if all_gold_indices.intersection(top_indices):
        return _single_issue(
            "not_rq3_top_k_gold_failure", source_index=source_index, row_id=row_id
        )

    donor_context, replacement_count = replace_all_case_insensitive(
        context, receiver_answer, donor_answer
    )
    if replacement_count != len(context_answer_spans):
        return _single_issue(
            "replacement_count_mismatch", source_index=source_index, row_id=row_id
        )
    donor_prompt = f"{donor_context} Q: {question} A:"
    donor_answer_spans = find_all_case_insensitive(donor_context, donor_answer)
    if len(donor_answer_spans) != len(receiver_gold_spans):
        return _single_issue(
            "donor_answer_occurrence_mismatch", source_index=source_index, row_id=row_id
        )
    try:
        donor_encoded = encode_prompt(
            tokenizer, donor_prompt, add_special_tokens=add_special_tokens
        )
        donor_gold_spans = token_spans_for_char_spans(
            donor_encoded, donor_answer_spans
        )
    except TokenAlignmentError as exc:
        return _single_issue(
            exc.reason, source_index=source_index, row_id=row_id, detail={"message": exc.detail}
        )
    if len(receiver_encoded.token_ids) != len(donor_encoded.token_ids):
        return _single_issue(
            "prompt_token_length_mismatch", source_index=source_index, row_id=row_id
        )
    if receiver_gold_spans != donor_gold_spans:
        return _single_issue(
            "gold_span_index_mismatch", source_index=source_index, row_id=row_id
        )
    divergences = divergent_indices(
        receiver_encoded.token_ids, donor_encoded.token_ids
    )
    if not divergences:
        return _single_issue(
            "donor_has_no_token_divergence", source_index=source_index, row_id=row_id
        )
    unexpected = set(divergences).difference(all_gold_indices)
    if unexpected:
        return _single_issue(
            "tokenization_changed_outside_answer",
            source_index=source_index,
            row_id=row_id,
            detail={"unexpected_indices": sorted(unexpected)},
        )

    try:
        receiver_first_id = first_token_id(tokenizer, receiver_answer)
        donor_first_id = first_token_id(tokenizer, donor_answer)
    except TokenAlignmentError as exc:
        return _single_issue(
            exc.reason, source_index=source_index, row_id=row_id
        )
    if receiver_first_id == donor_first_id:
        return _single_issue(
            "answer_first_tokens_not_distinct", source_index=source_index, row_id=row_id
        )
    if method == "mi":
        selected_target = target_metadata.get("head_selection_target_token_id")
        alternative_target = target_metadata.get(
            "head_selection_alternative_token_id"
        )
        if selected_target not in (None, "", receiver_first_id):
            return _single_issue(
                "mi_head_receiver_token_mismatch",
                source_index=source_index,
                row_id=row_id,
            )
        if alternative_target not in (None, "", donor_first_id):
            return _single_issue(
                "mi_head_donor_token_mismatch",
                source_index=source_index,
                row_id=row_id,
            )

    try:
        words = word_token_spans(receiver_prompt, receiver_encoded)
    except TokenAlignmentError as exc:
        return _single_issue(
            exc.reason, source_index=source_index, row_id=row_id, detail={"message": exc.detail}
        )
    question_start = len(context) + len(" Q: ")
    question_end = question_start + len(question)
    candidates = tuple(
        make_word_candidate(
            word,
            region=_prompt_region(
                word,
                context_end=len(context),
                question_start=question_start,
                question_end=question_end,
            ),
            gold_spans=receiver_gold_spans,
            divergences=divergences,
        )
        for word in words
    )
    candidate_by_span = {
        candidate.word.token_indices: candidate for candidate in candidates
    }

    cases: list[dict[str, Any]] = []
    issues: list[CaseBuildIssue] = []
    used_target_spans: set[tuple[int, ...]] = set()
    for rank, item in enumerate(top, start=1):
        word = word_span_for_token(item.index, words)
        if word is None:
            issues.append(
                CaseBuildIssue(
                    "top_token_not_in_whole_word",
                    source_index,
                    row_id,
                    target_token_index=item.index,
                )
            )
            continue
        if word.token_indices in used_target_spans:
            continue
        used_target_spans.add(word.token_indices)
        highlight = candidate_by_span[word.token_indices]
        if set(word.token_indices).intersection(divergences):
            issues.append(
                CaseBuildIssue(
                    "highlight_overlaps_divergence",
                    source_index,
                    row_id,
                    target_token_index=item.index,
                )
            )
            continue
        if any(
            receiver_encoded.token_ids[index] != donor_encoded.token_ids[index]
            for index in word.token_indices
        ):
            issues.append(
                CaseBuildIssue(
                    "highlight_donor_receiver_token_mismatch",
                    source_index,
                    row_id,
                    target_token_index=item.index,
                )
            )
            continue
        if highlight.prefix_divergence_count <= 0:
            issues.append(
                CaseBuildIssue(
                    "highlight_has_no_prior_divergence",
                    source_index,
                    row_id,
                    target_token_index=item.index,
                )
            )
            continue

        category = _target_category(highlight, max_neighbor_distance)
        case_key = f"{dataset}|{source_index}|{word.token_indices[0]}"
        selected = select_matched_control(
            highlight,
            candidates,
            receiver_ids=receiver_encoded.token_ids,
            donor_ids=donor_encoded.token_ids,
            divergences=divergences,
            gold_indices=all_gold_indices,
            top_k_indices=top_indices,
            max_distance_gap=max_control_distance_gap,
            selection_seed=selection_seed,
            case_key=case_key,
        )
        control = selected.control
        if control is None:
            issues.append(
                CaseBuildIssue(
                    "no_strict_matched_control",
                    source_index,
                    row_id,
                    target_token_index=item.index,
                    detail={"control_rejections": selected.rejection_counts},
                )
            )
            continue

        occurrence = highlight.nearest_gold_occurrence
        receiver_gold = receiver_gold_spans[occurrence]
        donor_gold = donor_gold_spans[occurrence]
        receiver_gold_char = context_answer_spans[occurrence]
        donor_gold_char = donor_answer_spans[occurrence]
        source_example_id = (
            f"{dataset}::s{source_index}::{_safe_component(row_id)}"
        )
        case_id = (
            f"{dataset}__s{source_index}__{_safe_component(row_id)}"
            f"__h{word.token_indices[0]}"
        )
        case: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "case_id": case_id,
            "source_example_id": source_example_id,
            "category": category,
            "receiver_prompt": receiver_prompt,
            "donor_prompt": donor_prompt,
            "receiver_answer": receiver_answer,
            "donor_answer": donor_answer,
            "receiver_first_token_id": receiver_first_id,
            "donor_first_token_id": donor_first_id,
            "sites": {
                "gold": {
                    "donor_indices": list(donor_gold),
                    "receiver_indices": list(receiver_gold),
                    "donor_text": donor_answer,
                    "receiver_text": receiver_answer,
                    "char_span": list(receiver_gold_char),
                    "whole_word": True,
                    "prefix_divergence_count": sum(
                        index < min(receiver_gold) for index in divergences
                    ),
                    "lag_from_last_divergence": None,
                },
                "highlight": {
                    "donor_indices": list(word.token_indices),
                    "receiver_indices": list(word.token_indices),
                    "donor_text": word.text,
                    "receiver_text": word.text,
                    "char_span": list(word.char_span),
                    "whole_word": True,
                    "prefix_divergence_count": highlight.prefix_divergence_count,
                    "lag_from_last_divergence": highlight.lag_from_last_divergence,
                },
            },
            "controls": [
                {
                    "donor_indices": list(control.word.token_indices),
                    "receiver_indices": list(control.word.token_indices),
                    "donor_text": control.word.text,
                    "receiver_text": control.word.text,
                    "char_span": list(control.word.char_span),
                    "whole_word": True,
                    "prefix_divergence_count": control.prefix_divergence_count,
                    "lag_from_last_divergence": control.lag_from_last_divergence,
                }
            ],
            "tokenizer_name_or_path": str(tokenizer_name_or_path),
            "tokenizer_revision": tokenizer_revision,
            "add_special_tokens": add_special_tokens,
            "receiver_token_ids_sha256": token_ids_sha256(
                receiver_encoded.token_ids
            ),
            "donor_token_ids_sha256": token_ids_sha256(donor_encoded.token_ids),
            "divergent_indices": list(divergences),
            "annotation": {
                "status": "pending",
                "blind_to_patch_results": True,
                "category_label_source": "deterministic_heuristic_pending_manual_review",
                "semantic_category_review": "pending",
                "donor_fluency_review": "pending",
                "control_match_review": "pending",
                "highlight": {
                    "rank": rank,
                    "score": item.score,
                    "text": word.text,
                    "token_indices": list(word.token_indices),
                    "region": highlight.region,
                    "lexical_class": highlight.lexical_class,
                    "distance_to_gold": highlight.distance_to_gold,
                    "nearest_gold_occurrence": highlight.nearest_gold_occurrence,
                    "side_of_gold": highlight.side_of_gold,
                    "target_token_index": item.index,
                },
                "control": {
                    "control_id": "matched_control_0",
                    "text": control.word.text,
                    "token_indices": list(control.word.token_indices),
                    "region": control.region,
                    "lexical_class": control.lexical_class,
                    "distance_to_gold": control.distance_to_gold,
                    "nearest_gold_occurrence": control.nearest_gold_occurrence,
                    "side_of_gold": control.side_of_gold,
                    "signed_distance_gap": (
                        control.distance_to_gold - highlight.distance_to_gold
                    ),
                    "absolute_distance_gap": abs(
                        control.distance_to_gold - highlight.distance_to_gold
                    ),
                },
                "review_note": "Confirm category, POS/entity comparability, and donor fluency before approval.",
            },
            "provenance": {
                "protocol_version": CONFIRMATORY_PROTOCOL_VERSION,
                "dataset": dataset,
                "base_dataset": str(row.get("__base", "")),
                "base_dataset_display": str(row.get("__base_display", "")),
                "dataset_repo_id": str(row.get("__dataset_repo_id", "")),
                "dataset_revision_requested": str(
                    row.get("__dataset_revision_requested", "")
                ),
                "dataset_revision_effective": str(
                    row.get("__dataset_revision_effective", "")
                ),
                "dataset_source_filename": str(
                    row.get("__dataset_source_filename", "")
                ),
                "dataset_source_sha256": str(
                    row.get("__dataset_source_sha256", "")
                ),
                "instance": instance,
                "source_index": source_index,
                "row_id": row_id,
                "identity_mode": aligned.identity_mode,
                "model_id": model_id,
                "attribution_model_id": str(
                    attribution.get("model_id", model_id)
                ),
                "attribution_method": method,
                "behavior_artifact_name": behavior_artifact_name,
                "behavior_artifact_sha256": behavior_artifact_sha256,
                "attribution_artifact_name": attribution_artifact_name,
                "attribution_artifact_sha256": attribution_artifact_sha256,
                "model_revision_requested": str(
                    attribution_revision_requested or ""
                ),
                "model_revision_effective": str(
                    attribution_revision_effective or ""
                ),
                "builder_model_revision_requested": str(model_revision or ""),
                "behavior_model_revision_requested": str(
                    behavior_revision_requested or ""
                ),
                "behavior_model_revision_effective": str(
                    behavior_revision_effective or ""
                ),
                "tokenizer_revision_requested": str(
                    attribution_tokenizer_requested or ""
                ),
                "tokenizer_revision_effective": str(
                    attribution_tokenizer_effective or ""
                ),
                "builder_tokenizer_revision_requested": str(
                    tokenizer_revision or ""
                ),
                "builder_tokenizer_revision_effective": str(
                    tokenizer_revision_effective or ""
                ),
                "behavior_tokenizer_revision_requested": str(
                    behavior_tokenizer_requested or ""
                ),
                "behavior_tokenizer_revision_effective": str(
                    behavior_tokenizer_effective or ""
                ),
                "explanation": {
                    "schema_version": attribution.get("schema_version"),
                    "method": method,
                    "target": dict(target_metadata),
                    "target_rank": rank,
                    "target_score": item.score,
                },
                "top_k": top_k,
                "top_k_indices": [item.index for item in top],
                "top_k_attribution": top_k_attribution,
                "receiver_prompt_sha256": prompt_sha256(receiver_prompt),
                "donor_prompt_sha256": prompt_sha256(donor_prompt),
                "donor_construction": "replace_all_lexical_context_answer_occurrences_with_memory_answer",
                "replacement_count": replacement_count,
                "gold_occurrence": occurrence,
                "donor_gold_char_span": list(donor_gold_char),
                "control_rule": CONFIRMATORY_CONTROL_RULE,
                "max_neighbor_distance": max_neighbor_distance,
                "max_control_distance_gap": max_control_distance_gap,
                "selection_seed": selection_seed,
                "selection_is_effect_blind": True,
                "manual_review_required": True,
            },
        }
        # Validate the serialized contract at build time, before it is written.
        parse_case(case)
        cases.append(case)

    if not cases and not issues:
        issues.append(
            CaseBuildIssue("no_top_k_word_targets", source_index, row_id)
        )
    return CaseBuildResult(tuple(cases), tuple(issues))


def build_cases_from_aligned_records(
    aligned_records: Sequence[AlignedRecord],
    *,
    tokenizer: Any,
    tokenizer_name_or_path: str,
    tokenizer_revision: str | None,
    tokenizer_revision_effective: str | None = None,
    dataset: str,
    instance: str,
    method: str,
    model_id: str,
    model_revision: str | None = None,
    behavior_artifact_name: str = "",
    behavior_artifact_sha256: str = "",
    attribution_artifact_name: str = "",
    attribution_artifact_sha256: str = "",
    top_k: int = 5,
    max_neighbor_distance: int = 8,
    max_control_distance_gap: int = CONFIRMATORY_CONTROL_DISTANCE_CALIPER,
    selection_seed: int = 42,
    max_cases: int = 0,
) -> CaseBuildResult:
    cases: list[dict[str, Any]] = []
    issues: list[CaseBuildIssue] = []
    for aligned in sorted(aligned_records, key=lambda item: item.source_index):
        built = build_causal_highlight_cases(
            aligned=aligned,
            tokenizer=tokenizer,
            tokenizer_name_or_path=tokenizer_name_or_path,
            tokenizer_revision=tokenizer_revision,
            tokenizer_revision_effective=tokenizer_revision_effective,
            dataset=dataset,
            instance=instance,
            method=method,
            model_id=model_id,
            model_revision=model_revision,
            behavior_artifact_name=behavior_artifact_name,
            behavior_artifact_sha256=behavior_artifact_sha256,
            attribution_artifact_name=attribution_artifact_name,
            attribution_artifact_sha256=attribution_artifact_sha256,
            top_k=top_k,
            max_neighbor_distance=max_neighbor_distance,
            max_control_distance_gap=max_control_distance_gap,
            selection_seed=selection_seed,
        )
        issues.extend(built.issues)
        for case in built.cases:
            cases.append(case)
            if max_cases > 0 and len(cases) >= max_cases:
                return CaseBuildResult(tuple(cases), tuple(issues))
    return CaseBuildResult(tuple(cases), tuple(issues))
