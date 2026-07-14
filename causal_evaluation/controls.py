"""Effect-blind matching of causal control sites.

SPDX-License-Identifier: MIT
Copyright (c) 2026 Felix Borck
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .token_alignment import WordSpan


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "her", "his", "in", "is", "it", "its", "of", "on",
    "or", "that", "the", "their", "this", "to", "was", "were", "who",
    "with",
}


def divergent_indices(
    receiver_ids: Sequence[int], donor_ids: Sequence[int]
) -> tuple[int, ...]:
    if len(receiver_ids) != len(donor_ids):
        raise ValueError("receiver and donor token sequences must have equal length")
    return tuple(
        index
        for index, (receiver, donor) in enumerate(zip(receiver_ids, donor_ids))
        if int(receiver) != int(donor)
    )


def causal_exposure(
    site_indices: Sequence[int], divergences: Sequence[int]
) -> tuple[int, int | None]:
    if not site_indices:
        raise ValueError("site_indices must be non-empty")
    start = min(int(index) for index in site_indices)
    prior = [int(index) for index in divergences if int(index) < start]
    return len(prior), (start - prior[-1] if prior else None)


def token_distance(
    left_indices: Sequence[int], right_indices: Sequence[int]
) -> int:
    if not left_indices or not right_indices:
        raise ValueError("token spans must be non-empty")
    return min(abs(int(left) - int(right)) for left in left_indices for right in right_indices)


def nearest_gold_distance(
    indices: Sequence[int], gold_spans: Sequence[Sequence[int]]
) -> tuple[int, int]:
    ranked = sorted(
        (
            (token_distance(indices, gold_span), occurrence)
            for occurrence, gold_span in enumerate(gold_spans)
        ),
        key=lambda value: (value[0], value[1]),
    )
    if not ranked:
        raise ValueError("gold_spans must be non-empty")
    return ranked[0]


def lexical_class(text: str) -> str:
    stripped = str(text).strip()
    normalized = "".join(char.lower() for char in stripped if char.isalnum())
    if not normalized:
        return "nonword"
    if normalized in STOPWORDS:
        return "stopword"
    if normalized.isalpha():
        return "alpha_content"
    if normalized.isdigit():
        return "numeric"
    if normalized.isalnum():
        return "alnum_content"
    return "other"


def is_content_class(value: str) -> bool:
    return value in {"alpha_content", "numeric", "alnum_content"}


@dataclass(frozen=True)
class WordCandidate:
    word: WordSpan
    region: str
    lexical_class: str
    distance_to_gold: int
    nearest_gold_occurrence: int
    side_of_gold: str
    prefix_divergence_count: int
    lag_from_last_divergence: int | None


@dataclass(frozen=True)
class ControlSelection:
    control: WordCandidate | None
    rejection_counts: dict[str, int]


def make_word_candidate(
    word: WordSpan,
    *,
    region: str,
    gold_spans: Sequence[Sequence[int]],
    divergences: Sequence[int],
) -> WordCandidate:
    distance, occurrence = nearest_gold_distance(word.token_indices, gold_spans)
    gold_span = gold_spans[occurrence]
    if max(word.token_indices) < min(gold_span):
        side = "before"
    elif min(word.token_indices) > max(gold_span):
        side = "after"
    else:
        side = "overlap"
    count, lag = causal_exposure(word.token_indices, divergences)
    return WordCandidate(
        word=word,
        region=region,
        lexical_class=lexical_class(word.text),
        distance_to_gold=distance,
        nearest_gold_occurrence=occurrence,
        side_of_gold=side,
        prefix_divergence_count=count,
        lag_from_last_divergence=lag,
    )


def _stable_tiebreak(seed: int, case_key: str, token_index: int) -> str:
    payload = f"{int(seed)}|{case_key}|{int(token_index)}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def select_matched_control(
    highlight: WordCandidate,
    candidates: Sequence[WordCandidate],
    *,
    receiver_ids: Sequence[int],
    donor_ids: Sequence[int],
    divergences: Sequence[int],
    gold_indices: set[int],
    top_k_indices: set[int],
    max_distance_gap: int,
    selection_seed: int,
    case_key: str,
) -> ControlSelection:
    """Select a control using only pre-intervention lexical/position features."""
    if max_distance_gap < 0:
        raise ValueError("max_distance_gap must be >= 0")
    rejection_counts: Counter[str] = Counter()
    eligible: list[WordCandidate] = []
    highlight_set = set(highlight.word.token_indices)
    divergence_set = set(int(index) for index in divergences)
    for candidate in candidates:
        indices = set(candidate.word.token_indices)
        reason = ""
        if indices == highlight_set or indices.intersection(highlight_set):
            reason = "highlight_overlap"
        elif indices.intersection(gold_indices):
            reason = "gold_overlap"
        elif indices.intersection(top_k_indices):
            reason = "top_k_overlap"
        elif indices.intersection(divergence_set):
            reason = "divergence_overlap"
        elif len(candidate.word.token_indices) != len(highlight.word.token_indices):
            reason = "token_width_mismatch"
        elif candidate.region != highlight.region:
            reason = "prompt_region_mismatch"
        elif candidate.lexical_class != highlight.lexical_class:
            reason = "lexical_class_mismatch"
        elif candidate.prefix_divergence_count != highlight.prefix_divergence_count:
            reason = "prefix_divergence_count_mismatch"
        elif candidate.prefix_divergence_count <= 0:
            reason = "no_prior_divergence"
        elif candidate.nearest_gold_occurrence != highlight.nearest_gold_occurrence:
            reason = "gold_occurrence_mismatch"
        elif candidate.side_of_gold != highlight.side_of_gold:
            reason = "gold_side_mismatch"
        elif abs(candidate.distance_to_gold - highlight.distance_to_gold) > max_distance_gap:
            reason = "control_distance_gap"
        elif any(
            int(receiver_ids[index]) != int(donor_ids[index])
            for index in candidate.word.token_indices
        ):
            reason = "donor_receiver_token_mismatch"
        if reason:
            rejection_counts[reason] += 1
            continue
        eligible.append(candidate)

    if not eligible:
        return ControlSelection(None, dict(sorted(rejection_counts.items())))

    highlight_lag = int(highlight.lag_from_last_divergence or 0)
    control = min(
        eligible,
        key=lambda candidate: (
            abs(candidate.distance_to_gold - highlight.distance_to_gold),
            abs(int(candidate.lag_from_last_divergence or 0) - highlight_lag),
            abs(
                (candidate.word.char_span[1] - candidate.word.char_span[0])
                - (highlight.word.char_span[1] - highlight.word.char_span[0])
            ),
            abs(candidate.word.token_indices[0] - highlight.word.token_indices[0]),
            _stable_tiebreak(
                selection_seed, case_key, candidate.word.token_indices[0]
            ),
            candidate.word.token_indices[0],
        ),
    )
    return ControlSelection(control, dict(sorted(rejection_counts.items())))
