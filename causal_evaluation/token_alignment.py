"""Tokenizer-exact span and attribution alignment helpers.

SPDX-License-Identifier: MIT
Whole-word span logic is adapted from AoM commit
1dc727d3b71420ea1af6ab1fb4dade90b8a1a749.
Copyright (c) 2026 Felix Borck.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


WORD_RE = re.compile(r"\b[\w]+(?:[-'][\w]+)*\b", flags=re.UNICODE)


class TokenAlignmentError(ValueError):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class EncodedPrompt:
    token_ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class WordSpan:
    text: str
    char_span: tuple[int, int]
    token_indices: tuple[int, ...]


@dataclass(frozen=True)
class TokenAttribution:
    index: int
    token: str
    score: float


def _flat_values(value: Any) -> list[Any]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if not isinstance(value, list):
        raise TokenAlignmentError("unexpected_tokenizer_output", repr(type(value)))
    return value


def encode_prompt(tokenizer: Any, prompt: str, *, add_special_tokens: bool) -> EncodedPrompt:
    try:
        encoded = tokenizer(
            prompt,
            add_special_tokens=add_special_tokens,
            return_offsets_mapping=True,
        )
    except (NotImplementedError, TypeError, ValueError) as exc:
        raise TokenAlignmentError(
            "offset_mapping_unavailable", "a fast tokenizer with character offsets is required"
        ) from exc
    if "input_ids" not in encoded or "offset_mapping" not in encoded:
        raise TokenAlignmentError(
            "offset_mapping_unavailable", "tokenizer did not return input_ids and offsets"
        )
    token_ids = tuple(int(value) for value in _flat_values(encoded["input_ids"]))
    raw_offsets = _flat_values(encoded["offset_mapping"])
    try:
        offsets = tuple((int(pair[0]), int(pair[1])) for pair in raw_offsets)
    except (TypeError, ValueError, IndexError) as exc:
        raise TokenAlignmentError("invalid_offset_mapping") from exc
    if len(token_ids) != len(offsets):
        raise TokenAlignmentError(
            "token_offset_length_mismatch", f"tokens={len(token_ids)}, offsets={len(offsets)}"
        )
    converted = tokenizer.convert_ids_to_tokens(list(token_ids))
    if isinstance(converted, str):
        converted = [converted]
    tokens = tuple(str(token) for token in converted)
    if len(tokens) != len(token_ids):
        raise TokenAlignmentError("converted_token_length_mismatch")
    return EncodedPrompt(token_ids, offsets, tokens)


def attribution_add_special_tokens(record: Mapping[str, Any]) -> bool:
    tokenization = record.get("tokenization")
    if tokenization is None:
        # Legacy upstream used tokenizer(prompt) and therefore tokenizer default
        # special-token behavior (True for the supported model families).
        return True
    if not isinstance(tokenization, Mapping):
        raise TokenAlignmentError("invalid_tokenization_metadata")
    value = tokenization.get("add_special_tokens")
    if not isinstance(value, bool):
        raise TokenAlignmentError("missing_add_special_tokens_metadata")
    return value


def verify_attribution_tokens(
    record: Mapping[str, Any], encoded: EncodedPrompt
) -> tuple[TokenAttribution, ...]:
    raw = record.get("token_attributions")
    if not isinstance(raw, list) or not raw:
        raise TokenAlignmentError("missing_token_attributions")
    parsed: list[TokenAttribution] = []
    seen: set[int] = set()
    for position, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise TokenAlignmentError("invalid_attribution_record", f"position={position}")
        try:
            index = int(item.get("idx", item.get("index")))
            score = float(item["score"])
        except (KeyError, TypeError, ValueError) as exc:
            raise TokenAlignmentError(
                "invalid_attribution_record", f"position={position}"
            ) from exc
        if index in seen:
            raise TokenAlignmentError("duplicate_attribution_index", str(index))
        seen.add(index)
        if index < 0 or index >= len(encoded.token_ids):
            raise TokenAlignmentError("attribution_index_out_of_range", str(index))
        if not math.isfinite(score):
            raise TokenAlignmentError("non_finite_attribution_score", str(index))
        if "token" not in item:
            raise TokenAlignmentError("attribution_token_missing", str(index))
        token = str(item["token"])
        if token != encoded.tokens[index]:
            raise TokenAlignmentError(
                "attribution_token_mismatch",
                f"index={index}, saved={token!r}, tokenizer={encoded.tokens[index]!r}",
            )
        parsed.append(TokenAttribution(index, token, score))
    parsed.sort(key=lambda item: (-item.score, item.index))
    return tuple(parsed)


def word_token_spans(text: str, encoded: EncodedPrompt) -> tuple[WordSpan, ...]:
    words: list[WordSpan] = []
    occupied: set[int] = set()
    for match in WORD_RE.finditer(text):
        indices = tuple(
            index
            for index, (start, end) in enumerate(encoded.offsets)
            if end > start and start < match.end() and end > match.start()
        )
        if not indices:
            continue
        if indices != tuple(range(indices[0], indices[-1] + 1)):
            raise TokenAlignmentError(
                "noncontiguous_word_token_span", f"word={match.group(0)!r}"
            )
        if occupied.intersection(indices):
            raise TokenAlignmentError(
                "token_overlaps_multiple_words", f"word={match.group(0)!r}"
            )
        occupied.update(indices)
        words.append(
            WordSpan(match.group(0), (match.start(), match.end()), indices)
        )
    return tuple(words)


def word_span_for_token(
    token_index: int, word_spans: Sequence[WordSpan]
) -> WordSpan | None:
    for word in word_spans:
        if int(token_index) in word.token_indices:
            return word
    return None


def token_spans_for_char_spans(
    encoded: EncodedPrompt, char_spans: Sequence[tuple[int, int]]
) -> tuple[tuple[int, ...], ...]:
    result: list[tuple[int, ...]] = []
    for char_start, char_end in char_spans:
        indices = tuple(
            index
            for index, (start, end) in enumerate(encoded.offsets)
            if end > start and start < char_end and end > char_start
        )
        if not indices:
            raise TokenAlignmentError(
                "character_span_has_no_tokens", f"span={(char_start, char_end)}"
            )
        if indices != tuple(range(indices[0], indices[-1] + 1)):
            raise TokenAlignmentError(
                "noncontiguous_character_token_span", f"span={(char_start, char_end)}"
            )
        result.append(indices)
    return tuple(result)


def first_token_id(tokenizer: Any, answer: str) -> int:
    continuation = f" {str(answer).strip()}"
    if not continuation.strip():
        raise TokenAlignmentError("empty_candidate_continuation")
    encoded = tokenizer(continuation, add_special_tokens=False)
    ids = _flat_values(encoded.get("input_ids"))
    if not ids:
        raise TokenAlignmentError("empty_candidate_continuation")
    return int(ids[0])
