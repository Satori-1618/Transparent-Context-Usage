"""Versioned, auditable case schema for causal highlight evaluation.

SPDX-License-Identifier: MIT
Derived from AoM commit 1dc727d3b71420ea1af6ab1fb4dade90b8a1a749.
Copyright (c) 2026 Felix Borck.  Retain this notice with substantial copies.
"""

from __future__ import annotations

import hashlib
import json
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
