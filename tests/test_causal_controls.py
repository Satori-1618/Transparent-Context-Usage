from __future__ import annotations

import re

from causal_evaluation.case_builder import (
    build_causal_highlight_cases,
    find_all_case_insensitive,
    replace_all_case_insensitive,
)
from causal_evaluation.controls import (
    causal_exposure,
    divergent_indices,
    make_word_candidate,
    select_matched_control,
)
from causal_evaluation.schema import parse_case
from causal_evaluation.token_alignment import (
    TokenAlignmentError,
    WordSpan,
    encode_prompt,
    verify_attribution_tokens,
    word_token_spans,
)
from causal_evaluation.upstream_io import AlignedRecord, build_prompt


class WordTokenizer:
    """Small offset-aware tokenizer; no network or model dependency."""

    def __init__(self) -> None:
        self.name_or_path = "test-word-tokenizer"
        self.is_fast = True
        self._token_to_id = {"<bos>": 0}
        self._id_to_token = {0: "<bos>"}

    def _id(self, token: str) -> int:
        if token not in self._token_to_id:
            index = len(self._token_to_id)
            self._token_to_id[token] = index
            self._id_to_token[index] = token
        return self._token_to_id[token]

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
        **_kwargs,
    ):
        matches = list(re.finditer(r"\w+(?:[-']\w+)*|[^\w\s]", text))
        tokens = [match.group(0) for match in matches]
        ids = [self._id(token) for token in tokens]
        offsets = [(match.start(), match.end()) for match in matches]
        if add_special_tokens:
            ids.insert(0, 0)
            offsets.insert(0, (0, 0))
        result = {"input_ids": ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, int):
            return self._id_to_token[ids]
        return [self._id_to_token[int(index)] for index in ids]


def test_word_boundary_replacement_does_not_edit_substrings() -> None:
    changed, count = replace_all_case_insensitive(
        "An ant met a grant writer and another ant.", "ant", "bee"
    )

    assert changed == "An bee met a grant writer and another bee."
    assert count == 2
    assert find_all_case_insensitive("grant ant", "ant") == ((6, 9),)


def test_causal_exposure_counts_only_prior_donor_divergences() -> None:
    assert divergent_indices([1, 2, 3, 4], [1, 9, 3, 8]) == (1, 3)
    assert causal_exposure((3,), (1, 3)) == (1, 2)
    assert causal_exposure((4,), (1, 3)) == (2, 1)
    assert causal_exposure((1,), (1, 3)) == (0, None)


def test_control_matches_equal_exposure_width_region_and_lexical_class() -> None:
    receiver_ids = [0, 10, 20, 30, 40, 50, 60]
    donor_ids = [0, 11, 20, 30, 40, 50, 60]
    divergences = (1,)
    gold_spans = ((1,),)
    highlight = make_word_candidate(
        WordSpan("bright", (10, 16), (4,)),
        region="context",
        gold_spans=gold_spans,
        divergences=divergences,
    )
    good = make_word_candidate(
        WordSpan("nearby", (17, 23), (5,)),
        region="context",
        gold_spans=gold_spans,
        divergences=divergences,
    )
    before_edit = make_word_candidate(
        WordSpan("earlier", (0, 7), (0,)),
        region="context",
        gold_spans=gold_spans,
        divergences=divergences,
    )

    selected = select_matched_control(
        highlight,
        [before_edit, highlight, good],
        receiver_ids=receiver_ids,
        donor_ids=donor_ids,
        divergences=divergences,
        gold_indices={1},
        top_k_indices={4},
        max_distance_gap=2,
        selection_seed=42,
        case_key="case",
    )

    assert selected.control == good
    assert selected.control.prefix_divergence_count == highlight.prefix_divergence_count == 1


def test_exact_opposite_side_control_is_rejected() -> None:
    receiver_ids = list(range(12))
    donor_ids = list(receiver_ids)
    donor_ids[1] = 99
    divergences = (1,)
    gold_spans = ((7,),)
    highlight = make_word_candidate(
        WordSpan("highlight", (10, 19), (4,)),
        region="context",
        gold_spans=gold_spans,
        divergences=divergences,
    )
    exact = make_word_candidate(
        WordSpan("control", (20, 27), (10,)),
        region="context",
        gold_spans=gold_spans,
        divergences=divergences,
    )
    selected = select_matched_control(
        highlight,
        [highlight, exact],
        receiver_ids=receiver_ids,
        donor_ids=donor_ids,
        divergences=divergences,
        gold_indices={7},
        top_k_indices={4},
        max_distance_gap=0,
        selection_seed=42,
        case_key="exact",
    )

    assert selected.control is None
    assert selected.rejection_counts["gold_side_mismatch"] == 1


def test_control_rejects_equal_distance_to_a_different_gold_occurrence() -> None:
    receiver_ids = list(range(12))
    donor_ids = list(receiver_ids)
    donor_ids[1] = 99
    divergences = (1,)
    gold_spans = ((1,), (7,))
    highlight = make_word_candidate(
        WordSpan("highlight", (10, 19), (3,)),
        region="context",
        gold_spans=gold_spans,
        divergences=divergences,
    )
    opposite_occurrence = make_word_candidate(
        WordSpan("control", (20, 27), (9,)),
        region="context",
        gold_spans=gold_spans,
        divergences=divergences,
    )

    selected = select_matched_control(
        highlight,
        [highlight, opposite_occurrence],
        receiver_ids=receiver_ids,
        donor_ids=donor_ids,
        divergences=divergences,
        gold_indices={1, 7},
        top_k_indices={3},
        max_distance_gap=0,
        selection_seed=42,
        case_key="same-occurrence",
    )

    assert selected.control is None
    assert selected.rejection_counts["gold_occurrence_mismatch"] == 1


def _fixture() -> tuple[WordTokenizer, dict[str, str], dict[str, object]]:
    tokenizer = WordTokenizer()
    row = {
        "row_id": "capital-1",
        "Context": "Paris is a beautiful capital beside France.",
        "Question": "Which city?",
        "Context Answer": "Paris",
        "Memory Answer": "London",
        "Predicted Answer": "Paris",
    }
    prompt = build_prompt("conflicting", row)
    encoded = encode_prompt(tokenizer, prompt, add_special_tokens=True)
    index = encoded.tokens.index("beautiful")
    attribution = {
        "source_index": 0,
        "row_id": "capital-1",
        "prompt": prompt,
        "generated_answer": "Paris",
        "tokenization": {"add_special_tokens": True},
        "token_attributions": [
            {"idx": index, "token": encoded.tokens[index], "score": 1.0}
        ],
    }
    return tokenizer, row, attribution


def test_builder_emits_pending_whole_word_exposure_matched_case() -> None:
    tokenizer, row, attribution = _fixture()
    aligned = AlignedRecord(0, row, attribution, "source_index_v2")

    result = build_causal_highlight_cases(
        aligned=aligned,
        tokenizer=tokenizer,
        tokenizer_name_or_path=tokenizer.name_or_path,
        tokenizer_revision=None,
        dataset="conflicting",
        instance="context",
        method="attn",
        model_id="test/model",
        top_k=1,
        max_neighbor_distance=8,
        max_control_distance_gap=2,
        selection_seed=42,
    )

    assert len(result.cases) == 1
    case = result.cases[0]
    parsed = parse_case(case)
    assert parsed.category == "nearby_descriptor_entity"
    assert parsed.annotation["status"] == "pending"
    assert parsed.annotation["blind_to_patch_results"] is True
    assert parsed.sites["highlight"].whole_word is True
    assert parsed.controls[0].whole_word is True
    assert (
        parsed.sites["highlight"].prefix_divergence_count
        == parsed.controls[0].prefix_divergence_count
        > 0
    )
    assert set(parsed.sites["highlight"].receiver_indices).isdisjoint(
        parsed.divergent_indices
    )


def test_builder_assigns_generic_and_question_focus_before_manual_review() -> None:
    tokenizer, row, attribution = _fixture()
    encoded = encode_prompt(tokenizer, attribution["prompt"], add_special_tokens=True)
    observed = {}
    for token, expected_category in (("is", "generic"), ("Which", "question_focus")):
        index = encoded.tokens.index(token)
        attribution_for_token = dict(
            attribution,
            token_attributions=[
                {"idx": index, "token": token, "score": 1.0}
            ],
        )
        result = build_causal_highlight_cases(
            aligned=AlignedRecord(0, row, attribution_for_token, "source_index_v2"),
            tokenizer=tokenizer,
            tokenizer_name_or_path=tokenizer.name_or_path,
            tokenizer_revision=None,
            dataset="conflicting",
            instance="context",
            method="attn",
            model_id="test/model",
            top_k=1,
            # This fixture isolates category assignment; exact-distance
            # control behavior is tested separately above.
            max_control_distance_gap=2,
        )
        assert len(result.cases) == 1
        observed[token] = result.cases[0]["category"]
        assert result.cases[0]["annotation"]["status"] == "pending"

    assert observed == {"is": "generic", "Which": "question_focus"}


def test_builder_rejects_donor_with_different_prompt_token_length() -> None:
    tokenizer, row, attribution = _fixture()
    row = dict(row, **{"Memory Answer": "New London"})

    result = build_causal_highlight_cases(
        aligned=AlignedRecord(0, row, attribution, "source_index_v2"),
        tokenizer=tokenizer,
        tokenizer_name_or_path=tokenizer.name_or_path,
        tokenizer_revision=None,
        dataset="conflicting",
        instance="context",
        method="attn",
        model_id="test/model",
        top_k=1,
    )

    assert not result.cases
    assert result.issue_counts == {"prompt_token_length_mismatch": 1}


def test_exact_saved_attribution_token_is_required() -> None:
    tokenizer, row, attribution = _fixture()
    attribution["token_attributions"][0]["token"] = "wrong"
    encoded = encode_prompt(tokenizer, attribution["prompt"], add_special_tokens=True)

    try:
        verify_attribution_tokens(attribution, encoded)
    except TokenAlignmentError as error:
        assert error.reason == "attribution_token_mismatch"
    else:
        raise AssertionError("token mismatch should fail exact verification")


def test_rq3_gate_rejects_top_k_gold_overlap() -> None:
    tokenizer, row, attribution = _fixture()
    encoded = encode_prompt(tokenizer, attribution["prompt"], add_special_tokens=True)
    gold_index = encoded.tokens.index("Paris")
    attribution["token_attributions"] = [
        {"idx": gold_index, "token": "Paris", "score": 1.0}
    ]
    aligned = AlignedRecord(0, row, attribution, "source_index_v2")

    result = build_causal_highlight_cases(
        aligned=aligned,
        tokenizer=tokenizer,
        tokenizer_name_or_path=tokenizer.name_or_path,
        tokenizer_revision=None,
        dataset="conflicting",
        instance="context",
        method="attn",
        model_id="test/model",
        top_k=1,
    )

    assert not result.cases
    assert result.issue_counts == {"not_rq3_top_k_gold_failure": 1}


def test_word_spans_are_complete_not_arbitrary_subtokens() -> None:
    tokenizer = WordTokenizer()
    encoded = encode_prompt(tokenizer, "alpha beta", add_special_tokens=True)

    spans = word_token_spans("alpha beta", encoded)

    assert [(span.text, span.token_indices) for span in spans] == [
        ("alpha", (1,)),
        ("beta", (2,)),
    ]
