from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pandas as pd
import pytest

from explanation_generation.run_explanations import build_prompt, mi_target_side
from mi_heads.generate_heads import _target_side
from mi_heads.legacy.context_vs_memory_head_identification_cli import (
    _atomic_write_frame,
    _build_prompt_and_targets,
    _output_frame,
    _parse_layer_filter,
)


def test_atomic_selector_write_preserves_previous_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "mi_score.csv"
    output.write_text("known-good\n", encoding="utf-8")
    frame = pd.DataFrame({"Context Head": ["L1H2"]})

    def fail_to_serialize(*args, **kwargs):
        raise RuntimeError("injected serialization failure")

    monkeypatch.setattr(frame, "to_csv", fail_to_serialize)
    with pytest.raises(RuntimeError, match="injected serialization failure"):
        _atomic_write_frame(frame, output)

    assert output.read_text(encoding="utf-8") == "known-good\n"
    assert list(tmp_path.glob(".mi_score.csv.*.tmp")) == []


@pytest.mark.parametrize(
    ("specification", "expected"),
    [
        ("", {0, 1, 2, 3}),
        ("2", {2}),
        ("1-2", {1, 2}),
        ("0,2-3", {0, 2, 3}),
    ],
)
def test_layer_filter_resolves_a_nonempty_frozen_search_space(
    specification: str,
    expected: set[int],
) -> None:
    assert _parse_layer_filter(specification, 4) == expected


@pytest.mark.parametrize(
    "specification",
    ["999", "-1", "2-1", ",", "1,,2", ",1", "1,"],
)
def test_layer_filter_rejects_invalid_or_malformed_specs(
    specification: str,
) -> None:
    with pytest.raises(ValueError):
        _parse_layer_filter(specification, 4)


@pytest.mark.parametrize(
    ("dataset", "instance", "expected"),
    [
        ("conflicting", "memory", "negative"),
        ("conflicting", "context", "positive"),
        ("irrelevant", "memory", "negative"),
        ("irrelevant", "irrel_ctx", "positive"),
        ("double_conflicting", "context1", "positive"),
        ("double_conflicting", "context2", "negative"),
        ("double_conflicting_swap", "context1", "positive"),
        ("double_conflicting_swap", "context2", "negative"),
        ("mixed", "orig_ctx", "positive"),
        ("mixed", "irrel_ctx", "negative"),
        ("irrelevant_swap", "orig_ctx", "positive"),
        ("irrelevant_swap", "irrel_ctx", "negative"),
    ],
)
def test_target_side_is_explicit_for_every_dataset_instance(
    dataset: str,
    instance: str,
    expected: str,
) -> None:
    assert _target_side(dataset, instance) == expected
    assert mi_target_side(dataset, instance) == expected


def test_target_side_rejects_unknown_instances() -> None:
    with pytest.raises(ValueError, match="unsupported MI target orientation"):
        _target_side("conflicting", "typo")
    with pytest.raises(ValueError, match="unsupported MI target orientation"):
        mi_target_side("conflicting", "typo")


@pytest.mark.parametrize(
    "dataset",
    [
        "conflicting",
        "irrelevant",
        "double_conflicting",
        "double_conflicting_swap",
        "mixed",
        "irrelevant_swap",
    ],
)
def test_selector_prompt_exactly_matches_explanation_prompt(dataset: str) -> None:
    row = pd.Series(
        {
            "Question": "Which answer?",
            "Context": "Context text.",
            "Context Answer": "context-answer",
            "Memory Answer": "memory-answer",
            "Irrelevant Context": "Irrelevant text.",
            "Irrelevant Context Answer": "irrelevant-answer",
            "Context 1": "First context.",
            "Context 1 Answer": "first-answer",
            "Context 2": "Second context.",
            "Context 2 Answer": "second-answer",
            "Original Context": "Original context.",
            "Original Context Answer": "original-answer",
        }
    )

    selector_prompt, _, _ = _build_prompt_and_targets(row, dataset)

    assert selector_prompt == build_prompt(dataset, row)


def test_selector_output_freezes_target_side_layers_and_tokenization() -> None:
    args = Namespace(
        model="example/model",
        revision="a" * 40,
        tokenizer_revision="b" * 40,
        model_revision_effective="a" * 40,
        tokenizer_revision_effective="b" * 40,
        target_side="positive",
        input_sha256="c" * 64,
        input_row_count=1,
    )
    frame = _output_frame(
        ["L2H3"],
        [7],
        [8],
        [0],
        ["d" * 64],
        "Context Head",
        args,
        {0, 2},
    )

    assert frame.loc[0, "Head Selection Target Side"] == "positive"
    assert frame.loc[0, "Head Selection Layers"] == "0,2"
    assert bool(frame.loc[0, "Head Selection Prompt Add Special Tokens"]) is True
    assert bool(frame.loc[0, "Head Selection Candidate Add Special Tokens"]) is False
    assert bool(frame.loc[0, "Head Selection Candidate Leading Space"]) is True
