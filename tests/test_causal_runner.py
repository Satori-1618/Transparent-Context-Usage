from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from causal_evaluation.run_patching import (
    _validity_gate_failures,
    main,
    select_layers,
)
from causal_evaluation.runner import aggregate_causal_rows, run_causal_patching
from causal_evaluation.runtime import LoadedModel
from causal_evaluation.schema import (
    CONFIRMATORY_CONTROL_RULE,
    CONFIRMATORY_PROTOCOL_VERSION,
    CausalHighlightCase,
    IndexedPatchSite,
    case_review_surface_sha256,
    case_to_dict,
    token_ids_sha256,
    validate_case,
)


RECEIVER_IDS = [1, 2, 3, 4, 5, 9, 10, 11]
DONOR_IDS = [1, 6, 3, 4, 5, 9, 10, 11]
MODEL_REVISION = "a" * 40
TOKENIZER_REVISION = "b" * 40
DATASET_REVISION = "c" * 40


class TinyTokenizer:
    is_fast = True
    name_or_path = "tiny-tokenizer"

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_tensors: str | None = None,
    ):
        del add_special_tokens
        if text == "receiver prompt":
            ids = RECEIVER_IDS
        elif text == "donor prompt":
            ids = DONOR_IDS
        elif text == " receiver":
            ids = [7]
        elif text == " donor":
            ids = [8]
        else:
            raise AssertionError(f"unexpected tokenizer input: {text!r}")
        if return_tensors == "pt":
            tensor = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}
        return {"input_ids": list(ids)}

    def decode(self, token_ids, *, clean_up_tokenization_spaces: bool = False) -> str:
        del clean_up_tokenization_spaces
        names = {1: "intro", 2: "receiver", 3: "control", 4: "highlight", 5: "end", 6: "donor"}
        return " ".join(names.get(int(token_id), str(int(token_id))) for token_id in token_ids)


class PrefixMixBlock(nn.Module):
    def forward(self, hidden: torch.Tensor):
        return (hidden + torch.cumsum(hidden, dim=1),)


class TinyTransformer(nn.Module):
    def __init__(self, n_blocks: int = 2) -> None:
        super().__init__()
        self.h = nn.ModuleList([PrefixMixBlock() for _ in range(n_blocks)])


class TinyCausalModel(nn.Module):
    def __init__(self, n_blocks: int = 2) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="gpt2")
        self.embedding = nn.Embedding(16, 2)
        self.transformer = TinyTransformer(n_blocks=n_blocks)
        self.lm_head = nn.Linear(2, 16, bias=False)
        with torch.no_grad():
            self.embedding.weight.zero_()
            self.embedding.weight[2] = torch.tensor([1.0, 0.0])
            self.embedding.weight[6] = torch.tensor([0.0, 1.0])
            self.lm_head.weight.zero_()
            self.lm_head.weight[7] = torch.tensor([1.0, 0.0])
            self.lm_head.weight[8] = torch.tensor([0.0, 1.0])

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ):
        del attention_mask, use_cache
        hidden = self.embedding(input_ids)
        for block in self.transformer.h:
            hidden = block(hidden)[0]
        logits = self.lm_head(hidden)
        if not return_dict:
            return (logits,)
        return SimpleNamespace(logits=logits)


def make_case(*, status: str = "approved") -> CausalHighlightCase:
    case = CausalHighlightCase(
        case_id="case-1",
        source_example_id="source-1",
        category="nearby_descriptor_entity",
        receiver_prompt="receiver prompt",
        donor_prompt="donor prompt",
        receiver_answer="receiver",
        donor_answer="donor",
        receiver_first_token_id=7,
        donor_first_token_id=8,
        sites={
            "gold": IndexedPatchSite(
                donor_indices=(1,),
                receiver_indices=(1,),
                donor_text="donor",
                receiver_text="receiver",
            ),
            "highlight": IndexedPatchSite(
                donor_indices=(3,),
                receiver_indices=(3,),
                donor_text="highlight",
                receiver_text="highlight",
                whole_word=True,
                prefix_divergence_count=1,
                lag_from_last_divergence=2,
            ),
        },
        controls=(
            IndexedPatchSite(
                donor_indices=(2,),
                receiver_indices=(2,),
                donor_text="control",
                receiver_text="control",
                whole_word=True,
                prefix_divergence_count=1,
                lag_from_last_divergence=1,
            ),
        ),
        tokenizer_name_or_path="tiny-model",
        tokenizer_revision=TOKENIZER_REVISION,
        add_special_tokens=True,
        receiver_token_ids_sha256=token_ids_sha256(RECEIVER_IDS),
        donor_token_ids_sha256=token_ids_sha256(DONOR_IDS),
        divergent_indices=(1,),
        annotation={
            "status": status,
            "blind_to_patch_results": True,
            "semantic_category_review": "pass" if status == "approved" else "pending",
            "donor_fluency_review": "pass" if status == "approved" else "pending",
            "control_match_review": "pass" if status == "approved" else "pending",
            "highlight": {
                "rank": 1,
                "score": 0.9,
                "target_token_index": 3,
                "token_indices": [3],
                "text": "highlight",
                "region": "context",
                "lexical_class": "alpha_content",
                "distance_to_gold": 2,
                "nearest_gold_occurrence": 0,
                "side_of_gold": "after",
            },
            "control": {
                "token_indices": [2],
                "text": "control",
                "region": "context",
                "lexical_class": "alpha_content",
                "distance_to_gold": 1,
                "nearest_gold_occurrence": 0,
                "side_of_gold": "after",
            },
        },
        provenance={
            "source": {"dataset": "tiny"},
            "protocol_version": CONFIRMATORY_PROTOCOL_VERSION,
            "dataset": "conflicting",
            "instance": "context",
            "source_index": 0,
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
            "top_k_indices": [3, 4, 5, 6, 7],
            "top_k_attribution": [
                {
                    "rank": rank,
                    "index": index,
                    "token": f"t{index}",
                    "score": score,
                }
                for rank, (index, score) in enumerate(
                    zip([3, 4, 5, 6, 7], [0.9, 0.8, 0.7, 0.6, 0.5]),
                    start=1,
                )
            ],
            "control_rule": CONFIRMATORY_CONTROL_RULE,
            "max_control_distance_gap": 2,
            "gold_occurrence": 0,
            "selection_is_effect_blind": True,
            "manual_review_required": True,
            "manual_review": {
                "reviewer": "Unit Reviewer",
                "reviewed_at_utc": "2026-07-14T00:00:00+00:00",
                "review_csv_sha256": "a" * 64,
                "blind_to_patch_results": True,
            },
        },
        metadata={},
    )
    if status == "approved":
        provenance = dict(case.provenance)
        manual_review = dict(provenance["manual_review"])
        manual_review["pending_case_sha256"] = "9" * 64
        manual_review["review_surface_sha256"] = case_review_surface_sha256(case)
        provenance["manual_review"] = manual_review
        case = replace(case, provenance=provenance)
    validate_case(case, donor_token_ids=DONOR_IDS, receiver_token_ids=RECEIVER_IDS)
    return case


def test_runner_executes_all_conditions_and_structural_null() -> None:
    result = run_causal_patching(
        model=TinyCausalModel(),
        tokenizer=TinyTokenizer(),
        cases=[make_case()],
        device=torch.device("cpu"),
        layers=[0, 1],
        run_id="tiny-run",
        require_behavior_flip=True,
        bootstrap_n=20,
        error_policy="raise",
    )

    assert not result.skips
    assert len(result.rows) == 8
    assert {row["intervention"] for row in result.rows} == {
        "gold",
        "highlight",
        "matched_control",
        "sham_highlight",
    }
    assert all(row["behavior_flip_pass"] for row in result.rows)
    assert all(
        row["effect"] == pytest.approx(0.0, abs=1e-7)
        for row in result.rows
        if row["intervention"] == "sham_highlight"
    )
    assert all(
        row["effect"] == pytest.approx(0.0, abs=1e-7)
        for row in result.rows
        if row["layer"] == 1
    )
    assert result.summary["structural_null_layer"] == 1
    assert result.summary["diagnostics"]["gold_anchor"][
        "fraction_cases_with_positive_nonfinal_layer"
    ] == 1.0
    assert result.summary["case_auc"][0]["auc"] == pytest.approx(0.0)


def test_runner_rolls_back_partial_case_after_late_intervention_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from causal_evaluation import runner as runner_module

    original = runner_module.forward_with_patched_block_output_span
    call_count = 0

    def fail_on_third_intervention(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 3:
            raise RuntimeError("injected late intervention failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(
        runner_module,
        "forward_with_patched_block_output_span",
        fail_on_third_intervention,
    )
    result = run_causal_patching(
        model=TinyCausalModel(),
        tokenizer=TinyTokenizer(),
        cases=[make_case()],
        device=torch.device("cpu"),
        layers=[0],
        require_behavior_flip=True,
        bootstrap_n=20,
        error_policy="warn_skip",
    )

    assert result.rows == []
    assert len(result.skips) == 1
    assert result.summary["n_cases_used"] == 0
    assert result.summary["n_rows"] == 0


def test_layer_selection_modes_and_validation() -> None:
    assert select_layers("all", n_layers=4) == [0, 1, 2, 3]
    assert select_layers("auto-six-plus-last", n_layers=32) == [0, 6, 12, 18, 24, 30, 31]
    assert select_layers("auto-six-plus-last", n_layers=2) == [0, 1]
    assert select_layers("0, 3,7", n_layers=8) == [0, 3, 7]
    with pytest.raises(ValueError, match="duplicates"):
        select_layers("0,0", n_layers=2)
    with pytest.raises(ValueError, match="out of range"):
        select_layers("2", n_layers=2)


def test_validity_gates_fail_non_null_or_weak_anchor_diagnostics() -> None:
    failures = _validity_gate_failures(
        {
            "layers": [0, 1, 2],
            "structural_null_layer": 2,
            "diagnostics": {
                "sham": {"max_abs_effect": 0.01},
                "structural_last_layer_null": {"max_abs_effect": 0.0},
                "gold_anchor": {
                    "fraction_cases_with_positive_nonfinal_layer": 0.5
                },
            }
        },
        null_tolerance=1e-5,
        min_gold_anchor_fraction=0.8,
    )
    assert len(failures) == 2
    assert any("sham" in failure for failure in failures)
    assert any("gold-anchor" in failure for failure in failures)


def test_validity_gate_requires_two_nonfinal_layers_for_every_model() -> None:
    failures = _validity_gate_failures(
        {
            "layers": [0, 1],
            "structural_null_layer": 1,
            "diagnostics": {
                "sham": {"max_abs_effect": 0.0},
                "structural_last_layer_null": {"max_abs_effect": 0.0},
                "gold_anchor": {
                    "fraction_cases_with_positive_nonfinal_layer": 1.0
                },
            },
        },
        null_tolerance=1e-5,
        min_gold_anchor_fraction=0.8,
    )

    assert any("at least two non-final" in failure for failure in failures)


def test_category_contrast_bootstrap_preserves_shared_source_pairing() -> None:
    rows = []
    for case_id, source_id, category, delta in (
        ("near-1", "source-1", "nearby_descriptor_entity", 10.0),
        ("generic-1", "source-1", "generic", 9.0),
        ("near-2", "source-2", "nearby_descriptor_entity", 20.0),
        ("generic-2", "source-2", "generic", 19.0),
    ):
        rows.extend(
            [
                {
                    "case_id": case_id,
                    "source_example_id": source_id,
                    "target_category": category,
                    "layer": 0,
                    "intervention": "highlight",
                    "effect": delta,
                },
                {
                    "case_id": case_id,
                    "source_example_id": source_id,
                    "target_category": category,
                    "layer": 0,
                    "intervention": "matched_control",
                    "effect": 0.0,
                },
            ]
        )
    summary = aggregate_causal_rows(
        rows,
        n_layers=3,
        bootstrap_n=200,
        bootstrap_seed=7,
        ci=0.95,
    )
    contrast = summary["category_contrasts"][0]
    assert contrast["mean"] == pytest.approx(1.0)
    assert contrast["ci_low"] == pytest.approx(1.0)
    assert contrast["ci_high"] == pytest.approx(1.0)
    assert contrast["n_unique_source_examples"] == 2


def _write_case(path: Path, case: CausalHighlightCase) -> None:
    path.write_text(json.dumps(case_to_dict(case), sort_keys=True) + "\n", encoding="utf-8")


def _loaded_tiny_model() -> LoadedModel:
    return LoadedModel(
        model=TinyCausalModel(n_blocks=3),
        tokenizer=TinyTokenizer(),
        device=torch.device("cpu"),
        dtype=torch.float32,
        architecture="gpt2",
        model_name_or_path="tiny-model",
        model_revision_requested=MODEL_REVISION,
        model_revision_effective=MODEL_REVISION,
        tokenizer_revision_requested=TOKENIZER_REVISION,
        tokenizer_revision_effective=TOKENIZER_REVISION,
    )


def test_cli_writes_hashed_atomic_artifact_set_without_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases_path = tmp_path / "cases.jsonl"
    _write_case(cases_path, make_case())
    output_dir = tmp_path / "results"

    def fake_load_model(*args, **kwargs):
        assert args == ("tiny-model",)
        assert kwargs["device"] == "cpu"
        assert kwargs["torch_dtype"] == "float32"
        return _loaded_tiny_model()

    monkeypatch.setattr("causal_evaluation.run_patching.load_model", fake_load_model)
    exit_code = main(
        [
            "--model",
            "tiny-model",
            "--revision",
            MODEL_REVISION,
            "--tokenizer-revision",
            TOKENIZER_REVISION,
            "--cases",
            str(cases_path),
            "--device",
            "cpu",
            "--torch-dtype",
            "float32",
            "--layers",
            "all",
            "--bootstrap-n",
            "20",
            "--run-id",
            "cli-tiny",
            "--output-dir",
            str(output_dir),
            "--no-progress",
        ]
    )

    assert exit_code == 0
    assert {path.name for path in output_dir.iterdir()} == {
        "patch_rows.csv",
        "summary.json",
        "skips.json",
        "run_manifest.json",
    }
    manifest = json.loads((output_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_status"] == "PASS"
    assert manifest["protocol_version"] == "causal_highlight_patch_v2"
    assert manifest["input_cases"]["review_gate"] == "approved_only"
    assert manifest["runtime"]["device_effective"] == "cpu"
    assert manifest["runtime"]["dtype_effective"] == "float32"
    assert manifest["runtime"]["layers"] == [0, 1, 2]
    assert manifest["model"]["revision_effective"] == MODEL_REVISION
    assert manifest["validity_gates"]["passed"] is True
    for name in ("patch_rows.csv", "summary.json", "skips.json"):
        payload = (output_dir / name).read_bytes()
        assert manifest["output_artifacts"][name]["sha256"] == hashlib.sha256(
            payload
        ).hexdigest()

    with (output_dir / "patch_rows.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12
    assert {row["git_commit"] for row in rows} != set()
    assert {row["cases_file_sha256"] for row in rows} == {
        hashlib.sha256(cases_path.read_bytes()).hexdigest()
    }
    assert {row["model_revision_effective"] for row in rows} == {MODEL_REVISION}
    assert {row["highlight_distance_to_gold"] for row in rows} == {"2"}
    assert {row["matched_control_distance_to_gold"] for row in rows} == {"1"}
    assert {row["control_signed_distance_gap"] for row in rows} == {"-1"}
    assert {row["declared_control_distance_caliper"] for row in rows} == {"2"}
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["control_matching"]["declared_distance_calipers"] == [2]


def test_cli_rejects_pending_cases_before_model_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pending = replace(make_case(), annotation={"status": "pending"})
    cases_path = tmp_path / "pending.jsonl"
    _write_case(cases_path, pending)

    def fail_if_loaded(*args, **kwargs):
        raise AssertionError("review gate must run before model loading")

    monkeypatch.setattr("causal_evaluation.run_patching.load_model", fail_if_loaded)
    with pytest.raises(SystemExit, match="manual review gate failed"):
        main(
            [
                "--model",
                "tiny-model",
                "--cases",
                str(cases_path),
                "--output-dir",
                str(tmp_path / "results"),
            ]
        )


def test_cli_rejects_accidental_model_mismatch_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_case = make_case()
    explanation = dict(base_case.provenance["explanation"])
    target = {
        **dict(explanation["target"]),
        "head_selection_model_id": "expected/model",
        "head_selection_loader_model_id": "expected/model",
    }
    case = replace(
        base_case,
        tokenizer_name_or_path="expected/model",
        provenance={
            **dict(base_case.provenance),
            "model_id": "expected/model",
            "attribution_model_id": "expected/model",
            "explanation": {**explanation, "target": target},
        },
    )
    provenance = dict(case.provenance)
    manual_review = dict(provenance["manual_review"])
    manual_review["review_surface_sha256"] = case_review_surface_sha256(case)
    provenance["manual_review"] = manual_review
    case = replace(case, provenance=provenance)
    cases_path = tmp_path / "cases.jsonl"
    _write_case(cases_path, case)

    def fail_if_loaded(*args, **kwargs):
        raise AssertionError("model identity gate must run before model loading")

    monkeypatch.setattr("causal_evaluation.run_patching.load_model", fail_if_loaded)
    with pytest.raises(SystemExit, match="case/model identity gate failed"):
        main(
            [
                "--model",
                "wrong/model",
                "--cases",
                str(cases_path),
                "--output-dir",
                str(tmp_path / "results"),
            ]
        )


def test_model_mismatch_override_requires_explicit_exploratory_mode(
    tmp_path: Path,
) -> None:
    cases_path = tmp_path / "cases.jsonl"
    _write_case(cases_path, make_case())

    with pytest.raises(SystemExit):
        main(
            [
                "--model",
                "tiny-model",
                "--cases",
                str(cases_path),
                "--allow-model-mismatch",
                "--output-dir",
                str(tmp_path / "results"),
            ]
        )


def test_disabling_behavior_flip_requires_explicit_exploratory_mode(
    tmp_path: Path,
) -> None:
    cases_path = tmp_path / "cases.jsonl"
    _write_case(cases_path, make_case())

    with pytest.raises(SystemExit):
        main(
            [
                "--model",
                "tiny-model",
                "--cases",
                str(cases_path),
                "--no-require-behavior-flip",
                "--output-dir",
                str(tmp_path / "results"),
            ]
        )


def test_confirmatory_validity_thresholds_cannot_be_weakened(
    tmp_path: Path,
) -> None:
    cases_path = tmp_path / "cases.jsonl"
    _write_case(cases_path, make_case())

    with pytest.raises(SystemExit):
        main(
            [
                "--model",
                "tiny-model",
                "--cases",
                str(cases_path),
                "--null-tolerance",
                "1000",
                "--min-gold-anchor-fraction",
                "0",
                "--output-dir",
                str(tmp_path / "results"),
            ]
        )


def test_exploratory_run_cannot_receive_pass_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases_path = tmp_path / "cases.jsonl"
    _write_case(cases_path, make_case())
    output_dir = tmp_path / "exploratory-results"
    monkeypatch.setattr(
        "causal_evaluation.run_patching.load_model",
        lambda *args, **kwargs: _loaded_tiny_model(),
    )

    assert main(
        [
            "--model",
            "tiny-model",
            "--revision",
            MODEL_REVISION,
            "--tokenizer-revision",
            TOKENIZER_REVISION,
            "--cases",
            str(cases_path),
            "--device",
            "cpu",
            "--layers",
            "all",
            "--bootstrap-n",
            "20",
            "--allow-pending-review",
            "--output-dir",
            str(output_dir),
            "--no-progress",
        ]
    ) == 0

    manifest = json.loads(
        (output_dir / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["run_status"] == "EXPLORATORY"
    assert manifest["evidence_tier"] == "exploratory"


def test_cli_rejects_incomplete_approved_review_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    incomplete = replace(
        make_case(),
        annotation={"status": "approved", "blind_to_patch_results": True},
    )
    cases_path = tmp_path / "incomplete-approved.jsonl"
    _write_case(cases_path, incomplete)

    def fail_if_loaded(*args, **kwargs):
        raise AssertionError("approved review contract must run before model loading")

    monkeypatch.setattr("causal_evaluation.run_patching.load_model", fail_if_loaded)
    with pytest.raises(SystemExit, match="approved review contract failed"):
        main(
            [
                "--model",
                "tiny-model",
                "--cases",
                str(cases_path),
                "--output-dir",
                str(tmp_path / "results"),
            ]
        )
