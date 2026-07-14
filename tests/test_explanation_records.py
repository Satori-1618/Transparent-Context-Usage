import hashlib
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from data_prep import prepare_behavior_splits
from explanation_generation import run_explanations


def _row(index: int, *, context: str | None = None, answer: str | None = None):
    return {
        "row_id": f"row-{index}",
        "Context": context or f"Context {index}",
        "Question": f"Question {index}?",
        "Predicted Answer": answer or f"Answer {index}",
    }


def _record(source_index: int, row_dict: dict):
    row = pd.Series(row_dict)
    prompt = run_explanations.build_prompt("conflicting", row)
    return run_explanations.build_explanation_record(
        source_index=source_index,
        row=row,
        dataset="conflicting",
        instance="context",
        model_id="example/model",
        method="attn",
        prompt=prompt,
        tokens=["Context", "answer"],
        scores=[0.25, 0.75],
        target_metadata={
            "objective": "first_generated_token",
            "generation_step": 0,
            "query_position": "last_prompt_token",
        },
        model_revision_requested="model-revision",
        model_revision_effective="model-commit",
        tokenizer_name_or_path="example/model",
        tokenizer_revision_requested="tokenizer-revision",
        tokenizer_revision_effective="tokenizer-commit",
    )


def test_record_preserves_spaced_columns_and_writes_stable_identity():
    row_dict = _row(7, answer="New York")
    record = _record(7, row_dict)
    prompt = "Context 7 Q: Question 7? A:"

    assert record["schema_version"] == 3
    assert record["source_index"] == 7
    assert record["row_id"] == "row-7"
    assert record["dataset"] == "conflicting"
    assert record["instance"] == "context"
    assert record["model_id"] == "example/model"
    assert record["method"] == "attn"
    assert record["prompt"] == prompt
    assert record["prompt_sha256"] == hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    assert record["generated_answer"] == "New York"
    assert record["generated_token"] == "New York"
    assert record["model_revision_effective"] == "model-commit"
    assert record["tokenization"] == {
        "add_special_tokens": True,
        "tokenizer_name_or_path": "example/model",
        "revision_requested": "tokenizer-revision",
        "revision_effective": "tokenizer-commit",
    }
    assert record["target"]["generation_step"] == 0
    assert [item["token"] for item in record["token_attributions"]] == ["answer", "Context"]


def test_resume_uses_source_indices_instead_of_result_count():
    rows = [_row(0), _row(1), _row(2)]
    existing = [_record(0, rows[0]), _record(2, rows[2])]

    completed = run_explanations.completed_source_indices(
        existing,
        "conflicting",
        rows,
    )

    assert completed == {0, 2}
    assert [index for index in range(len(rows)) if index not in completed] == [1]


def test_resume_supports_unambiguous_legacy_records():
    rows = [_row(0), _row(1), _row(2)]
    row = pd.Series(rows[2])
    legacy = {
        "prompt": run_explanations.build_prompt("conflicting", row),
        "generated_token": rows[2]["Predicted Answer"],
        "token_attributions": [],
    }

    assert run_explanations.completed_source_indices(
        [legacy],
        "conflicting",
        rows,
    ) == {2}


def test_resume_rejects_ambiguous_legacy_source_index():
    duplicate = _row(0, context="Same context", answer="Same answer")
    duplicate["Question"] = "Same question?"
    rows = [duplicate, {**duplicate, "row_id": "row-1"}]
    row = pd.Series(duplicate)
    legacy = {
        "prompt": run_explanations.build_prompt("conflicting", row),
        "generated_token": "Same answer",
        "token_attributions": [],
    }

    with pytest.raises(ValueError, match="Ambiguous legacy explanation record"):
        run_explanations.completed_source_indices(
            [legacy],
            "conflicting",
            rows,
        )


def test_resume_rejects_misaligned_versioned_record():
    rows = [_row(0), _row(1)]
    existing = _record(1, rows[1])
    existing["prompt"] = "wrong prompt"

    with pytest.raises(ValueError, match="Prompt mismatch"):
        run_explanations.completed_source_indices(
            [existing],
            "conflicting",
            rows,
        )


def test_explanation_device_selection_respects_explicit_cpu(monkeypatch):
    monkeypatch.setattr(run_explanations.torch.cuda, "device_count", lambda: 2)

    assert run_explanations.resolve_devices("cpu") == ["cpu"]
    assert run_explanations.resolve_devices("cuda") == ["cuda:0", "cuda:1"]


def test_explanation_auto_selects_mps_after_cuda(monkeypatch):
    monkeypatch.setattr(run_explanations.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(run_explanations, "_mps_available", lambda: True)

    assert run_explanations.resolve_devices("auto") == ["mps"]


def test_model_pool_loads_only_on_resolved_requested_devices(monkeypatch):
    loaded = []

    class FakeModel:
        config = SimpleNamespace()

        def to(self, device):
            loaded.append(device)
            return self

        def eval(self):
            return self

    monkeypatch.setattr(
        run_explanations.AutoModelForCausalLM,
        "from_pretrained",
        lambda *args, **kwargs: FakeModel(),
    )

    models, attrs = run_explanations.init_gpu_pool(
        "example/model",
        tokenizer=object(),
        method="attn",
        devices=["cpu"],
    )

    assert loaded == ["cpu"]
    assert list(models) == ["cpu"]
    assert attrs == {"cpu": None}


def test_first_token_attention_uses_last_prompt_query() -> None:
    layer = torch.zeros((1, 1, 3, 3), dtype=torch.float32)
    layer[0, 0, 0] = torch.tensor([100.0, 0.0, 0.0])
    layer[0, 0, -1] = torch.tensor([1.0, 2.0, 7.0])

    scores = run_explanations._normalised_head_attention(
        (layer,), layer_idx=0, head_idx=0, src_len=3
    )

    assert scores.tolist() == pytest.approx([0.1, 0.2, 0.7])


def test_qwen2_attn_eq9_head_decomposition_and_first_token_target() -> None:
    torch.manual_seed(3)
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    config._attn_implementation = "eager"
    model = Qwen2ForCausalLM(config).eval()
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    scores, metadata = run_explanations._attrib_attn_from_encoded(
        model,
        input_ids,
        torch.ones_like(input_ids),
    )

    assert len(scores) == input_ids.size(1)
    assert sum(scores) == pytest.approx(1.0, abs=1e-6)
    assert metadata["head_selection"] == "qwen2_direct_logit_eq9"
    assert metadata["head_reconstruction_max_abs_error"] < 1e-5
    assert 0 <= metadata["selected_head"] < config.num_attention_heads


def test_resume_refuses_stale_last_step_explanation_schema() -> None:
    stale = _record(0, _row(0))
    stale["schema_version"] = 2
    with pytest.raises(RuntimeError, match="stale schema/target"):
        run_explanations.validate_existing_explanation_run(
            [stale],
            model_id="example/model",
            method="attn",
            model_revision_requested="model-revision",
            tokenizer_revision_requested="tokenizer-revision",
        )


def test_mi_head_metadata_is_pinned_and_row_targeted(tmp_path) -> None:
    model_revision = "a" * 40
    tokenizer_revision = "b" * 40
    selector_prompt = "selector prompt"
    frame = pd.DataFrame(
        {
            "Context Head": ["L1H2"],
            "Head Selection Schema Version": [1],
            "Head Selection Objective": [
                "first_candidate_token_logit_difference"
            ],
            "Head Selection Model ID": ["example/model"],
            "Head Selection Loader Model ID": ["example/model"],
            "Head Selection Model Revision Requested": [model_revision],
            "Head Selection Model Revision Effective": [model_revision],
            "Head Selection Tokenizer Revision Requested": [tokenizer_revision],
            "Head Selection Tokenizer Revision Effective": [tokenizer_revision],
            "Head Selection Target Side": ["positive"],
            "Head Selection Layers": ["1,2"],
            "Head Selection Prompt Add Special Tokens": [True],
            "Head Selection Candidate Add Special Tokens": [False],
            "Head Selection Candidate Leading Space": [True],
            "Head Selection Input SHA256": ["c" * 64],
            "Head Selection Input Row Count": [1],
            "Head Selection Source Index": [0],
            "Head Selection Prompt SHA256": [
                hashlib.sha256(selector_prompt.encode("utf-8")).hexdigest()
            ],
            "Head Selection Target Token ID": [7],
            "Head Selection Alternative Token ID": [8],
        }
    )
    head_path = tmp_path / "mi_score.csv"
    frame.to_csv(head_path, index=False)
    metadata = run_explanations.mi_head_selection_metadata(
        frame,
        source_path=head_path,
    )
    run_explanations.validate_mi_head_selection_metadata(
        metadata,
        model_id="example/model",
        model_revision_requested=model_revision,
        tokenizer_revision_requested=tokenizer_revision,
        target_side="positive",
    )
    row_metadata = run_explanations.mi_head_row_metadata(
        frame,
        metadata,
        frame["Context Head"].tolist(),
        expected_prompts=[selector_prompt],
    )

    assert row_metadata[0]["head_selection_target_token_id"] == 7
    assert row_metadata[0]["head_selection_alternative_token_id"] == 8
    with pytest.raises(RuntimeError, match="provenance mismatch"):
        run_explanations.validate_mi_head_selection_metadata(
            metadata,
            model_id="example/model",
            model_revision_requested="c" * 40,
            tokenizer_revision_requested=tokenizer_revision,
            target_side="positive",
        )


def test_unavailable_requested_accelerators_fail_loudly(monkeypatch):
    monkeypatch.setattr(run_explanations.torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(run_explanations, "_mps_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA requested"):
        run_explanations.resolve_devices("cuda")
    with pytest.raises(RuntimeError, match="MPS requested"):
        run_explanations.resolve_devices("mps")


def test_behavior_split_device_selection_supports_auto_mps(monkeypatch):
    monkeypatch.setattr(prepare_behavior_splits.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(prepare_behavior_splits, "_mps_available", lambda: True)

    assert prepare_behavior_splits.resolve_device("auto") == "mps"
    assert prepare_behavior_splits.resolve_device("cpu") == "cpu"


def test_behavior_split_removes_stale_missing_bucket(tmp_path) -> None:
    stale = tmp_path / prepare_behavior_splits.OUT_FILES["conflicting"]["memory"]
    stale.write_text("old,data\n", encoding="utf-8")
    current = pd.DataFrame({"row_id": [1], "Predicted Answer": ["context"]})

    prepare_behavior_splits._write_groups(
        {"context": current},
        "conflicting",
        tmp_path,
        aliases=True,
    )

    assert not stale.exists()
    published = tmp_path / prepare_behavior_splits.OUT_FILES["conflicting"]["context"]
    assert pd.read_csv(published).to_dict("records") == current.to_dict("records")
