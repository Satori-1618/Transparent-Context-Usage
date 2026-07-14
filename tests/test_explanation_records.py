import hashlib
from types import SimpleNamespace

import pandas as pd
import pytest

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
    )


def test_record_preserves_spaced_columns_and_writes_stable_identity():
    row_dict = _row(7, answer="New York")
    record = _record(7, row_dict)
    prompt = "Context 7 Q: Question 7? A:"

    assert record["schema_version"] == 2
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
    assert record["tokenization"] == {"add_special_tokens": True}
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
