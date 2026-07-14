from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from causal_evaluation.activation_patching import (
    PatchSpanSite,
    detect_architecture,
    forward_with_patched_block_output_span,
    get_block_outputs,
    get_donor_receiver_block_outputs,
    get_num_layers,
)


class AddBlock(nn.Module):
    def __init__(self, increment: float) -> None:
        super().__init__()
        self.increment = float(increment)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor]:
        return (hidden + self.increment,)


class TinyGPT2LM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(7)
        self.config = SimpleNamespace(model_type="gpt2", n_layer=2)
        self.transformer = nn.Module()
        self.transformer.h = nn.ModuleList([AddBlock(0.1), AddBlock(0.2)])
        self.embedding = nn.Embedding(16, 5)
        self.lm_head = nn.Linear(5, 16, bias=False)

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        del attention_mask, use_cache, return_dict
        hidden = self.embedding(input_ids)
        for block in self.transformer.h:
            hidden = block(hidden)[0]
        return SimpleNamespace(logits=self.lm_head(hidden))


def test_capture_and_span_patch_reproduce_donor_final_state() -> None:
    model = TinyGPT2LM().eval()
    donor = torch.tensor([[1, 2, 3]])
    receiver = torch.tensor([[1, 2, 4]])
    pair = get_donor_receiver_block_outputs(
        model, donor, receiver, layers=(0, 1)
    )
    assert tuple(pair.donor) == (0, 1)
    assert pair.donor[0].shape == (1, 3, 5)
    assert not pair.donor[0].requires_grad

    replacement = pair.donor[0][0, 2, :].to(torch.float64)
    patched = forward_with_patched_block_output_span(
        model,
        receiver,
        PatchSpanSite(layer=0, token_indices=(2,)),
        replacement,
    )
    donor_logits = model(input_ids=donor).logits
    assert torch.allclose(patched[0, -1], donor_logits[0, -1], atol=1e-6)


def test_receiver_to_receiver_sham_is_exact_baseline() -> None:
    model = TinyGPT2LM().eval()
    receiver = torch.tensor([[1, 2, 4]])
    baseline = model(input_ids=receiver).logits
    receiver_state = get_block_outputs(model, receiver, layers=(0,))[0]
    sham = forward_with_patched_block_output_span(
        model,
        receiver,
        PatchSpanSite(layer=0, token_indices=(1, 2)),
        receiver_state[0, [1, 2], :],
    )
    assert torch.equal(sham, baseline)


@pytest.mark.parametrize(
    ("site", "replacement", "message"),
    [
        (PatchSpanSite(-1, (0,)), torch.zeros(5), "layer"),
        (PatchSpanSite(2, (0,)), torch.zeros(5), "layer"),
        (PatchSpanSite(0, ()), torch.zeros((0, 5)), "non-empty"),
        (PatchSpanSite(0, (3,)), torch.zeros(5), "out of range"),
        (PatchSpanSite(0, (1, 1)), torch.zeros((2, 5)), "duplicates"),
        (PatchSpanSite(0, (0, 1)), torch.zeros(5), "exactly one"),
        (PatchSpanSite(0, (0, 1)), torch.zeros((1, 5)), "span width"),
        (PatchSpanSite(0, (0,)), torch.zeros(4), "hidden width"),
        (PatchSpanSite(0, (0,)), torch.zeros((2, 1, 5)), "batch dimension"),
    ],
)
def test_patch_validation_errors_remove_hook(
    site: PatchSpanSite,
    replacement: torch.Tensor,
    message: str,
) -> None:
    model = TinyGPT2LM().eval()
    receiver = torch.tensor([[1, 2, 4]])
    baseline = model(input_ids=receiver).logits
    with pytest.raises(ValueError, match=message):
        forward_with_patched_block_output_span(model, receiver, site, replacement)
    # A failing hook must never leak into a later unpatched forward pass.
    assert torch.equal(model(input_ids=receiver).logits, baseline)


class Holder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([AddBlock(0.0)])


def architecture_shell(model_type: str) -> nn.Module:
    shell = nn.Module()
    shell.config = SimpleNamespace(model_type=model_type)  # type: ignore[attr-defined]
    if model_type == "gpt_neox":
        shell.gpt_neox = Holder()  # type: ignore[attr-defined]
    elif model_type == "gemma3":
        shell.model = nn.Module()  # type: ignore[attr-defined]
        shell.model.language_model = Holder()  # type: ignore[attr-defined,union-attr]
    else:
        shell.model = Holder()  # type: ignore[attr-defined]
    return shell


@pytest.mark.parametrize(
    "model_type",
    ["qwen2", "qwen3", "gemma", "gemma2", "gemma3", "llama", "mistral", "gpt_neox"],
)
def test_architecture_registry_supported_layouts(model_type: str) -> None:
    model = architecture_shell(model_type)
    expected = "gemma" if model_type == "gemma2" else model_type
    assert detect_architecture(model) == expected
    assert get_num_layers(model) == 1


def test_unsupported_architecture_is_explicit() -> None:
    with pytest.raises(ValueError, match="Unsupported architecture"):
        detect_architecture(nn.Linear(2, 2))
