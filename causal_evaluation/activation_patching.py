"""Architecture-aware decoder-block activation patching primitives.

SPDX-License-Identifier: MIT
Derived from AoM commit 1dc727d3b71420ea1af6ab1fb4dade90b8a1a749.
Copyright (c) 2026 Felix Borck.  Retain this notice with substantial copies.

The intervention point is the decoder block output (``resid_post``), not an
attention head.  The functions therefore test the causal role of the state at a
highlighted token position; they do not by themselves validate a highlighted
head.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import torch
from torch import nn


@dataclass(frozen=True)
class PatchSite:
    layer: int
    token_index: int


@dataclass(frozen=True)
class PatchSpanSite:
    layer: int
    token_indices: tuple[int, ...]


@dataclass(frozen=True)
class DonorReceiverBlockOutputs:
    donor: Mapping[int, torch.Tensor]
    receiver: Mapping[int, torch.Tensor]


ArchitectureEntry = tuple[
    Callable[[nn.Module], bool],
    Callable[[nn.Module], nn.ModuleList],
]


def _model_type(model: nn.Module) -> str:
    config = getattr(model, "config", None)
    return str(getattr(config, "model_type", "")).lower()


def _class_name(model: nn.Module) -> str:
    return type(model).__name__.lower()


def _has_model_layers(model: nn.Module) -> bool:
    base = getattr(model, "model", None)
    return base is not None and isinstance(getattr(base, "layers", None), nn.ModuleList)


def _has_gemma3_layers(model: nn.Module) -> bool:
    base = getattr(model, "model", None)
    if isinstance(getattr(base, "layers", None), nn.ModuleList):
        return True
    language_model = getattr(base, "language_model", None)
    return isinstance(getattr(language_model, "layers", None), nn.ModuleList)


def _gemma3_layers(model: nn.Module) -> nn.ModuleList:
    base = model.model  # type: ignore[attr-defined]
    direct = getattr(base, "layers", None)
    return direct if isinstance(direct, nn.ModuleList) else base.language_model.layers


_ARCHITECTURE_REGISTRY: dict[str, ArchitectureEntry] = {
    # More specific families must precede their compatible parent layouts.
    "qwen3": (
        lambda model: _has_model_layers(model)
        and (_model_type(model).startswith("qwen3") or "qwen3" in _class_name(model)),
        lambda model: model.model.layers,  # type: ignore[attr-defined,union-attr]
    ),
    "gemma3": (
        lambda model: _has_gemma3_layers(model)
        and (_model_type(model).startswith("gemma3") or "gemma3" in _class_name(model)),
        _gemma3_layers,
    ),
    "gpt2": (
        lambda model: isinstance(
            getattr(getattr(model, "transformer", None), "h", None), nn.ModuleList
        )
        and (_model_type(model) == "gpt2" or "gpt2" in _class_name(model)),
        lambda model: model.transformer.h,  # type: ignore[attr-defined,union-attr]
    ),
    "qwen2": (
        lambda model: _has_model_layers(model)
        and (
            _model_type(model) in {"qwen2", "qwen2_moe"}
            or "qwen2" in _class_name(model)
        ),
        lambda model: model.model.layers,  # type: ignore[attr-defined,union-attr]
    ),
    "gemma": (
        lambda model: _has_model_layers(model)
        and (
            _model_type(model) in {"gemma", "gemma2"}
            or "gemma" in _class_name(model)
        ),
        lambda model: model.model.layers,  # type: ignore[attr-defined,union-attr]
    ),
    "llama": (
        lambda model: _has_model_layers(model)
        and (_model_type(model) == "llama" or "llama" in _class_name(model)),
        lambda model: model.model.layers,  # type: ignore[attr-defined,union-attr]
    ),
    "mistral": (
        lambda model: _has_model_layers(model)
        and (_model_type(model) == "mistral" or "mistral" in _class_name(model)),
        lambda model: model.model.layers,  # type: ignore[attr-defined,union-attr]
    ),
    "gpt_neox": (
        lambda model: isinstance(
            getattr(getattr(model, "gpt_neox", None), "layers", None), nn.ModuleList
        )
        and (
            _model_type(model) in {"gpt_neox", "gpt-neox"}
            or "gptneox" in _class_name(model)
            or "gpt_neox" in _class_name(model)
        ),
        lambda model: model.gpt_neox.layers,  # type: ignore[attr-defined,union-attr]
    ),
}


def supported_architectures() -> tuple[str, ...]:
    return tuple(_ARCHITECTURE_REGISTRY)


def detect_architecture(model: nn.Module) -> str:
    """Return the supported architecture family for ``model``."""

    for name, (matches, _get_blocks) in _ARCHITECTURE_REGISTRY.items():
        if matches(model):
            return name
    raise ValueError(
        f"Unsupported architecture: {type(model).__name__}. "
        f"Supported: {list(supported_architectures())}"
    )


def get_decoder_blocks(model: nn.Module) -> nn.ModuleList:
    architecture = detect_architecture(model)
    blocks = _ARCHITECTURE_REGISTRY[architecture][1](model)
    if not isinstance(blocks, nn.ModuleList) or not blocks:
        raise ValueError(f"{architecture} decoder block list must be a non-empty ModuleList")
    return blocks


def get_num_layers(model: nn.Module) -> int:
    """Return the authoritative number of hookable decoder blocks."""

    return len(get_decoder_blocks(model))


def _validated_layers(model: nn.Module, layers: Sequence[int]) -> tuple[int, ...]:
    if isinstance(layers, (str, bytes)):
        raise ValueError("layers must be a sequence of integers")
    parsed: list[int] = []
    for layer in layers:
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise ValueError("layers must contain only integers")
        parsed.append(int(layer))
    if not parsed:
        raise ValueError("layers must be non-empty")
    if len(set(parsed)) != len(parsed):
        raise ValueError("layers must not contain duplicates")
    n_layers = get_num_layers(model)
    if any(layer < 0 or layer >= n_layers for layer in parsed):
        raise ValueError(f"layers out of range [0, {n_layers}): {parsed}")
    return tuple(parsed)


def _hidden_tensor(output: object) -> torch.Tensor:
    hidden = output[0] if isinstance(output, tuple) else output
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
        raise ValueError("expected decoder block output with shape (batch, seq, hidden)")
    return hidden


@torch.no_grad()
def get_block_outputs(
    model: nn.Module,
    input_ids: torch.Tensor,
    *,
    layers: Sequence[int],
    attention_mask: torch.Tensor | None = None,
) -> dict[int, torch.Tensor]:
    """Capture exact decoder-block outputs (``resid_post``) for selected layers."""

    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise ValueError("input_ids must have shape (batch, seq)")
    layer_indices = _validated_layers(model, layers)
    blocks = get_decoder_blocks(model)
    captured: dict[int, torch.Tensor] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def make_hook(layer: int):
        def hook(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> None:
            captured[layer] = _hidden_tensor(output).detach().clone()

        return hook

    for layer in layer_indices:
        handles.append(blocks[layer].register_forward_hook(make_hook(layer)))
    try:
        model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
    finally:
        for handle in handles:
            handle.remove()

    missing = [layer for layer in layer_indices if layer not in captured]
    if missing:
        raise RuntimeError(f"failed to capture block outputs for layers: {missing}")
    return captured


@torch.no_grad()
def get_donor_receiver_block_outputs(
    model: nn.Module,
    donor_input_ids: torch.Tensor,
    receiver_input_ids: torch.Tensor,
    *,
    layers: Sequence[int],
    donor_attention_mask: torch.Tensor | None = None,
    receiver_attention_mask: torch.Tensor | None = None,
) -> DonorReceiverBlockOutputs:
    """Capture donor and receiver states with identical layer selection semantics."""

    layer_indices = _validated_layers(model, layers)
    donor = get_block_outputs(
        model,
        donor_input_ids,
        layers=layer_indices,
        attention_mask=donor_attention_mask,
    )
    receiver = get_block_outputs(
        model,
        receiver_input_ids,
        layers=layer_indices,
        attention_mask=receiver_attention_mask,
    )
    return DonorReceiverBlockOutputs(donor=donor, receiver=receiver)


@torch.no_grad()
def forward_with_patched_block_output(
    model: nn.Module,
    input_ids: torch.Tensor,
    site: PatchSite,
    replacement: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    return forward_with_patched_block_output_span(
        model,
        input_ids=input_ids,
        site=PatchSpanSite(layer=site.layer, token_indices=(site.token_index,)),
        replacement=replacement,
        attention_mask=attention_mask,
    )


def _validate_patch_site(site: PatchSpanSite, *, n_layers: int, seq_len: int) -> None:
    if isinstance(site.layer, bool) or not isinstance(site.layer, int):
        raise ValueError("patch layer must be an integer")
    if site.layer < 0 or site.layer >= n_layers:
        raise ValueError(f"layer {site.layer} out of range [0, {n_layers})")
    if not site.token_indices:
        raise ValueError("token_indices must be non-empty")
    if any(isinstance(index, bool) or not isinstance(index, int) for index in site.token_indices):
        raise ValueError("token_indices must contain only integers")
    if len(set(site.token_indices)) != len(site.token_indices):
        raise ValueError("token_indices must not contain duplicates")
    if min(site.token_indices) < 0 or max(site.token_indices) >= seq_len:
        raise ValueError(f"patch token index out of range [0, {seq_len})")


@torch.no_grad()
def forward_with_patched_block_output_span(
    model: nn.Module,
    input_ids: torch.Tensor,
    site: PatchSpanSite,
    replacement: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run a forward pass while replacing one decoder-block output span.

    ``replacement`` may have shape ``(hidden,)``, ``(span, hidden)``, or
    ``(batch, span, hidden)``.  A two-dimensional replacement is broadcast over
    the receiver batch.  Device and floating dtype are converted explicitly to
    the hooked state after validating span and hidden widths.
    """

    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise ValueError("input_ids must have shape (batch, seq)")
    if not isinstance(replacement, torch.Tensor):
        raise ValueError("replacement must be a torch.Tensor")
    blocks = get_decoder_blocks(model)
    _validate_patch_site(site, n_layers=len(blocks), seq_len=int(input_ids.size(1)))
    span_width = len(site.token_indices)

    if replacement.ndim == 1:
        if span_width != 1:
            raise ValueError("1D replacement requires exactly one token index")
        replacement3d = replacement.reshape(1, 1, -1)
    elif replacement.ndim == 2:
        if int(replacement.size(0)) != span_width:
            raise ValueError("replacement first dimension must match patch span width")
        replacement3d = replacement.unsqueeze(0)
    elif replacement.ndim == 3:
        if int(replacement.size(1)) != span_width:
            raise ValueError("replacement second dimension must match patch span width")
        if int(replacement.size(0)) not in {1, int(input_ids.size(0))}:
            raise ValueError("replacement batch dimension must be 1 or receiver batch size")
        replacement3d = replacement
    else:
        raise ValueError("replacement must have 1, 2, or 3 dimensions")

    def hook(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> object:
        hidden = _hidden_tensor(output)
        if int(hidden.size(1)) != int(input_ids.size(1)):
            raise ValueError("hooked sequence width differs from input_ids")
        if max(site.token_indices) >= int(hidden.size(1)):
            raise ValueError("patch token index out of hooked-state range")
        if int(replacement3d.size(2)) != int(hidden.size(2)):
            raise ValueError("replacement hidden width mismatch")
        if int(replacement3d.size(0)) not in {1, int(hidden.size(0))}:
            raise ValueError("replacement batch width mismatch")
        if not hidden.is_floating_point():
            raise ValueError("hooked decoder state must have a floating dtype")

        converted = replacement3d.to(device=hidden.device, dtype=hidden.dtype)
        if converted.device != hidden.device or converted.dtype != hidden.dtype:
            raise RuntimeError("failed to align replacement device/dtype with hooked state")
        if converted.size(0) == 1 and hidden.size(0) != 1:
            converted = converted.expand(hidden.size(0), -1, -1)

        patched = hidden.clone()
        patched[:, list(site.token_indices), :] = converted
        if isinstance(output, tuple):
            return (patched,) + output[1:]
        return patched

    handle = blocks[site.layer].register_forward_hook(hook)
    try:
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        logits = getattr(output, "logits", None)
        if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
            raise ValueError("model forward must return logits with shape (batch, seq, vocab)")
        return logits
    finally:
        handle.remove()


# Short compatibility alias used in early design notes.
capture_block_outputs = get_block_outputs
