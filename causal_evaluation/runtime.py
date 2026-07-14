"""Reproducible model/device loading for causal activation patching.

SPDX-License-Identifier: MIT
Derived from AoM commit 1dc727d3b71420ea1af6ab1fb4dade90b8a1a749.
Copyright (c) 2026 Felix Borck.  Retain this notice with substantial copies.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .activation_patching import detect_architecture


DeviceName = Literal["auto", "cpu", "cuda", "mps"]


@dataclass(frozen=True)
class LoadedModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    dtype: torch.dtype
    architecture: str
    model_name_or_path: str
    model_revision_requested: str | None
    model_revision_effective: str | None
    tokenizer_revision_requested: str | None
    tokenizer_revision_effective: str | None
    attn_implementation: str = "eager"


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve a supported single-device runtime, preferring CUDA then MPS."""

    if isinstance(device, torch.device):
        requested = device
    else:
        name = str(device).lower()
        if name == "auto":
            if torch.cuda.is_available():
                requested = torch.device("cuda")
            elif torch.backends.mps.is_available():
                requested = torch.device("mps")
            else:
                requested = torch.device("cpu")
        elif name in {"cpu", "cuda", "mps"}:
            requested = torch.device(name)
        else:
            raise ValueError("device must be one of auto, cpu, cuda, or mps")

    if requested.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")
    if requested.type not in {"cpu", "cuda", "mps"}:
        raise ValueError("causal patching requires a single cpu, cuda, or mps device")
    if requested.type == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return requested


def _dtype_from_name(value: str) -> torch.dtype:
    aliases = {
        "float": torch.float32,
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    try:
        return aliases[value.lower()]
    except KeyError as error:
        raise ValueError(
            "torch_dtype must be float32, float16, or bfloat16 (or fp32/fp16/bf16)"
        ) from error


def resolve_dtype(
    torch_dtype: str | torch.dtype | None,
    *,
    device: torch.device,
) -> torch.dtype:
    """Resolve a floating dtype; MPS intentionally defaults to float32."""

    if torch_dtype is None:
        return torch.float32
    dtype = _dtype_from_name(torch_dtype) if isinstance(torch_dtype, str) else torch_dtype
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError("torch_dtype must be a floating torch dtype")
    if device.type == "mps" and dtype == torch.bfloat16:
        raise ValueError("bfloat16 is not supported by the MPS patching runtime")
    return dtype


def _effective_revision(obj: object) -> str | None:
    config = getattr(obj, "config", None)
    value = getattr(config, "_commit_hash", None) if config is not None else None
    if value:
        return str(value)
    value = getattr(obj, "_commit_hash", None)
    if value:
        return str(value)
    init_kwargs = getattr(obj, "init_kwargs", None)
    if isinstance(init_kwargs, dict):
        revision = init_kwargs.get("_commit_hash")
        if revision:
            return str(revision)
        snapshots: set[str] = set()
        for value in init_kwargs.values():
            if not isinstance(value, str):
                continue
            parts = Path(value).parts
            for index, part in enumerate(parts[:-1]):
                candidate = parts[index + 1]
                if (
                    part == "snapshots"
                    and len(candidate) == 40
                    and all(char in "0123456789abcdef" for char in candidate.lower())
                ):
                    snapshots.add(candidate.lower())
        if len(snapshots) == 1:
            return next(iter(snapshots))
        revision = init_kwargs.get("revision")
        if revision:
            return str(revision)
    return None


def load_model(
    model_name_or_path: str,
    *,
    device: str | torch.device = "auto",
    torch_dtype: str | torch.dtype | None = None,
    revision: str | None = None,
    tokenizer_revision: str | None = None,
    local_files_only: bool = False,
    trust_remote_code: bool = False,
) -> LoadedModel:
    """Load one causal LM for deterministic hook-based patching.

    Eager attention is mandatory and ``trust_remote_code`` remains opt-in.  The
    loader deliberately does not accept ``device_map`` because hook replacement
    tensors and model states must live on one auditable device.
    """

    if not isinstance(model_name_or_path, str) or not model_name_or_path.strip():
        raise ValueError("model_name_or_path must be a non-empty string")
    resolved_device = resolve_device(device)
    resolved_dtype = resolve_dtype(torch_dtype, device=resolved_device)
    effective_tokenizer_request = tokenizer_revision or revision

    tokenizer_kwargs: dict[str, object] = {
        "local_files_only": bool(local_files_only),
        "trust_remote_code": bool(trust_remote_code),
        "use_fast": True,
    }
    if effective_tokenizer_request is not None:
        tokenizer_kwargs["revision"] = effective_tokenizer_request
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **tokenizer_kwargs)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, object] = {
        "local_files_only": bool(local_files_only),
        "trust_remote_code": bool(trust_remote_code),
        "torch_dtype": resolved_dtype,
        "attn_implementation": "eager",
    }
    if revision is not None:
        model_kwargs["revision"] = revision
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    model.to(resolved_device)
    model.eval()

    config = getattr(model, "config", None)
    implementation = str(
        getattr(config, "_attn_implementation", "")
        or getattr(config, "attn_implementation", "")
    ).lower()
    if implementation and implementation != "eager":
        raise RuntimeError(
            f"causal patching requires eager attention, but model reports {implementation!r}"
        )

    parameter = next(model.parameters(), None)
    actual_dtype = parameter.dtype if parameter is not None else resolved_dtype
    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        device=resolved_device,
        dtype=actual_dtype,
        architecture=detect_architecture(model),
        model_name_or_path=model_name_or_path,
        model_revision_requested=revision,
        model_revision_effective=_effective_revision(model),
        tokenizer_revision_requested=effective_tokenizer_request,
        tokenizer_revision_effective=_effective_revision(tokenizer),
    )


load_causal_lm = load_model
