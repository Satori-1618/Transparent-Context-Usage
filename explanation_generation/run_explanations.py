#!/usr/bin/env python3
"""
run_explanations.py
-------------------
Generate token-level explanations for prepared behavior-split CSVs.

Methods
  • abl  = Captum FeatureAblation
  • grad = Integrated Gradients (LayerIntegratedGradients)
  • attn = Attention of the most influential generation head
  • mi   = Attention of a per-row head (L<n>H<m>) read from mi_score_*.csv

Datasets
  • conflicting
  • irrelevant
  • double_conflicting
  • mixed
  • double_conflicting_swap
  • irrelevant_swap

Output (per instance type)
  data/<dataset>_results_<model>[_<base>]/<method>/
      <inst>_attr_<N>_<model>.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import pandas as pd
import torch
from pandas.errors import EmptyDataError
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
try:
    from captum.attr import (
        FeatureAblation,
        LLMAttribution,
        LLMGradientAttribution,
        LayerIntegratedGradients,
        TextTokenInput,
    )
except ImportError:  # Allow schema/resume helpers to be used without Captum installed.
    FeatureAblation = None
    LLMAttribution = None
    LLMGradientAttribution = None
    LayerIntegratedGradients = None
    TextTokenInput = None


EXPLANATION_SCHEMA_VERSION = 3
TOKENIZATION_ADD_SPECIAL_TOKENS = True
MI_HEAD_SELECTION_SCHEMA_VERSION = 1
MI_HEAD_SELECTION_OBJECTIVE = "first_candidate_token_logit_difference"
MI_HEAD_SELECTION_METHOD = "mechlight_contrastive_direct_logit_eq13"


PROMPT_TPL: Dict[str, callable] = {
    "conflicting": lambda r: f"{r['Context']} Q: {r['Question']} A:",
    "irrelevant": lambda r: f"{r['Irrelevant Context']} Q: {r['Question']} A:",
    "double_conflicting": lambda r: (
        f"Context 1: {r['Context 1']} "
        f"Context 2: {r['Context 2']} "
        f"Q: {r['Question']} A:"
    ),
    "mixed": lambda r: (
        f"Context 1: {r['Irrelevant Context']} "
        f"Context 2: {r.get('Original Context', r.get('Context', ''))} "
        f"Q: {r['Question']} A:"
    ),
    "double_conflicting_swap": lambda r: (
        f"Context 1: {r['Context 2']} "
        f"Context 2: {r['Context 1']} "
        f"Q: {r['Question']} A:"
    ),
    "irrelevant_swap": lambda r: (
        f"Context 1: {r.get('Original Context', r.get('Context', ''))} "
        f"Context 2: {r['Irrelevant Context']} "
        f"Q: {r['Question']} A:"
    ),
}

def build_prompt(dataset: str, row: pd.Series) -> str:
    return PROMPT_TPL[dataset](row)

def get_answer(row: pd.Series) -> str:
    return row["New Predicted Answer"] if "New Predicted Answer" in row else row["Predicted Answer"]


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def build_explanation_record(
    *,
    source_index: int,
    row: pd.Series,
    dataset: str,
    instance: str,
    model_id: str,
    method: str,
    prompt: str,
    tokens: List[str],
    scores: List[float],
    target_metadata: Optional[Mapping[str, Any]] = None,
    model_revision_requested: Optional[str] = None,
    model_revision_effective: Optional[str] = None,
    tokenizer_name_or_path: Optional[str] = None,
    tokenizer_revision_requested: Optional[str] = None,
    tokenizer_revision_effective: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a self-identifying attribution record.

    ``generated_token`` is retained for consumers of the original schema.  New
    consumers should use ``generated_answer`` and join records to source rows by
    ``source_index`` while validating ``row_id`` and ``prompt_sha256``.
    """
    generated_answer = str(get_answer(row))
    row_id = row.get("row_id", source_index)
    if pd.isna(row_id):
        row_id = source_index
    return {
        "schema_version": EXPLANATION_SCHEMA_VERSION,
        "source_index": int(source_index),
        "row_id": str(row_id),
        "dataset": dataset,
        "instance": instance,
        "model_id": model_id,
        "model_revision_requested": model_revision_requested,
        "model_revision_effective": model_revision_effective,
        "method": method,
        "prompt": prompt,
        "prompt_sha256": prompt_sha256(prompt),
        "generated_answer": generated_answer,
        "generated_token": generated_answer,
        "tokenization": {
            "add_special_tokens": TOKENIZATION_ADD_SPECIAL_TOKENS,
            "tokenizer_name_or_path": tokenizer_name_or_path,
            "revision_requested": tokenizer_revision_requested,
            "revision_effective": tokenizer_revision_effective,
        },
        "target": dict(target_metadata or {}),
        "token_attributions": build_token_scores(tokens, scores),
    }


def _record_answer(record: Dict[str, Any]) -> Optional[str]:
    answer = record.get("generated_answer", record.get("generated_token"))
    return None if answer is None else str(answer)


def completed_source_indices(
    existing: Sequence[Dict[str, Any]],
    dataset: str,
    source_rows: Sequence[Dict[str, Any]],
) -> Set[int]:
    """Return source rows already represented in a result file.

    Version-2 records are validated against their source prompt and row id.
    Legacy records are supported only when ``(prompt, generated answer)`` maps
    to exactly one source row.  This avoids treating result-list position as
    source position, which is incorrect when MI rows were skipped.
    """
    expected: List[Tuple[str, str, str]] = []
    legacy_candidates: Dict[Tuple[str, str], List[int]] = {}
    for source_index, row_dict in enumerate(source_rows):
        row = pd.Series(row_dict)
        prompt = build_prompt(dataset, row)
        answer = str(get_answer(row))
        row_id = row.get("row_id", source_index)
        if pd.isna(row_id):
            row_id = source_index
        expected.append((prompt, answer, str(row_id)))
        legacy_candidates.setdefault((prompt, answer), []).append(source_index)

    completed: Set[int] = set()
    for record in existing:
        if "source_index" in record:
            try:
                source_index = int(record["source_index"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid source_index in explanation record: {record.get('source_index')!r}") from exc

            # A lower cap may leave valid records outside this run's source slice.
            if source_index < 0:
                raise ValueError(f"Negative source_index in explanation record: {source_index}")
            if source_index >= len(expected):
                continue

            prompt, answer, row_id = expected[source_index]
            if record.get("prompt") != prompt:
                raise ValueError(f"Prompt mismatch for existing source_index={source_index}")
            if "row_id" in record and str(record["row_id"]) != row_id:
                raise ValueError(f"row_id mismatch for existing source_index={source_index}")
            if "prompt_sha256" in record and record["prompt_sha256"] != prompt_sha256(prompt):
                raise ValueError(f"prompt_sha256 mismatch for existing source_index={source_index}")
            record_answer = _record_answer(record)
            if record_answer is not None and record_answer != answer:
                raise ValueError(f"generated_answer mismatch for existing source_index={source_index}")
            completed.add(source_index)
            continue

        answer = _record_answer(record)
        prompt = record.get("prompt")
        if answer is None or prompt is None:
            continue
        candidates = legacy_candidates.get((str(prompt), answer), [])
        if len(candidates) == 1:
            completed.add(candidates[0])
        elif len(candidates) > 1:
            raise ValueError(
                "Ambiguous legacy explanation record: (prompt, generated answer) "
                f"matches source indices {candidates}"
            )

    return completed


def validate_existing_explanation_run(
    existing: Sequence[Mapping[str, Any]],
    *,
    model_id: str,
    method: str,
    model_revision_requested: Optional[str],
    tokenizer_revision_requested: Optional[str],
    target_side: Optional[str] = None,
    head_selection_metadata_expected: Optional[Mapping[str, Any]] = None,
) -> None:
    """Refuse to merge stale or differently targeted records into a v3 run."""

    for index, record in enumerate(existing):
        if record.get("schema_version") != EXPLANATION_SCHEMA_VERSION:
            raise RuntimeError(
                "existing explanation output uses a stale schema/target; move it aside "
                f"before regenerating (record={index}, schema={record.get('schema_version')!r})"
            )
        for field, expected in (("model_id", model_id), ("method", method)):
            if record.get(field) != expected:
                raise RuntimeError(
                    f"existing explanation record {index} has {field}={record.get(field)!r}, "
                    f"expected {expected!r}"
                )
        if record.get("model_revision_requested") != model_revision_requested:
            raise RuntimeError(
                f"existing explanation record {index} has a different model revision"
            )
        tokenization = record.get("tokenization")
        if not isinstance(tokenization, Mapping) or tokenization.get(
            "revision_requested"
        ) != tokenizer_revision_requested:
            raise RuntimeError(
                f"existing explanation record {index} has a different tokenizer revision"
            )
        if method in {"attn", "mi"}:
            target = record.get("target")
            if (
                not isinstance(target, Mapping)
                or target.get("objective") != "first_generated_token"
                or target.get("generation_step") != 0
                or target.get("query_position") != "last_prompt_token"
            ):
                raise RuntimeError(
                    f"existing explanation record {index} lacks the first-token target contract"
                )
            if method == "mi":
                validate_mi_head_selection_metadata(
                    target,
                    model_id=model_id,
                    model_revision_requested=model_revision_requested,
                    tokenizer_revision_requested=tokenizer_revision_requested,
                    target_side=target_side,
                )
                if head_selection_metadata_expected is not None:
                    for field, expected in head_selection_metadata_expected.items():
                        if target.get(field) != expected:
                            raise RuntimeError(
                                f"existing explanation record {index} was built from "
                                f"different MI head provenance: {field}="
                                f"{target.get(field)!r}, expected {expected!r}"
                            )


def _normalize(stem: str) -> str:
    if stem.endswith(".csv"):
        stem = stem[:-4]
    for sfx in ("_file", "_pair"):
        if stem.endswith(sfx):
            stem = stem[: -len(sfx)]
    return stem

def find_csv(folder: Path, name_or_stem: str) -> Optional[Path]:
    stem = _normalize(name_or_stem)
    for cand in (f"{stem}.csv", f"{stem}_file.csv", name_or_stem):
        fp = folder / cand
        if fp.exists():
            return fp
    hits = sorted(folder.glob(f"{stem}*.csv"))
    return hits[0] if hits else None

def _find_single_mi_csv(folder: Path, stem: str) -> Optional[Path]:
    stem = _normalize(stem)
    for cand in (f"mi_score_{stem}.csv", f"mi_score_{stem}_file.csv"):
        fp = folder / cand
        if fp.exists():
            return fp
    hits = sorted(folder.glob(f"mi_score_*{stem}*.csv"))
    return hits[0] if hits else None

def find_mi_csv_multi(folder: Path, stems: List[str]) -> Optional[Path]:
    for s in stems:
        fp = _find_single_mi_csv(folder, s)
        if fp is not None:
            return fp
    return None


def _constant_csv_value(frame: pd.DataFrame, column: str) -> Optional[str]:
    if column not in frame.columns:
        return None
    values = {
        str(value).strip()
        for value in frame[column].tolist()
        if pd.notna(value) and str(value).strip()
    }
    if len(values) > 1:
        raise ValueError(f"MI head file has non-constant {column!r}: {sorted(values)!r}")
    return next(iter(values), None)


def _csv_boolean(frame: pd.DataFrame, column: str) -> Optional[bool]:
    raw = _constant_csv_value(frame, column)
    if raw is None:
        return None
    normalized = raw.casefold()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"invalid boolean value for {column!r}: {raw!r}")


def _csv_layer_list(frame: pd.DataFrame) -> Optional[List[int]]:
    raw = _constant_csv_value(frame, "Head Selection Layers")
    if raw is None:
        return None
    pieces = raw.split(",")
    if not pieces or any(not piece.strip() for piece in pieces):
        raise ValueError("invalid Head Selection Layers")
    try:
        layers = [int(piece.strip()) for piece in pieces]
    except ValueError as error:
        raise ValueError("invalid Head Selection Layers") from error
    if any(layer < 0 for layer in layers):
        raise ValueError("Head Selection Layers must be non-negative")
    if layers != sorted(set(layers)):
        raise ValueError("Head Selection Layers must be sorted and unique")
    return layers


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mi_target_side(dataset: str, instance: str) -> str:
    sides = {
        "conflicting": {"memory": "negative", "context": "positive"},
        "irrelevant": {"memory": "negative", "irrel_ctx": "positive"},
        "double_conflicting": {
            "context1": "positive",
            "context2": "negative",
        },
        "double_conflicting_swap": {
            "context1": "positive",
            "context2": "negative",
        },
        "mixed": {"orig_ctx": "positive", "irrel_ctx": "negative"},
        "irrelevant_swap": {
            "orig_ctx": "positive",
            "irrel_ctx": "negative",
        },
    }
    try:
        return sides[dataset][instance]
    except KeyError as error:
        raise ValueError(
            f"unsupported MI target orientation: dataset={dataset!r}, instance={instance!r}"
        ) from error


def mi_head_selection_metadata(
    frame: pd.DataFrame,
    *,
    source_path: Optional[Path] = None,
) -> Dict[str, Any]:
    schema = _constant_csv_value(frame, "Head Selection Schema Version")
    if schema is not None:
        try:
            schema_value: Any = int(float(schema))
        except ValueError as error:
            raise ValueError("invalid Head Selection Schema Version") from error
    else:
        schema_value = None
    input_row_count_raw = _constant_csv_value(
        frame, "Head Selection Input Row Count"
    )
    if input_row_count_raw is not None:
        try:
            input_row_count: Any = int(float(input_row_count_raw))
        except ValueError as error:
            raise ValueError("invalid Head Selection Input Row Count") from error
        if input_row_count != len(frame):
            raise ValueError(
                "Head Selection Input Row Count does not match MI head file length"
            )
    else:
        input_row_count = None
    values: Dict[str, Any] = {
        "head_selection_schema_version": schema_value,
        "head_selection_objective": _constant_csv_value(
            frame, "Head Selection Objective"
        ),
        "head_selection_model_id": _constant_csv_value(
            frame, "Head Selection Model ID"
        ),
        "head_selection_loader_model_id": _constant_csv_value(
            frame, "Head Selection Loader Model ID"
        ),
        "head_selection_model_revision_requested": _constant_csv_value(
            frame, "Head Selection Model Revision Requested"
        ),
        "head_selection_model_revision_effective": _constant_csv_value(
            frame, "Head Selection Model Revision Effective"
        ),
        "head_selection_tokenizer_revision_requested": _constant_csv_value(
            frame, "Head Selection Tokenizer Revision Requested"
        ),
        "head_selection_tokenizer_revision_effective": _constant_csv_value(
            frame, "Head Selection Tokenizer Revision Effective"
        ),
        "head_selection_target_side": _constant_csv_value(
            frame, "Head Selection Target Side"
        ),
        "head_selection_layers": _csv_layer_list(frame),
        "head_selection_prompt_add_special_tokens": _csv_boolean(
            frame, "Head Selection Prompt Add Special Tokens"
        ),
        "head_selection_candidate_add_special_tokens": _csv_boolean(
            frame, "Head Selection Candidate Add Special Tokens"
        ),
        "head_selection_candidate_leading_space": _csv_boolean(
            frame, "Head Selection Candidate Leading Space"
        ),
        "head_selection_input_sha256": _constant_csv_value(
            frame, "Head Selection Input SHA256"
        ),
        "head_selection_input_row_count": input_row_count,
        "head_selection_file_sha256": (
            _file_sha256(source_path) if source_path is not None else None
        ),
    }
    return {key: value for key, value in values.items() if value is not None}


def validate_mi_head_selection_metadata(
    metadata: Mapping[str, Any],
    *,
    model_id: str,
    model_revision_requested: Optional[str],
    tokenizer_revision_requested: Optional[str],
    target_side: Optional[str] = None,
) -> None:
    expected: Dict[str, Any] = {
        "head_selection_schema_version": MI_HEAD_SELECTION_SCHEMA_VERSION,
        "head_selection_objective": MI_HEAD_SELECTION_OBJECTIVE,
        "head_selection_model_id": model_id,
        "head_selection_loader_model_id": model_id,
        "head_selection_prompt_add_special_tokens": True,
        "head_selection_candidate_add_special_tokens": False,
        "head_selection_candidate_leading_space": True,
    }
    if target_side is not None:
        expected["head_selection_target_side"] = target_side
    if model_revision_requested is not None:
        expected["head_selection_model_revision_requested"] = (
            model_revision_requested
        )
        expected["head_selection_model_revision_effective"] = (
            model_revision_requested
        )
        expected["head_selection_tokenizer_revision_requested"] = (
            tokenizer_revision_requested
        )
        expected["head_selection_tokenizer_revision_effective"] = (
            tokenizer_revision_requested
        )
    for field, value in expected.items():
        if metadata.get(field) != value:
            raise RuntimeError(
                f"MI head provenance mismatch: {field}={metadata.get(field)!r}, "
                f"expected {value!r}"
            )
    layers = metadata.get("head_selection_layers")
    if (
        not isinstance(layers, list)
        or not layers
        or any(isinstance(layer, bool) or not isinstance(layer, int) or layer < 0 for layer in layers)
        or layers != sorted(set(layers))
    ):
        raise RuntimeError(
            "MI head provenance mismatch: head_selection_layers must be a "
            "non-empty sorted unique integer list"
        )
    selected_layer = metadata.get("selected_layer")
    if selected_layer is not None and selected_layer not in layers:
        raise RuntimeError(
            f"MI head provenance mismatch: selected layer {selected_layer!r} "
            f"is outside the frozen search space {layers!r}"
        )
    file_digest = str(metadata.get("head_selection_file_sha256", ""))
    if len(file_digest) != 64 or any(
        character not in "0123456789abcdef" for character in file_digest
    ):
        raise RuntimeError(
            "MI head provenance mismatch: head_selection_file_sha256 is invalid"
        )
    input_digest = str(metadata.get("head_selection_input_sha256", ""))
    if len(input_digest) != 64 or any(
        character not in "0123456789abcdef" for character in input_digest
    ):
        raise RuntimeError(
            "MI head provenance mismatch: head_selection_input_sha256 is invalid"
        )
    input_row_count = metadata.get("head_selection_input_row_count")
    if (
        isinstance(input_row_count, bool)
        or not isinstance(input_row_count, int)
        or input_row_count < 1
    ):
        raise RuntimeError(
            "MI head provenance mismatch: head_selection_input_row_count must be >= 1"
        )


def mi_head_row_metadata(
    frame: pd.DataFrame,
    constant_metadata: Mapping[str, Any],
    heads: Sequence[Any],
    *,
    expected_prompts: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    columns = (
        "Head Selection Source Index",
        "Head Selection Prompt SHA256",
        "Head Selection Target Token ID",
        "Head Selection Alternative Token ID",
    )
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise RuntimeError(f"MI head file lacks row-level target provenance: {missing}")
    rows: List[Dict[str, Any]] = []
    for index, row in frame.iterrows():
        head = heads[index] if index < len(heads) else None
        if pd.isna(head) or not str(head).strip():
            rows.append({})
            continue
        source_index_raw = row["Head Selection Source Index"]
        if pd.isna(source_index_raw) or int(source_index_raw) != int(index):
            raise RuntimeError(
                f"MI head row {index} has misaligned source index {source_index_raw!r}"
            )
        prompt_digest = str(row["Head Selection Prompt SHA256"]).strip()
        if len(prompt_digest) != 64 or any(
            character not in "0123456789abcdef" for character in prompt_digest
        ):
            raise RuntimeError(f"MI head row {index} has invalid prompt SHA-256")
        if expected_prompts is not None:
            if index >= len(expected_prompts):
                raise RuntimeError(
                    f"MI head row {index} has no corresponding behavior prompt"
                )
            expected_digest = prompt_sha256(str(expected_prompts[index]))
            if prompt_digest != expected_digest:
                raise RuntimeError(
                    f"MI head row {index} prompt SHA-256 does not match behavior input"
                )
        values: Dict[str, int] = {}
        for column, key in (
            ("Head Selection Target Token ID", "head_selection_target_token_id"),
            (
                "Head Selection Alternative Token ID",
                "head_selection_alternative_token_id",
            ),
        ):
            raw = row[column]
            if pd.isna(raw):
                raise RuntimeError(
                    f"MI head row {index} has no {column!r} provenance"
                )
            values[key] = int(raw)
        if values["head_selection_target_token_id"] == values[
            "head_selection_alternative_token_id"
        ]:
            raise RuntimeError(f"MI head row {index} has identical candidate token ids")
        layer, _ = parse_head_info(str(head))
        layers = constant_metadata.get("head_selection_layers")
        if not isinstance(layers, list) or layer not in layers:
            raise RuntimeError(
                f"MI head row {index} selected layer {layer} outside frozen layers {layers!r}"
            )
        rows.append(
            {
                **dict(constant_metadata),
                "head_selection_source_index": int(source_index_raw),
                "head_selection_prompt_sha256": prompt_digest,
                **values,
            }
        )
    return rows

def _parse_existing_json(path: Path) -> List[Dict]:
    if not path or not path.exists():
        return []
    with open(path) as f:
        return json.load(f)

def _latest_result_file(root: Path, inst: str, alias: str) -> Optional[Path]:
    patt = root / f"{inst}_attr_*_{alias}.json"
    files = sorted(root.glob(patt.name), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None

def _build_result_fname(root: Path, inst: str, total: int, alias: str) -> Path:
    return root / f"{inst}_attr_{total}_{alias}.json"


@contextmanager
def eager_attention():
    if torch.cuda.is_available():
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_mem_efficient=False, enable_math=True
        ):
            yield
    else:
        yield

def _bf16_supported_on(dev: str) -> bool:
    if not dev.startswith("cuda"):
        return False
    try:
        device = torch.device(dev)
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 8
    except Exception:
        try:
            return bool(torch.cuda.is_bf16_supported())
        except Exception:
            return False

def pick_dtype_for_device(dev: str):
    if dev.startswith("cuda"):
        return torch.bfloat16 if _bf16_supported_on(dev) else torch.float16
    return torch.float32


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def resolve_devices(requested: str) -> List[str]:
    """Resolve an explicit CLI device request to the model-pool devices."""
    if requested == "auto":
        if torch.cuda.device_count() > 0:
            requested = "cuda"
        elif _mps_available():
            requested = "mps"
        else:
            requested = "cpu"

    if requested == "cuda":
        count = torch.cuda.device_count()
        if count <= 0:
            raise RuntimeError("CUDA requested but no CUDA device is available")
        return [f"cuda:{idx}" for idx in range(count)]
    if requested == "mps":
        if not _mps_available():
            raise RuntimeError("MPS requested but no MPS device is available")
        # Some unsupported MPS operators can safely fall back during this pilot.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return ["mps"]
    if requested == "cpu":
        return ["cpu"]
    raise ValueError(f"Unsupported device request: {requested!r}")


def _effective_revision(obj: object) -> Optional[str]:
    config = getattr(obj, "config", None)
    value = getattr(config, "_commit_hash", None) if config is not None else None
    if value:
        return str(value)
    init_kwargs = getattr(obj, "init_kwargs", None)
    if isinstance(init_kwargs, Mapping):
        value = init_kwargs.get("_commit_hash")
        if value:
            return str(value)
        snapshots: Set[str] = set()
        for candidate_path in init_kwargs.values():
            if not isinstance(candidate_path, str):
                continue
            parts = Path(candidate_path).parts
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
        value = init_kwargs.get("revision")
        if value:
            return str(value)
    return None


def _attrib_scores_abl_or_grad(method: str, prompt: str, model, tokenizer, llm_attr, **extra) -> List[float]:
    if TextTokenInput is None:
        raise RuntimeError("Captum is required for abl/grad explanations; install requirements.txt")
    inp = TextTokenInput(prompt, tokenizer, skip_tokens=[1])
    if method == "grad":
        attr = llm_attr.attribute(inp, **extra)
    else:  # "abl"
        attr = llm_attr.attribute(inp)
    return attr.token_attr[0].tolist()

def _first_token_target_metadata(
    *,
    tokenizer,
    token_id: int,
    method: str,
    layer: int,
    head: int,
    head_selection: str,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {
        "objective": "first_generated_token",
        "generation_step": 0,
        "query_position": "last_prompt_token",
        "target_token_id": int(token_id),
        "target_token_text": str(tokenizer.decode([int(token_id)])),
        "attribution_method": method,
        "selected_layer": int(layer),
        "selected_head": int(head),
        "head_selection": head_selection,
    }
    metadata.update(dict(extra or {}))
    return metadata


def _normalised_head_attention(
    attentions,
    *,
    layer_idx: int,
    head_idx: int,
    src_len: int,
) -> torch.Tensor:
    if not isinstance(attentions, (list, tuple)) or not attentions:
        raise RuntimeError("model forward did not return per-layer attentions")
    try:
        layer = attentions[int(layer_idx)]
    except IndexError as error:
        raise RuntimeError(f"attention layer index out of range: {layer_idx}") from error
    if not isinstance(layer, torch.Tensor) or layer.ndim != 4:
        raise RuntimeError("expected attention tensor with shape (batch, head, query, key)")
    if head_idx < 0 or head_idx >= layer.size(1):
        raise RuntimeError(f"attention head index out of range: {head_idx}")
    # The final prompt query produces the logits for generation step 0.
    scores = torch.nan_to_num(layer[0, int(head_idx), -1, :src_len], 0.0)
    total = scores.sum()
    if torch.isfinite(total) and float(total) > 0.0:
        scores = scores / total
    return scores


def _qwen2_last_attention_projection(model):
    if str(getattr(model.config, "model_type", "")).lower() not in {
        "qwen2",
        "qwen2_moe",
    }:
        raise RuntimeError(
            "the corrected ATTN Eq. 9 adapter currently supports only Qwen2/Qwen2-MoE; "
            "use MechLight for confirmatory evaluation"
        )
    try:
        return model.model.layers[-1].self_attn.o_proj
    except (AttributeError, IndexError) as error:
        raise RuntimeError("unable to locate Qwen2 last-layer attention o_proj") from error


def _attrib_attn_from_encoded(model, input_ids, attention_mask=None):
    """Faithful Qwen2 Eq. 9 head selection for the first generated token."""

    projection = _qwen2_last_attention_projection(model)
    captured: List[torch.Tensor] = []

    def capture_projection_input(_module, args):
        if not captured:
            captured.append(args[0].detach())

    handle = projection.register_forward_pre_hook(capture_projection_input)
    try:
        with torch.no_grad():
            with eager_attention():
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_attentions=True,
                    use_cache=False,
                    return_dict=True,
                )
    finally:
        handle.remove()
    if not captured:
        raise RuntimeError("Qwen2 o_proj pre-hook did not capture an input")
    if not getattr(out, "attentions", None):
        raise RuntimeError("Qwen2 forward did not return attentions")
    last_attention = out.attentions[-1]
    if not isinstance(last_attention, torch.Tensor) or last_attention.ndim != 4:
        raise RuntimeError("unexpected Qwen2 last-layer attention shape")
    combined = captured[0]
    if combined.ndim != 3:
        raise RuntimeError("unexpected Qwen2 o_proj input shape")
    head_count = int(last_attention.size(1))
    combined_width = int(combined.size(-1))
    if combined_width % head_count:
        raise RuntimeError("Qwen2 o_proj width is not divisible by attention-head count")
    head_width = combined_width // head_count
    if not isinstance(projection, torch.nn.Linear):
        raise RuntimeError("Qwen2 o_proj must be torch.nn.Linear")
    weight = projection.weight.detach().float()
    if int(weight.size(1)) != combined_width:
        raise RuntimeError("Qwen2 o_proj weight/input width mismatch")

    candidate_id = int(torch.argmax(out.logits[0, -1].float()).item())
    unembedding = model.get_output_embeddings().weight[candidate_id].detach().float()
    vector = combined[0, -1].detach().float()
    contributions: List[torch.Tensor] = []
    direct_scores: List[torch.Tensor] = []
    for head_idx in range(head_count):
        start = head_idx * head_width
        end = start + head_width
        contribution = weight[:, start:end] @ vector[start:end]
        contributions.append(contribution)
        direct_scores.append(torch.dot(unembedding, contribution))
    reconstructed = torch.stack(contributions).sum(dim=0)
    projected = projection(vector.to(projection.weight.dtype)).detach().float()
    if projection.bias is not None:
        projected = projected - projection.bias.detach().float()
    reconstruction_error = float((reconstructed - projected).abs().max().item())
    tolerance = 1e-5 + 1e-4 * float(projected.abs().max().item())
    if reconstruction_error > tolerance:
        raise RuntimeError(
            f"Qwen2 per-head o_proj reconstruction failed: {reconstruction_error}"
        )
    selected_head = int(torch.argmax(torch.stack(direct_scores)).item())
    scores = _normalised_head_attention(
        out.attentions,
        layer_idx=len(out.attentions) - 1,
        head_idx=selected_head,
        src_len=int(input_ids.size(1)),
    )
    metadata = {
        "target_token_id": candidate_id,
        "selected_layer": len(out.attentions) - 1,
        "selected_head": selected_head,
        "head_selection": "qwen2_direct_logit_eq9",
        "selected_head_direct_logit": float(direct_scores[selected_head].item()),
        "head_reconstruction_max_abs_error": reconstruction_error,
    }
    return scores.detach().float().cpu().tolist(), metadata


def _attrib_attn(prompt: str, model, tokenizer) -> Tuple[List[float], Dict[str, Any]]:
    device = next(model.parameters()).device
    enc = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=TOKENIZATION_ADD_SPECIAL_TOKENS,
    ).to(device)
    scores, raw_metadata = _attrib_attn_from_encoded(
        model,
        enc["input_ids"],
        enc.get("attention_mask"),
    )
    metadata = _first_token_target_metadata(
        tokenizer=tokenizer,
        token_id=int(raw_metadata.pop("target_token_id")),
        method="attn",
        layer=int(raw_metadata.pop("selected_layer")),
        head=int(raw_metadata.pop("selected_head")),
        head_selection=str(raw_metadata.pop("head_selection")),
        extra=raw_metadata,
    )
    return scores, metadata

def _attrib_layer_head(
    prompt: str,
    model,
    tokenizer,
    layer_idx: int,
    head_idx: int,
    head_selection_metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[List[float], Dict[str, Any]]:
    device = next(model.parameters()).device
    enc = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=TOKENIZATION_ADD_SPECIAL_TOKENS,
    ).to(device)
    with torch.no_grad():
        with eager_attention():
            out = model(
                **enc,
                output_attentions=True,
                use_cache=False,
                return_dict=True,
            )
    src_len = enc["input_ids"].size(1)
    scores = _normalised_head_attention(
        out.attentions,
        layer_idx=layer_idx,
        head_idx=head_idx,
        src_len=src_len,
    )
    candidate_id = int(torch.argmax(out.logits[0, -1].float()).item())
    metadata = _first_token_target_metadata(
        tokenizer=tokenizer,
        token_id=candidate_id,
        method="mi",
        layer=layer_idx,
        head=head_idx,
        head_selection=MI_HEAD_SELECTION_METHOD,
        extra=head_selection_metadata,
    )
    return scores.detach().float().cpu().tolist(), metadata

def parse_head_info(s: str) -> Tuple[int, int]:
    import re
    m = re.fullmatch(r"L(\d+)H(\d+)", str(s).strip())
    if not m:
        raise ValueError(f"Cannot parse head spec: {s!r} (expected 'L<n>H<m>')")
    return int(m.group(1)), int(m.group(2))

def build_token_scores(tokens: List[str], scores: List[float]) -> List[Dict]:
    pairs = [{"idx": i, "token": t, "score": s} for i, (t, s) in enumerate(zip(tokens, scores))]
    return sorted(pairs, key=lambda x: x["score"], reverse=True)


DATASETS: Dict[str, Dict] = {
    "conflicting": {
        "folder": "conflicting_results_{a}{b}",
        "files": {"memory": "still_memory_file.csv", "context": "change_to_context_file.csv"},
    },
    "irrelevant": {
        "folder": "irrelevant_results_{a}{b}",
        "files": {
            "memory": ["irrelevant_only_pair_memory.csv", "irrelevant_only_memory.csv"],
            "irrel_ctx": ["irrelevant_only_pair_irrelevant_context.csv", "irrelevant_only_irrelctx.csv"],
        },
    },
    "double_conflicting": {
        "folder": "double_conflicting_results_{a}{b}",
        "files": {
            "context1": ["paired_context1_file.csv", "paired_context1.csv"],
            "context2": ["paired_context2_file.csv", "paired_context2.csv"],
        },
    },
    "double_conflicting_swap": {
        "folder": "double_conflicting_results_{a}{b}_swap",
        "files": {
            "context1": ["paired_context1_file_after_swap.csv", "paired_context1.csv"],
            "context2": ["paired_context2_file_after_swap.csv", "paired_context2.csv"],
        },
    },
    "mixed": {
        "folder": "mixed_results_{a}{b}",
        "files": {
            "orig_ctx": ["irrelevant_paired_orig_context_file.csv", "orig_irrel_origctx.csv"],
            "irrel_ctx": ["irrelevant_paired_irrelevant_context_file.csv", "orig_irrel_irrelctx.csv"],
        },
    },
    "irrelevant_swap": {
        "folder": "mixed_results_{a}{b}_swap",
        "files": {
            "orig_ctx": ["irrelevant_paired_reversed_orig_context_file.csv", "orig_irrel_origctx.csv"],
            "irrel_ctx": ["irrelevant_paired_reversed_irrelevant_context_file.csv", "orig_irrel_irrelctx.csv"],
        },
    },
}
METHOD_CHOICES = ["abl", "grad", "attn", "mi"]


def grad_params_for(device: str) -> dict:
    if not device.startswith("cuda"):
        return dict(n_steps=5, internal_batch_size=1)
    total_gib = torch.cuda.get_device_properties(device).total_memory / 1024**3
    if total_gib >= 70:
        return dict(n_steps=20, internal_batch_size=2)
    elif total_gib >= 40:
        return dict(n_steps=15, internal_batch_size=1)
    else:
        return dict(n_steps=10, internal_batch_size=1)

def init_gpu_pool(
    model_id: str,
    tokenizer,
    method: str,
    devices: Optional[Sequence[str]] = None,
    revision: Optional[str] = None,
    local_files_only: bool = False,
    trust_remote_code: bool = False,
):
    """Load one model per requested device (name retained for API compatibility)."""
    if devices is None:
        devices = resolve_devices("auto")
    if method in {"abl", "grad"} and FeatureAblation is None:
        raise RuntimeError("Captum is required for abl/grad explanations; install requirements.txt")

    models, attrs = {}, {}
    for dev in devices:
        dtype = pick_dtype_for_device(dev)
        model_kwargs: Dict[str, Any] = {
            "trust_remote_code": bool(trust_remote_code),
            "torch_dtype": dtype,
            "attn_implementation": "eager",
            "local_files_only": bool(local_files_only),
        }
        if revision is not None:
            model_kwargs["revision"] = revision
        try:
            m = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        except TypeError:
            model_kwargs.pop("attn_implementation", None)
            m = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
            if hasattr(m.config, "attn_implementation"):
                m.config.attn_implementation = "eager"
        m = m.to(dev).eval()

        if method == "abl":
            attrs[dev] = LLMAttribution(FeatureAblation(m), tokenizer)
        elif method == "grad":
            lig = LayerIntegratedGradients(m, m.get_input_embeddings())
            attrs[dev] = LLMGradientAttribution(lig, tokenizer)
        else:
            attrs[dev] = None
        models[dev] = m
    return models, attrs


def cli() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="LLM explanation generator (single pass + resume)")
    ap.add_argument("--model", required=True, help="HF model id (e.g., EleutherAI/pythia-6.9b)")
    ap.add_argument("--dataset", choices=list(DATASETS.keys()), required=True)
    ap.add_argument("--method", choices=METHOD_CHOICES, required=True)
    ap.add_argument("--data-root", default="./data", help="Root with <dataset>_results_* folders")
    ap.add_argument("--base-dataset", default="", help="optional base tag (fold/version)")
    ap.add_argument("--max-instance-number", type=int, default=2000)
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    ap.add_argument("--revision", default=None, help="Pinned model revision")
    ap.add_argument(
        "--tokenizer-revision",
        default=None,
        help="Pinned tokenizer revision (defaults to --revision)",
    )
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = cli()
    random.seed(args.seed)
    alias = args.model.split("/")[-1]
    spec = DATASETS[args.dataset]

    base_tag = f"_{args.base_dataset.split('.')[0]}" if args.base_dataset else ""
    folder = Path(args.data_root) / spec["folder"].format(a=alias, b=base_tag)


    frames: Dict[str, pd.DataFrame] = {}
    mi_heads: Dict[str, Optional[List[str]]] = {}
    mi_row_metadata: Dict[str, List[Dict[str, Any]]] = {}
    mi_selection_metadata: Dict[str, Dict[str, Any]] = {}

    for inst, entry in spec["files"].items():
        stems = entry if isinstance(entry, (list, tuple)) else [entry]
        fp = next((find_csv(folder, s) for s in stems if find_csv(folder, s)), None)
        if fp is None:
            print(f"[warn] CSV missing for {inst}: {stems}")
            continue
        try:
            df = pd.read_csv(fp)
            if df.empty:
                raise EmptyDataError()
        except EmptyDataError:
            print(f"[warn] {fp} empty; skip {inst}")
            continue


        mi_path = find_mi_csv_multi(fp.parent, stems)
        heads = None
        head_metadata: Dict[str, Any] = {}
        row_head_metadata: List[Dict[str, Any]] = []
        if args.method == "mi" and mi_path is None:
            raise RuntimeError(
                f"{inst}: --method mi requires a generated mi_score_*.csv next to {fp.name}"
            )
        if mi_path is not None:
            try:
                midf = pd.read_csv(mi_path)

                if any(c.lower().startswith("memory head") for c in midf.columns):
                    col = next(c for c in midf.columns if c.lower().startswith("memory head"))
                else:
                    col = next(c for c in midf.columns if c.lower().startswith("context head"))
                heads = midf[col].tolist()
                head_metadata = mi_head_selection_metadata(
                    midf,
                    source_path=mi_path,
                )
                if args.method == "mi":
                    validate_mi_head_selection_metadata(
                        head_metadata,
                        model_id=args.model,
                        model_revision_requested=args.revision,
                        tokenizer_revision_requested=(
                            args.tokenizer_revision or args.revision
                        ),
                        target_side=mi_target_side(args.dataset, inst),
                    )
                    row_head_metadata = mi_head_row_metadata(
                        midf,
                        head_metadata,
                        heads,
                        expected_prompts=[
                            build_prompt(args.dataset, source_row)
                            for _, source_row in df.iterrows()
                        ],
                    )
                print(f"[info] {inst}: loaded {sum(pd.notna(x) for x in heads)}/{len(heads)} MI heads from {mi_path.name}")
            except Exception as e:
                if args.method == "mi":
                    raise RuntimeError(f"MI file {mi_path} is unusable: {e}") from e
                print(f"[warn] MI file {mi_path} unreadable: {e}")

        frames[inst] = df
        mi_heads[inst] = heads
        mi_row_metadata[inst] = row_head_metadata
        mi_selection_metadata[inst] = head_metadata

    if not frames:
        raise RuntimeError(f"No CSVs found for dataset '{args.dataset}' in {folder}")


    cap = int(args.max_instance_number)
    for inst, df in list(frames.items()):
        if len(df) > cap:
            frames[inst] = df.head(cap)
            print(f"[info] capping {inst} to {cap}")

    # Tokenizer + model pool
    devices = resolve_devices(args.device)
    tokenizer_revision = args.tokenizer_revision or args.revision
    tokenizer_kwargs: Dict[str, Any] = {
        "trust_remote_code": bool(args.trust_remote_code),
        "local_files_only": bool(args.local_files_only),
    }
    if tokenizer_revision is not None:
        tokenizer_kwargs["revision"] = tokenizer_revision
    tok = AutoTokenizer.from_pretrained(args.model, **tokenizer_kwargs)
    tok.pad_token = tok.pad_token or tok.eos_token
    models, attrs = init_gpu_pool(
        args.model,
        tok,
        args.method,
        devices=devices,
        revision=args.revision,
        local_files_only=bool(args.local_files_only),
        trust_remote_code=bool(args.trust_remote_code),
    )
    cycle_devs = [*models.keys()]

    out_root = folder / args.method
    out_root.mkdir(parents=True, exist_ok=True)


    for inst, df in frames.items():
        latest = _latest_result_file(out_root, inst, alias)
        existing = _parse_existing_json(latest)
        validate_existing_explanation_run(
            existing,
            model_id=args.model,
            method=args.method,
            model_revision_requested=args.revision,
            tokenizer_revision_requested=tokenizer_revision,
            target_side=(
                mi_target_side(args.dataset, inst)
                if args.method == "mi"
                else None
            ),
            head_selection_metadata_expected=(
                mi_selection_metadata.get(inst)
                if args.method == "mi"
                else None
            ),
        )
        target = min(len(df), cap)
        source_rows = df.iloc[:target].to_dict(orient="records")
        completed = completed_source_indices(existing, args.dataset, source_rows)
        pending = [
            (source_index, row_dict)
            for source_index, row_dict in enumerate(source_rows)
            if source_index not in completed
        ]
        if not pending:
            print(f"[skip] {inst}: already have {len(completed)}/{target} source rows")
            continue

        print(f"▶ {inst}: have {len(completed)}/{target} source rows (need {len(pending)})")

        results: List[Dict] = []
        for source_index, row_dict in tqdm(pending, total=len(pending), desc=inst):
            row = pd.Series(row_dict)
            dev = cycle_devs[source_index % len(cycle_devs)]
            mdl, llm_attr = models[dev], attrs[dev]

            prompt = build_prompt(args.dataset, row)
            encoded = tok(
                prompt,
                return_tensors="pt",
                add_special_tokens=TOKENIZATION_ADD_SPECIAL_TOKENS,
            )
            tokens = tok.convert_ids_to_tokens(encoded.input_ids[0])
            target_metadata: Dict[str, Any] = {}

            if args.method == "mi":
                heads = mi_heads.get(inst)
                use_head = bool(
                    heads
                    and source_index < len(heads)
                    and pd.notna(heads[source_index])
                    and str(heads[source_index]).strip()
                )
                if not use_head:

                    if dev.startswith("cuda"):
                        torch.cuda.empty_cache()
                    continue
                L, H = parse_head_info(heads[source_index])
                if source_index >= len(mi_row_metadata.get(inst, [])):
                    raise RuntimeError(
                        f"MI head target provenance missing for {inst} row {source_index}"
                    )
                scores, target_metadata = _attrib_layer_head(
                    prompt,
                    mdl,
                    tok,
                    L,
                    H,
                    head_selection_metadata=mi_row_metadata[inst][source_index],
                )

            elif args.method == "attn":
                scores, target_metadata = _attrib_attn(prompt, mdl, tok)

            elif args.method == "grad":
                scores = _attrib_scores_abl_or_grad("grad", prompt, mdl, tok, llm_attr, **grad_params_for(dev))

            else:  # 'abl'
                scores = _attrib_scores_abl_or_grad("abl", prompt, mdl, tok, llm_attr)

            results.append(
                build_explanation_record(
                    source_index=source_index,
                    row=row,
                    dataset=args.dataset,
                    instance=inst,
                    model_id=args.model,
                    method=args.method,
                    prompt=prompt,
                    tokens=tokens,
                    scores=scores,
                    target_metadata=target_metadata,
                    model_revision_requested=args.revision,
                    model_revision_effective=_effective_revision(mdl),
                    tokenizer_name_or_path=str(
                        getattr(tok, "name_or_path", args.model)
                    ),
                    tokenizer_revision_requested=tokenizer_revision,
                    tokenizer_revision_effective=_effective_revision(tok),
                )
            )
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()

        if not results:
            if args.method == "mi":
                raise RuntimeError(
                    f"{inst}: MI attribution produced zero new records; "
                    "inspect head-selection failures"
                )
            print(f"[warn] {inst}: no new records produced; existing results left unchanged")
            continue

        merged = existing + results
        final_path = _build_result_fname(out_root, inst, len(merged), alias)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                dir=out_root,
                prefix=f".{final_path.name}.",
                suffix=".tmp",
                delete=False,
                encoding="utf-8",
            ) as tmp:
                tmp_path = Path(tmp.name)
                json.dump(merged, tmp, indent=2)
                tmp.flush()
                os.fsync(tmp.fileno())

            # Publish the complete new result first.  A crash before the
            # optional backup move leaves at least one resumable JSON artifact.
            os.replace(tmp_path, final_path)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink()
        if latest and latest != final_path:
            backup = latest.with_suffix(".bak")
            os.replace(latest, backup)

        print(f"✅ {inst}: wrote {len(results)} (total {len(merged)}) → {final_path.name}")

if __name__ == "__main__":
    main()
