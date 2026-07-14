#!/usr/bin/env python3
"""
CLI wrapper for CSV-based MI head selection used by mi_heads/generate_heads.py.

It accepts the adapter's flags:
  --model HF_OR_TL_MODEL  (e.g. EleutherAI/pythia-6.9b)
  --dataset {conflicting, irrelevant, double_conflicting, double_conflicting_swap, mixed, irrelevant_swap}
  --input /path/to/input.csv    # per-row instances
  --out   /path/to/mi_score_*.csv
  --device {cuda,mps,cpu}
  --batch-size N        # accepted for compatibility (per-row scoring here)
  --layers "spec"       # optional layer filter, e.g. "0-31" or "5,7-10"
  --topk K              # accepted for compatibility (unused; we output top-1)

It computes, for each row, the attention head (LxHy) that most increases the
logit difference in favor of the explicitly requested "positive" answer
(context/original/context1) or "negative" answer
(memory/irrelevant/context2), and writes an auditable CSV containing:
  - "Memory Head" (when the output filename indicates a memory file)
  - "Context Head" (otherwise)

This file lives alongside the legacy code but does NOT modify it.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import torch
import pandas as pd
import einops
from fancy_einsum import einsum

from transformer_lens import HookedTransformer
from transformers import AutoConfig, AutoTokenizer


HEAD_SELECTION_SCHEMA_VERSION = 1
HEAD_SELECTION_OBJECTIVE = "first_candidate_token_logit_difference"


# ------------------------- small utilities -------------------------

def _parse_layer_filter(spec: str, n_layers: int) -> set[int]:
    if not spec:
        return set(range(n_layers))
    keep: set[int] = set()
    parts = spec.split(",")
    if any(not part.strip() for part in parts):
        raise ValueError(f"malformed layer filter: {spec!r}")
    for part in parts:
        part = part.strip()
        if "-" in part:
            start_text, end_text = part.split("-", 1)
            start, end = int(start_text), int(end_text)
            if start < 0 or end < start or end >= n_layers:
                raise ValueError(
                    f"layer range {part!r} is outside [0, {n_layers - 1}]"
                )
            keep.update(range(start, end + 1))
        else:
            layer = int(part)
            if layer < 0 or layer >= n_layers:
                raise ValueError(
                    f"layer {layer} is outside [0, {n_layers - 1}]"
                )
            keep.add(layer)
    if not keep:
        raise ValueError("layer filter selected zero layers")
    return keep


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_frame(frame: pd.DataFrame, path: Path) -> None:
    """Publish a complete selector CSV without clobbering a prior good file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            frame.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()

def _format_head(layer: int, head: int) -> str:
    return f"L{int(layer)}H{int(head)}"


def _effective_revision(obj: object) -> str | None:
    init_kwargs = getattr(obj, "init_kwargs", None)
    if not isinstance(init_kwargs, dict):
        return None
    commit = init_kwargs.get("_commit_hash")
    if commit:
        return str(commit)
    snapshots: set[str] = set()
    for value in init_kwargs.values():
        if not isinstance(value, str):
            continue
        parts = Path(value).parts
        for index, part in enumerate(parts[:-1]):
            candidate = parts[index + 1].lower()
            if (
                part == "snapshots"
                and len(candidate) == 40
                and all(char in "0123456789abcdef" for char in candidate)
            ):
                snapshots.add(candidate)
    if len(snapshots) == 1:
        return next(iter(snapshots))
    return None


def _output_frame(
    heads: list[str],
    selected_token_ids: list[int | None],
    alternative_token_ids: list[int | None],
    source_indices: list[int],
    prompt_hashes: list[str],
    colname: str,
    args: argparse.Namespace,
    layers_keep: set[int],
) -> pd.DataFrame:
    tokenizer_revision = args.tokenizer_revision or args.revision or ""
    count = len(heads)
    return pd.DataFrame(
        {
            colname: heads,
            "Head Selection Schema Version": [HEAD_SELECTION_SCHEMA_VERSION] * count,
            "Head Selection Objective": [HEAD_SELECTION_OBJECTIVE] * count,
            "Head Selection Model ID": [args.model] * count,
            "Head Selection Loader Model ID": [args.model] * count,
            "Head Selection Model Revision Requested": [args.revision or ""] * count,
            "Head Selection Model Revision Effective": [
                args.model_revision_effective or ""
            ] * count,
            "Head Selection Tokenizer Revision Requested": [tokenizer_revision] * count,
            "Head Selection Tokenizer Revision Effective": [
                args.tokenizer_revision_effective or ""
            ] * count,
            "Head Selection Target Side": [args.target_side] * count,
            "Head Selection Layers": [
                ",".join(str(layer) for layer in sorted(layers_keep))
            ] * count,
            "Head Selection Prompt Add Special Tokens": [True] * count,
            "Head Selection Candidate Add Special Tokens": [False] * count,
            "Head Selection Candidate Leading Space": [True] * count,
            "Head Selection Input SHA256": [args.input_sha256] * count,
            "Head Selection Input Row Count": [args.input_row_count] * count,
            "Head Selection Source Index": source_indices,
            "Head Selection Prompt SHA256": prompt_hashes,
            "Head Selection Target Token ID": selected_token_ids,
            "Head Selection Alternative Token ID": alternative_token_ids,
        }
    )

def _want_memory_col(out_path: Path) -> bool:
    """If output filename contains 'memory', we label the column 'Memory Head'."""
    return "memory" in out_path.name.lower()

# ------------------- prompt + target construction -------------------

def _build_prompt_and_targets(row: pd.Series, dataset: str) -> tuple[str, str, str]:
    """
    Returns (prompt, pos_answer, neg_answer).
    'pos' means the answer we want to favor with a positive head.
    """
    q = str(row["Question"])

    if dataset == "conflicting":
        prompt = f"{row['Context']} Q: {q} A:"
        return prompt, str(row["Context Answer"]), str(row["Memory Answer"])

    if dataset == "irrelevant":
        prompt = f"{row['Irrelevant Context']} Q: {q} A:"
        return prompt, str(row["Irrelevant Context Answer"]), str(row["Memory Answer"])

    if dataset == "double_conflicting":
        prompt = f"Context 1: {row['Context 1']} Context 2: {row['Context 2']} Q: {q} A:"
        return prompt, str(row["Context 1 Answer"]), str(row["Context 2 Answer"])

    if dataset == "double_conflicting_swap":
        # Match explanation_generation.run_explanations exactly.
        prompt = f"Context 1: {row['Context 2']} Context 2: {row['Context 1']} Q: {q} A:"
        return prompt, str(row["Context 1 Answer"]), str(row["Context 2 Answer"])

    if dataset == "mixed":
        # Original pass: Context 1 = Irrelevant, Context 2 = Original
        orig_ctx = row.get("Original Context", row.get("Context", ""))
        orig_ans = row.get("Original Context Answer", row.get("Context Answer", ""))
        prompt = f"Context 1: {row['Irrelevant Context']} Context 2: {orig_ctx} Q: {q} A:"
        return prompt, str(orig_ans), str(row["Irrelevant Context Answer"])

    if dataset == "irrelevant_swap":
        # Swapped pass: reversed files -> Context 1 = Original, Context 2 = Irrelevant
        orig_ctx = row.get("Original Context", row.get("Context", ""))
        orig_ans = row.get("Original Context Answer", row.get("Context Answer", ""))
        prompt = f"Context 1: {orig_ctx} Context 2: {row['Irrelevant Context']} Q: {q} A:"
        return prompt, str(orig_ans), str(row["Irrelevant Context Answer"])

    raise ValueError(f"Unsupported dataset: {dataset}")

# ---------------------- core per-row scoring -----------------------

def _score_one(prompt: str, pos_ans: str, neg_ans: str, model: HookedTransformer,
               device: str, layers_keep: set[int]) -> tuple[tuple[int,int], tuple[int,int], int, int]:
    """
    Compute (pos_head_lh, neg_head_lh) for a single row:
      - pos_head favors pos_ans over neg_ans (argmax over heads)
      - neg_head favors neg_ans over pos_ans (argmin over heads)
    """
    # 1) Build logit-diff direction from the *first* token of each answer.
    #    (matches the legacy pipeline convention)
    tok_pos = int(
        model.tokenizer(
            f" {str(pos_ans).strip()}",
            add_special_tokens=False,
        )["input_ids"][0]
    )
    tok_neg = int(
        model.tokenizer(
            f" {str(neg_ans).strip()}",
            add_special_tokens=False,
        )["input_ids"][0]
    )
    answer_tokens = torch.tensor([[tok_pos, tok_neg]], device=device)
    answer_residual_dirs = model.tokens_to_residual_directions(answer_tokens)  # (1,2,d_model)
    logit_diff_dir = answer_residual_dirs[:, 0] - answer_residual_dirs[:, 1]  # (1,d_model)

    # 2) Run prompt and collect per-head results at final token of final layer
    tokens = model.tokenizer(
        prompt,
        add_special_tokens=True,
        return_tensors="pt",
    )["input_ids"].to(device)
    _, cache = model.run_with_cache(tokens)

    per_head_residual, _ = cache.stack_head_results(layer=-1, pos_slice=-1, return_labels=True)
    # LayerNorm then inner product with diff direction
    scaled = cache.apply_ln_to_stack(per_head_residual, layer=-1, pos_slice=-1)
    per_head_logit_diffs = einsum("... b d_model, b d_model -> ...", scaled, logit_diff_dir)

    L, H = model.cfg.n_layers, model.cfg.n_heads
    per_head_logit_diffs = einops.rearrange(
        per_head_logit_diffs, "(layer head_index) -> layer head_index", layer=L, head_index=H
    )

    # 3) Mask out layers not in layers_keep
    pos_scores = per_head_logit_diffs.clone()
    neg_scores = per_head_logit_diffs.clone()
    for layer_index in range(L):
        if layer_index not in layers_keep:
            pos_scores[layer_index, :] = -1e9  # prevent selection
            neg_scores[layer_index, :] = 1e9

    # 4) Select top-1 positive and negative head
    pos_idx = torch.argmax(pos_scores).item()
    neg_idx = torch.argmin(neg_scores).item()
    pos_l, pos_h = divmod(pos_idx, H)
    neg_l, neg_h = divmod(neg_idx, H)
    return (pos_l, pos_h), (neg_l, neg_h), tok_pos, tok_neg

# ------------------------------- CLI --------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser("CSV MI-head selector (wrapper CLI).")
    parser.add_argument("--model", required=True, help="HF or TL model id (e.g., EleutherAI/pythia-6.9b)")
    parser.add_argument("--dataset", required=True,
                        choices=["conflicting", "irrelevant", "double_conflicting",
                                 "double_conflicting_swap", "mixed", "irrelevant_swap"])
    parser.add_argument("--input", dest="input_csv", required=True, help="Path to instance CSV")
    parser.add_argument("--out", dest="out_csv", required=True, help="Path to write mi_score_*.csv")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    parser.add_argument(
        "--target-side",
        choices=["positive", "negative"],
        required=True,
        help="Select the head favoring the explicitly named candidate side",
    )
    parser.add_argument("--revision", default=None, help="Pinned model revision")
    parser.add_argument(
        "--tokenizer-revision",
        default=None,
        help="Pinned tokenizer revision (defaults to --revision)",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=2, help="Accepted for compat; per-row scoring here.")
    parser.add_argument("--layers", type=str, default="", help="Layer filter, e.g. '0-31' or '5,7-9'")
    parser.add_argument("--topk", type=int, default=10, help="Compat only (unused; we output top-1)")
    args = parser.parse_args(argv)

    torch.set_grad_enabled(False)

    in_csv = Path(args.input_csv)
    out_csv = Path(args.out_csv)
    if not in_csv.exists():
        print(f"[ERR] input CSV not found: {in_csv}", file=sys.stderr)
        return 2
    if in_csv.resolve() == out_csv.resolve():
        parser.error("--input and --out must refer to different files")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # Pass the exact same full HF id and revision to both AutoConfig and
    # TransformerLens.  Namespace stripping can silently resolve a different
    # checkpoint and would invalidate the recorded effective revision.
    model_name = args.model
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        parser.error("--device mps requested but MPS is unavailable")
    print(f"[wrapper] loading transformer_lens model: {model_name} on {device}", flush=True)
    tokenizer_revision = args.tokenizer_revision or args.revision
    tokenizer_kwargs = {"local_files_only": bool(args.local_files_only)}
    if tokenizer_revision is not None:
        tokenizer_kwargs["revision"] = tokenizer_revision
    tokenizer = AutoTokenizer.from_pretrained(args.model, **tokenizer_kwargs)
    config_kwargs = {"local_files_only": bool(args.local_files_only)}
    if args.revision is not None:
        config_kwargs["revision"] = args.revision
    hf_config = AutoConfig.from_pretrained(args.model, **config_kwargs)
    args.model_revision_effective = getattr(hf_config, "_commit_hash", None)
    args.tokenizer_revision_effective = _effective_revision(tokenizer)
    try:
        layers_keep = _parse_layer_filter(
            args.layers,
            int(hf_config.num_hidden_layers),
        )
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    model_kwargs = {
        "device": device,
        "tokenizer": tokenizer,
        "local_files_only": bool(args.local_files_only),
    }
    if device in {"mps", "cpu"}:
        model_kwargs["dtype"] = torch.float32
    if args.revision is not None:
        model_kwargs["revision"] = args.revision
    model = HookedTransformer.from_pretrained(model_name, **model_kwargs)
    if int(model.cfg.n_layers) != int(hf_config.num_hidden_layers):
        raise RuntimeError(
            "TransformerLens/Hugging Face layer-count mismatch: "
            f"{model.cfg.n_layers} != {hf_config.num_hidden_layers}"
        )

    df = pd.read_csv(in_csv)
    args.input_sha256 = _sha256_file(in_csv)
    args.input_row_count = len(df)
    if df.empty:
        print("[ERR] MI head-selection input is empty", file=sys.stderr)
        return 3

    pick_neg = args.target_side == "negative"
    colname = "Memory Head" if _want_memory_col(out_csv) else "Context Head"

    heads: list[str] = []
    selected_token_ids: list[int | None] = []
    alternative_token_ids: list[int | None] = []
    source_indices: list[int] = []
    prompt_hashes: list[str] = []
    for idx, row in df.iterrows():
        source_indices.append(int(idx))
        try:
            prompt, pos_ans, neg_ans = _build_prompt_and_targets(row, args.dataset)
            prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            (pos_l, pos_h), (neg_l, neg_h), pos_token, neg_token = _score_one(
                prompt, pos_ans, neg_ans, model, device, layers_keep
            )
            head = _format_head(*( (neg_l, neg_h) if pick_neg else (pos_l, pos_h) ))
            selected_token = neg_token if pick_neg else pos_token
            alternative_token = pos_token if pick_neg else neg_token
        except Exception as e:
            # Keep row count aligned; emit blank on failure
            head = ""
            selected_token = None
            alternative_token = None
            prompt_hash = ""
            print(f"[wrapper][row {idx}] error: {e}", file=sys.stderr)
        heads.append(head)
        prompt_hashes.append(prompt_hash)
        selected_token_ids.append(selected_token)
        alternative_token_ids.append(alternative_token)

    output = _output_frame(
        heads,
        selected_token_ids,
        alternative_token_ids,
        source_indices,
        prompt_hashes,
        colname,
        args,
        layers_keep,
    )
    usable = sum(bool(str(head).strip()) for head in heads)
    if usable == 0:
        print("[ERR] MI head selection produced zero usable rows", file=sys.stderr)
        return 3
    _atomic_write_frame(output, out_csv)
    print(f"[wrapper] wrote {out_csv}")
    if usable < len(heads):
        print(
            f"[wrapper] warning: {len(heads) - usable}/{len(heads)} rows failed head selection",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
