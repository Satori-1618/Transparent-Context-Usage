#!/usr/bin/env python3
"""
CLI wrapper for CSV-based MI head selection used by mi_heads/generate_heads.py.

It accepts the adapter's flags:
  --model HF_OR_TL_MODEL  (e.g. EleutherAI/pythia-6.9b)
  --dataset {conflicting, irrelevant, double_conflicting, double_conflicting_swap, mixed, irrelevant_swap}
  --input /path/to/input.csv    # per-row instances
  --out   /path/to/mi_score_*.csv
  --device {cuda,cpu}
  --batch-size N        # accepted for compatibility (per-row scoring here)
  --layers "spec"       # optional layer filter, e.g. "0-31" or "5,7-10"
  --topk K              # accepted for compatibility (unused; we output top-1)

It computes, for each row, the attention head (LxHy) that most increases the
logit difference in favor of the "positive" answer (context/original/context1)
or "negative" answer (memory/irrelevant/context2), depending on the output
filename and dataset, and writes a single-column CSV:
  - "Memory Head" (when the output filename indicates a memory file)
  - "Context Head" (otherwise)

This file lives alongside the legacy code but does NOT modify it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import pandas as pd
import einops
from fancy_einsum import einsum

from transformer_lens import HookedTransformer


# ------------------------- small utilities -------------------------

def _normalize_model_name_for_tl(name: str) -> str:
    """transformer_lens expects e.g. 'pythia-6.9b' not 'EleutherAI/pythia-6.9b'."""
    return name.split("/")[-1]

def _parse_layer_filter(spec: str, n_layers: int) -> set[int]:
    if not spec:
        return set(range(n_layers))
    keep: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a), int(b)
            keep.update(range(max(0, a), min(n_layers, b + 1)))
        else:
            k = int(part)
            if 0 <= k < n_layers:
                keep.add(k)
    return keep

def _format_head(layer: int, head: int) -> str:
    return f"L{int(layer)}H{int(head)}"

def _want_memory_col(out_path: Path) -> bool:
    """If output filename contains 'memory', we label the column 'Memory Head'."""
    return "memory" in out_path.name.lower()

def _pick_negative_head(out_path: Path, dataset: str) -> bool:
    """
    Decide whether to take the 'negative' head (favoring the second answer).
    Rules match the instance types used by generate_heads.py:

      conflicting:
        - memory → negative (by filename)
        - context → positive
      irrelevant:
        - memory → negative (by filename)
        - irrel_ctx → positive
      double_conflicting (+ _swap):
        - context2 → negative (by filename)
        - context1 → positive
      mixed:
        - irrel_ctx → negative (by filename contains 'irrel')
        - orig_ctx  → positive
      irrelevant_swap (mixed _swap):
        - reversed_irrelevant → negative
        - reversed_orig       → positive
    """
    name = out_path.name.lower()
    if "memory" in name:
        return True
    if dataset in ("double_conflicting", "double_conflicting_swap") and "context2" in name:
        return True
    if dataset in ("mixed", "irrelevant_swap") and ("irrel" in name or "irrelevant" in name):
        return True
    return False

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
        # After swap pass, CSV columns are already swapped; we keep normal C1/C2 order.
        prompt = f"Context 1: {row['Context 1']} Context 2: {row['Context 2']} Q: {q} A:"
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
               device: str, layers_keep: set[int]) -> tuple[tuple[int,int], tuple[int,int]]:
    """
    Compute (pos_head_lh, neg_head_lh) for a single row:
      - pos_head favors pos_ans over neg_ans (argmax over heads)
      - neg_head favors neg_ans over pos_ans (argmin over heads)
    """
    # 1) Build logit-diff direction from the *first* token of each answer.
    #    (matches the legacy pipeline convention)
    tok_pos = model.to_tokens(pos_ans)[0][1]  # first token after (implicit) BOS
    tok_neg = model.to_tokens(neg_ans)[0][1]
    answer_tokens = torch.tensor([[tok_pos, tok_neg]], device=device)
    answer_residual_dirs = model.tokens_to_residual_directions(answer_tokens)  # (1,2,d_model)
    logit_diff_dir = answer_residual_dirs[:, 0] - answer_residual_dirs[:, 1]  # (1,d_model)

    # 2) Run prompt and collect per-head results at final token of final layer
    tokens = model.to_tokens(prompt, prepend_bos=False).to(device)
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
    for l in range(L):
        if l not in layers_keep:
            pos_scores[l, :] = -1e9  # prevent selection
            neg_scores[l, :] = 1e9

    # 4) Select top-1 positive and negative head
    pos_idx = torch.argmax(pos_scores).item()
    neg_idx = torch.argmin(neg_scores).item()
    pos_l, pos_h = divmod(pos_idx, H)
    neg_l, neg_h = divmod(neg_idx, H)
    return (pos_l, pos_h), (neg_l, neg_h)

# ------------------------------- CLI --------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser("CSV MI-head selector (wrapper CLI).")
    parser.add_argument("--model", required=True, help="HF or TL model id (e.g., EleutherAI/pythia-6.9b)")
    parser.add_argument("--dataset", required=True,
                        choices=["conflicting", "irrelevant", "double_conflicting",
                                 "double_conflicting_swap", "mixed", "irrelevant_swap"])
    parser.add_argument("--input", dest="input_csv", required=True, help="Path to instance CSV")
    parser.add_argument("--out", dest="out_csv", required=True, help="Path to write mi_score_*.csv")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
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
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    model_name = _normalize_model_name_for_tl(args.model)
    device = args.device
    print(f"[wrapper] loading transformer_lens model: {model_name} on {device}", flush=True)
    model = HookedTransformer.from_pretrained(model_name, device=device)

    df = pd.read_csv(in_csv)
    if df.empty:
        colname = "Memory Head" if _want_memory_col(out_csv) else "Context Head"
        pd.DataFrame({colname: []}).to_csv(out_csv, index=False)
        print(f"[wrapper] empty input → wrote empty {out_csv.name}")
        return 0

    layers_keep = _parse_layer_filter(args.layers, model.cfg.n_layers)
    pick_neg = _pick_negative_head(out_csv, args.dataset)
    colname = "Memory Head" if _want_memory_col(out_csv) else "Context Head"

    heads: list[str] = []
    for idx, row in df.iterrows():
        try:
            prompt, pos_ans, neg_ans = _build_prompt_and_targets(row, args.dataset)
            (pos_l, pos_h), (neg_l, neg_h) = _score_one(prompt, pos_ans, neg_ans, model, device, layers_keep)
            head = _format_head(*( (neg_l, neg_h) if pick_neg else (pos_l, pos_h) ))
        except Exception as e:
            # Keep row count aligned; emit blank on failure
            head = ""
            print(f"[wrapper][row {idx}] error: {e}", file=sys.stderr)
        heads.append(head)

    pd.DataFrame({colname: heads}).to_csv(out_csv, index=False)
    print(f"[wrapper] wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
