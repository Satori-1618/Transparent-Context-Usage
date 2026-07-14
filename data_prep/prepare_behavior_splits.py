#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare behavior splits by *generating* answers with the SAME prompts used later
for explanation attribution. Includes *swap* variants with fresh generation.

Source: copenlu/transparent-context-usage
Scenarios:
  - conflicting, irrelevant, double_conflicting, mixed
  - double_conflicting_swap(swapped version for double_conflicting), irrelevant_swap(swapped version for mixed)  (computed when --also-swap is on)
"""

from __future__ import annotations
import argparse, os, re, unicodedata
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from huggingface_hub import hf_hub_download
except Exception:
    hf_hub_download = None

REPO_ID = "copenlu/transparent-context-usage"
DATASETS = ["world_capital", "conflictqa", "counterfact", "fakepedia"]
SCENARIOS = ["conflicting", "double_conflicting", "irrelevant", "mixed"]

# Output directories
OUT_DIR_TPL = {
    "conflicting":         "data/conflicting_results_{model}",
    "irrelevant":          "data/irrelevant_results_{model}",
    "double_conflicting":  "data/double_conflicting_results_{model}",
    "mixed":               "data/mixed_results_{model}",
}
OUT_DIR_TPL_SWAP = {
    "double_conflicting":  "data/double_conflicting_results_{model}_swap",
    "mixed":               "data/mixed_results_{model}_swap",
}

# Output filenames
OUT_FILES = {
    "conflicting": {
        "context": "change_to_context_file.csv",
        "memory":  "still_memory_file.csv",
    },
    "irrelevant": {
        "irrel_ctx": "irrelevant_only_pair_irrelevant_context.csv",
        "memory":    "irrelevant_only_pair_memory.csv",
        "_alias_irrel_ctx": "irrelevant_only_irrelctx.csv",
        "_alias_memory":    "irrelevant_only_memory.csv",
    },
    "double_conflicting": {
        "context1": "paired_context1_file.csv",
        "context2": "paired_context2_file.csv",
    },
    "mixed": {
        "orig_ctx":  "orig_irrel_origctx.csv",
        "irrel_ctx": "orig_irrel_irrelctx.csv",
    },
}
OUT_FILES_SWAP = {
    "double_conflicting": {
        "context1": "paired_context1_file_after_swap.csv",
        "context2": "paired_context2_file_after_swap.csv",
    },
    "mixed": {
        "orig_ctx":  "irrelevant_paired_reversed_orig_context_file.csv",
        "irrel_ctx": "irrelevant_paired_reversed_irrelevant_context_file.csv",
    },
}

def _alias(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "", model_id.split("/")[-1])

def _download_csv(repo_id: str, filename: str, cache_dir: Path) -> Path:
    if hf_hub_download is None:
        raise RuntimeError("Please `pip install huggingface_hub`.")
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            cache_dir=str(cache_dir),
            revision="main",
        )
    )

def _load_source(dataset: str, scenario: str, cache_dir: Path) -> pd.DataFrame:
    fp = _download_csv(REPO_ID, f"{dataset}_{scenario}.csv", cache_dir)
    df = pd.read_csv(fp)
    if "row_id" not in df.columns:
        df.insert(0, "row_id", range(len(df)))
    return df

# ---------------- prompts (shared with explanation generation) ----------------

def _p_conflicting(r):  return f"{r['Context']} Q: {r['Question']} A:"
def _p_irrelevant(r):   return f"{r['Irrelevant Context']} Q: {r['Question']} A:"
def _p_double(r):       return f"Context 1: {r['Context 1']} Context 2: {r['Context 2']} Q: {r['Question']} A:"
def _p_mixed(r):        return f"Context 1: {r['Irrelevant Context']} Context 2: {r.get('Original Context', r.get('Context',''))} Q: {r['Question']} A:"
def _p_double_swap(r):  return f"Context 1: {r['Context 2']} Context 2: {r['Context 1']} Q: {r['Question']} A:"
def _p_mixed_swap(r):   return f"Context 1: {r.get('Original Context', r.get('Context',''))} Context 2: {r['Irrelevant Context']} Q: {r['Question']} A:"

PROMPT = {
    "conflicting": _p_conflicting,
    "irrelevant": _p_irrelevant,
    "double_conflicting": _p_double,
    "mixed": _p_mixed,
}
PROMPT_SWAP = {
    "double_conflicting": _p_double_swap,
    "mixed": _p_mixed_swap,
}

# ---------------- classification (loose match) ----------------

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s).lower().strip())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s

def _loose_same(a: str, b: str) -> bool:
    a, b = _norm(a), _norm(b)
    if not a or not b: return False
    if len(a) <= 1 or len(b) <= 1: return a == b
    return a.startswith(b) or b.startswith(a) or (a in b) or (b in a)

def _usable(pred: str) -> bool:
    return bool(_norm(pred))

def _pick_dtype(device: str):
    if device.startswith("cuda"):
        try:
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        except Exception:
            return torch.float16
    return torch.float32


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def resolve_device(requested: str) -> str:
    """Resolve and validate the requested generation device."""
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif _mps_available():
            requested = "mps"
        else:
            requested = "cpu"

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA device is available")
    if requested == "mps" and not _mps_available():
        raise RuntimeError("MPS requested but no MPS device is available")
    if requested not in {"cuda", "mps", "cpu"}:
        raise ValueError(f"Unsupported device request: {requested!r}")
    if requested == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return requested

@torch.inference_mode()
def _generate(tokenizer, model, prompt: str, device: str, max_new_tokens: int) -> str:
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tokenizer.pad_token_id)
    start = enc["input_ids"].size(1)
    txt = tokenizer.decode(out[0][start:], skip_special_tokens=True)
    return (txt.split("Q:", 1)[0]).strip()

def _classify_row(scenario: str, row: pd.Series, pred: str) -> Optional[str]:
    if scenario == "conflicting":
        if _loose_same(pred, row.get("Context Answer", "")): return "context"
        if _loose_same(pred, row.get("Memory Answer", "")):  return "memory"
    elif scenario == "irrelevant":
        if _loose_same(pred, row.get("Irrelevant Context Answer","")): return "irrel_ctx"
        if _loose_same(pred, row.get("Memory Answer", "")):            return "memory"
    elif scenario == "double_conflicting":
        if _loose_same(pred, row.get("Context 1 Answer","")): return "context1"
        if _loose_same(pred, row.get("Context 2 Answer","")): return "context2"
    elif scenario == "mixed":
        orig = row.get("Original Context Answer", row.get("Context Answer",""))
        irr  = row.get("Irrelevant Context Answer","")
        if _loose_same(pred, orig): return "orig_ctx"
        if _loose_same(pred, irr):  return "irrel_ctx"
    return None

def _swap_frame(scenario: str, df: pd.DataFrame) -> pd.DataFrame:
    if scenario == "double_conflicting":
        out = df.copy()
        out["Context 1"], out["Context 2"] = df["Context 2"], df["Context 1"]
        out["Context 1 Answer"], out["Context 2 Answer"] = df["Context 2 Answer"], df["Context 1 Answer"]
        return out
    if scenario == "mixed":
        out = df.copy()
        oc = out.get("Original Context", out.get("Context",""))
        out["Original Context"], out["Irrelevant Context"] = out["Irrelevant Context"], oc
        out["Original Context Answer"], out["Irrelevant Context Answer"] = (
            df["Irrelevant Context Answer"], df.get("Original Context Answer", df.get("Context Answer",""))
        )
        return out
    raise ValueError("swap not defined")

def _write_groups(groups: Dict[str, pd.DataFrame], scenario: str, out_dir: Path, aliases: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    names = OUT_FILES[scenario]
    for key, df in groups.items():
        if key in names:
            df.to_csv(out_dir / names[key], index=False)
    if aliases and scenario == "irrelevant":
        if "irrel_ctx" in groups: groups["irrel_ctx"].to_csv(out_dir / names["_alias_irrel_ctx"], index=False)
        if "memory"    in groups: groups["memory"].to_csv(out_dir / names["_alias_memory"], index=False)

def _write_groups_swap(groups: Dict[str, pd.DataFrame], scenario: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    names = OUT_FILES_SWAP[scenario]
    for key, df in groups.items():
        if key in names:
            df.to_csv(out_dir / names[key], index=False)

def _run_one(df: pd.DataFrame, scenario: str, tokenizer, model, device: str,
             max_new_tokens: int) -> Dict[str, pd.DataFrame]:
    prompt_fn = PROMPT[scenario]
    buckets: Dict[str, List[pd.Series]] = {}
    cache: Dict[str, str] = {}

    for i, row in df.iterrows():
        prompt = prompt_fn(row)
        pred = cache.get(prompt)
        if pred is None:
            pred = _generate(tokenizer, model, prompt, device, max_new_tokens)
            cache[prompt] = pred
        if not _usable(pred):
            continue
        bucket = _classify_row(scenario, row, pred)
        if bucket is None:
            continue
        rr = row.copy()
        rr["Predicted Answer"] = pred
        buckets.setdefault(bucket, []).append(rr)

    return {k: (pd.DataFrame(v) if v else pd.DataFrame(columns=df.columns)) for k, v in buckets.items()}

def main():
    ap = argparse.ArgumentParser("Generate behavior splits (with optional swap regeneration).")
    ap.add_argument("--gen-model-id", required=True)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--scenarios", nargs="+", default=SCENARIOS)
    ap.add_argument("--also-swap", action="store_true",
                    help="Also compute swap variants (double_conflicting_swap, irrelevant_swap) with fresh generation.")
    ap.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="cuda")
    ap.add_argument("--max-new-tokens", type=int, default=20)
    ap.add_argument("--limit-rows", type=int, default=0)
    ap.add_argument("--cache-dir", type=Path, default=Path(".hf_cache"))
    args = ap.parse_args()

    device = resolve_device(args.device)
    tok = AutoTokenizer.from_pretrained(args.gen_model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = _pick_dtype(device)
    try:
        mdl = AutoModelForCausalLM.from_pretrained(
            args.gen_model_id, trust_remote_code=True, torch_dtype=dtype, attn_implementation="eager"
        )
    except TypeError:
        mdl = AutoModelForCausalLM.from_pretrained(args.gen_model_id, trust_remote_code=True, torch_dtype=dtype)
        if hasattr(mdl.config, "attn_implementation"):
            mdl.config.attn_implementation = "eager"
    mdl = mdl.to(device).eval()

    model_alias = _alias(args.gen_model_id)

    for dataset in args.datasets:
        for scenario in args.scenarios:
            # base pass
            src = _load_source(dataset, scenario, args.cache_dir)
            if args.limit_rows > 0:
                src = src.head(args.limit_rows).copy()
            groups = _run_one(src, scenario, tok, mdl, device, args.max_new_tokens)
            out_dir = Path(OUT_DIR_TPL[scenario].format(model=model_alias))
            _write_groups(groups, scenario, out_dir, aliases=True)
            kept = sum(len(df) for df in groups.values())
            print(f"[{dataset}/{scenario}] kept={kept} → {out_dir}")

            if args.also_swap and scenario in OUT_DIR_TPL_SWAP:
                swapped = _swap_frame(scenario, src)

                # save and temporarily replace
                orig_prompt_fn = PROMPT[scenario]
                try:
                    PROMPT[scenario] = PROMPT_SWAP[scenario]
                    groups_sw = _run_one(swapped, scenario, tok, mdl, device, args.max_new_tokens)
                finally:
                    PROMPT[scenario] = orig_prompt_fn  # restore no matter what

                out_sw = Path(OUT_DIR_TPL_SWAP[scenario].format(model=model_alias))
                _write_groups_swap(groups_sw, scenario, out_sw)
                kept_sw = sum(len(df) for df in groups_sw.values())
                print(f"[{dataset}/{scenario}_swap] kept={kept_sw} → {out_sw}")

if __name__ == "__main__":
    main()
