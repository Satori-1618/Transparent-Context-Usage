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
import argparse, json, math, random, tempfile, shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from pandas.errors import EmptyDataError
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM
from captum.attr import (
    FeatureAblation,
    LLMAttribution,
    LLMGradientAttribution,
    LayerIntegratedGradients,
    TextTokenInput,
)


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


def _attrib_scores_abl_or_grad(method: str, prompt: str, model, tokenizer, llm_attr, **extra) -> List[float]:
    inp = TextTokenInput(prompt, tokenizer, skip_tokens=[1])
    if method == "grad":
        attr = llm_attr.attribute(inp, **extra)
    else:  # "abl"
        attr = llm_attr.attribute(inp)
    return attr.token_attr[0].tolist()

def _attrib_attn(prompt: str, model, tokenizer) -> List[float]:
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        with eager_attention():
            out = model.generate(
                **enc,
                max_new_tokens=10,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                output_attentions=True,
                return_dict_in_generate=True,
            )
    src_len = enc["input_ids"].size(1)
    if not getattr(out, "attentions", None):
        return [0.0] * src_len
    step_block = out.attentions[-1]
    attn_last_layer = step_block[-1] if isinstance(step_block, (list, tuple)) else step_block[:, -1]
    per_head = attn_last_layer[0, :, 0, :src_len]
    head_mass = torch.nan_to_num(per_head, 0.0).sum(dim=1)
    best_h = int(torch.argmax(head_mass).item())
    scores = per_head[best_h]
    s = scores.sum()
    scores = scores / s if torch.isfinite(s) and float(s) > 0 else torch.nan_to_num(scores, 0.0)
    return scores.detach().float().cpu().tolist()

def _attrib_layer_head(prompt: str, model, tokenizer, layer_idx: int, head_idx: int) -> List[float]:
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        with eager_attention():
            out = model.generate(
                **enc,
                max_new_tokens=10,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                output_attentions=True,
                return_dict_in_generate=True,
            )
    src_len = enc["input_ids"].size(1)
    if not getattr(out, "attentions", None) or out.sequences.shape[1] <= src_len:
        return [0.0] * src_len
    token_block = out.attentions[-1]
    attn_layer = token_block[layer_idx] if isinstance(token_block, (list, tuple)) else token_block[:, layer_idx]
    scores = attn_layer[0, head_idx, 0, :src_len]
    scores = torch.nan_to_num(scores, 0.0)
    s = scores.sum()
    scores = scores / s if torch.isfinite(s) and float(s) > 0 else scores
    return scores.detach().float().cpu().tolist()

def parse_head_info(s: str) -> Tuple[int, int]:
    import re
    m = re.match(r"L(\d+)H(\d+)", str(s).strip())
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

def init_gpu_pool(model_id: str, tokenizer, method: str):

    if torch.cuda.device_count() == 0:
        dev = "cpu"
        try:
            m = AutoModelForCausalLM.from_pretrained(
                model_id, trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="eager"
            )
        except TypeError:
            m = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype=torch.float32)
            if hasattr(m.config, "attn_implementation"):
                m.config.attn_implementation = "eager"
        m = m.eval()
        return {dev: m}, {dev: None}

    models, attrs = {}, {}
    for idx in range(torch.cuda.device_count()):
        dev = f"cuda:{idx}"
        dtype = pick_dtype_for_device(dev)
        try:
            m = AutoModelForCausalLM.from_pretrained(
                model_id, trust_remote_code=True, torch_dtype=dtype, attn_implementation="eager"
            )
        except TypeError:
            m = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype=dtype)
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
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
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
        if mi_path is not None:
            try:
                midf = pd.read_csv(mi_path)

                if any(c.lower().startswith("memory head") for c in midf.columns):
                    col = next(c for c in midf.columns if c.lower().startswith("memory head"))
                else:
                    col = next(c for c in midf.columns if c.lower().startswith("context head"))
                heads = midf[col].tolist()
                print(f"[info] {inst}: loaded {sum(pd.notna(x) for x in heads)}/{len(heads)} MI heads from {mi_path.name}")
            except Exception as e:
                print(f"[warn] MI file {mi_path} unreadable: {e}")

        frames[inst] = df
        mi_heads[inst] = heads

    if not frames:
        raise RuntimeError(f"No CSVs found for dataset '{args.dataset}' in {folder}")


    cap = int(args.max_instance_number)
    for inst, df in list(frames.items()):
        if len(df) > cap:
            frames[inst] = df.head(cap)
            print(f"[info] capping {inst} to {cap}")

    # Tokenizer + model pool
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    devices = []
    if args.device == "cuda" and torch.cuda.device_count() > 0:
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    elif args.device in ("auto",) and torch.cuda.device_count() > 0:
        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    else:
        devices = ["cpu"]

    models, attrs = init_gpu_pool(args.model, tok, args.method)
    cycle_devs = [*models.keys()]

    out_root = folder / args.method
    out_root.mkdir(parents=True, exist_ok=True)


    for inst, df in frames.items():
        latest = _latest_result_file(out_root, inst, alias)
        existing = _parse_existing_json(latest)
        done = len(existing)
        target = min(len(df), cap)
        if done >= target:
            print(f"[skip] {inst}: already have {done}/{target}")
            continue

        df_rem = df.iloc[done:target].reset_index(drop=True)
        print(f"▶ {inst}: {done} → {target} (need {len(df_rem)})")

        results: List[Dict] = []
        for idx, row in enumerate(tqdm(df_rem.itertuples(index=False), total=len(df_rem), desc=inst)):

            dev = cycle_devs[(done + idx) % len(cycle_devs)]
            mdl, llm_attr = models[dev], attrs[dev]

            prompt = build_prompt(args.dataset, pd.Series(row._asdict()))
            tokens = tok.convert_ids_to_tokens(tok(prompt, return_tensors="pt").input_ids[0])

            if args.method == "mi":
                heads = mi_heads.get(inst)
                use_head = heads and (done + idx) < len(heads) and pd.notna(heads[done + idx])
                if not use_head:

                    if dev.startswith("cuda"):
                        torch.cuda.empty_cache()
                    continue
                L, H = parse_head_info(heads[done + idx])
                scores = _attrib_layer_head(prompt, mdl, tok, L, H)

            elif args.method == "attn":
                scores = _attrib_attn(prompt, mdl, tok)

            elif args.method == "grad":
                scores = _attrib_scores_abl_or_grad("grad", prompt, mdl, tok, llm_attr, **grad_params_for(dev))

            else:  # 'abl'
                scores = _attrib_scores_abl_or_grad("abl", prompt, mdl, tok, llm_attr)

            results.append({
                "prompt": prompt,
                "generated_token": get_answer(pd.Series(row._asdict())),
                "token_attributions": build_token_scores(tokens, scores),
            })
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()


        merged = existing + results
        with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".json") as tmp:
            json.dump(merged, tmp, indent=2)
            tmp_path = Path(tmp.name)

        final_path = _build_result_fname(out_root, inst, len(merged), alias)
        shutil.move(tmp_path, final_path)

        if latest:
            backup = latest.with_suffix(".bak")
            shutil.move(latest, backup)

        print(f"✅ {inst}: wrote {len(results)} (total {len(merged)}) → {final_path.name}")

if __name__ == "__main__":
    main()
