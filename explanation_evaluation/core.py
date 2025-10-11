#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import json, math, re, unicodedata, collections
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from transformers import AutoTokenizer



DUAL = {
    "double_conflicting": (
        "data/double_conflicting_results_{model}/{method}",
        "context1_attr_*_{model}.json",
        "context2_attr_*_{model}.json",
        ("context1", "context2"),
    ),
    "double_conflicting_swap": (
        "data/double_conflicting_results_{model}_swap/{method}",
        "context1_attr_*_{model}.json",
        "context2_attr_*_{model}.json",
        ("context1", "context2"),
    ),
    "mixed": (
        "data/mixed_results_{model}/{method}",
        "orig_ctx_attr_*_{model}.json",
        "irrel_ctx_attr_*_{model}.json",
        ("orig_ctx", "irrel_ctx"),
    ),
    "irrelevant_swap": (
        "data/mixed_results_{model}_swap/{method}",
        "orig_ctx_attr_*_{model}.json",
        "irrel_ctx_attr_*_{model}.json",
        ("orig_ctx", "irrel_ctx"),
    ),
}
SINGLE = {
    "conflicting": (
        "data/conflicting_results_{model}/{method}",
        "context_attr_*_{model}.json",
        "memory_attr_*_{model}.json",
        ("context", "memory"),
    ),
    "irrelevant": (
        "data/irrelevant_results_{model}/{method}",
        "irrel_ctx_attr_*_{model}.json",
        "memory_attr_*_{model}.json",
        ("irrel_ctx", "memory"),
    ),
}

CSV_MAP = {
    "conflicting": {"context": "change_to_context_file.csv", "memory": "still_memory_file.csv"},
    "irrelevant": {
        "irrel_ctx": ["irrelevant_only_pair_irrelevant_context.csv", "irrelevant_only_irrelctx.csv"],
        "memory":    ["irrelevant_only_pair_memory.csv", "irrelevant_only_memory.csv"],
    },
    "double_conflicting": {"context1": "paired_context1_file.csv", "context2": "paired_context2_file.csv"},
    "double_conflicting_swap": {"context1": "paired_context1_file_after_swap.csv", "context2": "paired_context2_file_after_swap.csv"},
    "mixed": {"orig_ctx": "orig_irrel_origctx.csv", "irrel_ctx": "orig_irrel_irrelctx.csv"},
    "irrelevant_swap": {"orig_ctx": "irrelevant_paired_reversed_orig_context_file.csv", "irrel_ctx": "irrelevant_paired_reversed_irrelevant_context_file.csv"},
}

def _pick_latest(glob_iter):
    files = list(glob_iter)
    if not files: return None
    def numkey(p: Path):
        m = re.search(r"_(\d+)_", p.name)
        return int(m.group(1)) if m else -1
    return max(files, key=numkey)



def resolve(flag: str, model: str, method: str, base_dataset: str = ""):
    """
    Return (fileA_path, fileB_path, group_labels, is_paired).
    base_dataset is optional; if provided it will be inserted as _<alias>
    in result folder names (…_results_<model>_<base>).
    """
    from pathlib import Path
    import re

    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", Path(model).name)
    base_tag = f"_{base_dataset.split('.')[0]}" if base_dataset else ""


    DUAL = {
        "double_conflicting": (
            "data/double_conflicting_results_{model}{base}/{method}",
            "context1_attr_*_{model}.json",
            "context2_attr_*_{model}.json",
            ("context1", "context2"),
        ),
        "double_conflicting_swap": (
            "data/double_conflicting_results_{model}{base}_swap/{method}",
            "context1_attr_*_{model}.json",
            "context2_attr_*_{model}.json",
            ("context1", "context2"),
        ),
        "mixed": (
            "data/mixed_results_{model}{base}/{method}",
            "orig_ctx_attr_*_{model}.json",
            "irrel_ctx_attr_*_{model}.json",
            ("orig_ctx", "irrel_ctx"),
        ),
        "irrelevant_swap": (
            "data/mixed_results_{model}{base}_swap/{method}",
            "orig_ctx_attr_*_{model}.json",
            "irrel_ctx_attr_*_{model}.json",
            ("orig_ctx", "irrel_ctx"),
        ),
    }
    SINGLE = {
        "conflicting": (
            "data/conflicting_results_{model}{base}/{method}",
            "context_attr_*_{model}.json",
            "memory_attr_*_{model}.json",
            ("context", "memory"),
        ),
        "irrelevant": (
            "data/irrelevant_results_{model}{base}/{method}",
            "irrel_ctx_attr_*_{model}.json",
            "memory_attr_*_{model}.json",
            ("irrel_ctx", "memory"),
        ),
    }

    def _pick_latest(paths):
        files = list(paths)
        if not files:
            return None
        import re
        def numkey(p):
            m = re.search(r"_(\d+)_", p.name)
            return int(m.group(1)) if m else -1
        return max(files, key=numkey)

    if flag in DUAL:
        root_tpl, pa, pb, groups = DUAL[flag]
        is_paired = True
    elif flag in SINGLE:
        root_tpl, pa, pb, groups = SINGLE[flag]
        is_paired = False
    else:
        raise ValueError(f"Unknown dataset flag: {flag}")

    root = Path(root_tpl.format(model=slug, base=base_tag, method=method))
    fA = _pick_latest(root.glob(pa.format(model=slug)))
    fB = _pick_latest(root.glob(pb.format(model=slug)))
    if not (fA and fB):
        raise FileNotFoundError(
            f"Attribution files not found in {root} "
            f"(patterns: {pa.format(model=slug)}, {pb.format(model=slug)})"
        )
    return fA, fB, groups, is_paired


def _side_of(name: str) -> str:
    m = re.match(r"(context1|context2|orig_ctx|irrel_ctx|context|memory)_", name)
    if not m: raise ValueError(f"cannot detect side: {name}")
    return m.group(1)



class AttrX:
    MARKERS="Ġ▁Ċ▏"; canon=staticmethod(lambda t:t.lstrip(AttrX.MARKERS))
    _tok:dict[str,Any]={}

    def __init__(self, model_id: str): self.model_id = model_id

    @classmethod
    def _cached_tok(cls, name: str):
        if name not in cls._tok:
            cls._tok[name] = AutoTokenizer.from_pretrained(name, use_fast=True, trust_remote_code=True)
        return cls._tok[name]

    def tok(self): return self._cached_tok(self.model_id)

    @staticmethod
    def _norm(s: str) -> str:
        nf = unicodedata.normalize("NFKD", s.lower())
        nf = "".join(c for c in nf if not unicodedata.combining(c))
        return re.sub(r"[^a-z0-9]+", "", nf)

    def _answers(self, raw):
        mapping=[("context_answer","context"),("memory_answer","memory"),
                 ("context1_answer","context1"),("context2_answer","context2"),
                 ("orig_ctx_answer","orig_ctx"),("irrel_ctx_answer","irrel_ctx")]
        return [(seg,raw[f]) for f,seg in mapping if f in raw and raw[f]]

    def _gold(self, ans, toks):
        import collections
        gold = collections.defaultdict(list)
        if not ans: return gold
        canon_prompt = [self._norm(self.canon(t)) for t in toks]
        for seg, answer_text in ans:
            ans_toks = [self._norm(self.canon(t)) for t in self.tok().tokenize(answer_text) if self.canon(t)]
            if not ans_toks: continue
            grams=set()
            n=len(ans_toks)
            for i in range(n):
                s=""
                for j in range(i,n):
                    s+=ans_toks[j]; grams.add(s)
            grams.add(self._norm(answer_text))
            for idx, ctok in enumerate(canon_prompt, 1):
                if ctok and ctok in grams:
                    gold[seg].append(idx)
        return gold

    def _label_segments(self, toks: List[str], prompt: str, paired: bool, tok, orig_idx: List[int]):
        import re
        spans=[]
        fallback=False
        if paired:
            ctx=list(re.finditer(r"Context\s*[12]\s*:", prompt, flags=re.I))
            q=re.search(r"\bQ\s*:", prompt, flags=re.I)
            a=re.search(r"\bA\s*:", prompt, flags=re.I)
            if len(ctx)==2 and q:
                ctx.sort(key=lambda m:m.start())
                spans=[("context1", ctx[0].end(), ctx[1].start()),
                       ("context2", ctx[1].end(), q.start()),
                       ("question", q.end(), (a.start() if a else len(prompt)))]
            else:
                fallback=True
        else:
            q=re.search(r"\bQ\s*:", prompt, flags=re.I)
            a=re.search(r"\bA\s*:", prompt, flags=re.I)
            if q:
                spans=[("context",0,q.end()), ("question", q.end(), (a.start() if a else len(prompt)))]
            else:
                fallback=True

        offs = tok.encode_plus(prompt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        if not offs or max(orig_idx) >= len(offs):
            lab="context1" if paired else "context"
            return [lab]*len(toks), True
        seg_all=[]
        for (char_lo,_), _ in zip(offs, toks):
            lab="other"
            for name, lo, hi in spans:
                if lo <= char_lo < hi: lab=name; break
            seg_all.append(lab)
        seg_sorted=[seg_all[i] for i in orig_idx]
        return seg_sorted, fallback

    def process(self, raw, *, paired: bool):
        tok = self.tok()


        items = raw.get("token_attributions")
        if items:
            idx = [it.get("idx", it.get("index")) for it in items]
            toks = [it["token"] for it in items]
            scr = [float(it["score"]) for it in items]
        else:

            full = tok.tokenize(raw["prompt"])
            idx = list(range(len(full)))
            toks = full[:]
            scr = [0.0] * len(full)
            for it in raw.get("influential_tokens", []):
                j = it.get("idx", it.get("index"))
                if j is not None and 0 <= j < len(full):
                    toks[j] = it["token"]
                    scr[j] = float(it["score"])


        triples = sorted(zip(idx, toks, scr), key=lambda z: z[2], reverse=True)
        if triples:
            orig_idx, toks, scr = zip(*triples)
            orig_idx = list(orig_idx)
            toks = list(toks)
            scr = list(scr)
        else:
            orig_idx, toks, scr = [], [], []

        # Global 1-based rank in score-desc order
        pos_rank = list(range(1, len(toks) + 1))

        # Normalise
        m = max((abs(s) for s in scr), default=0.0) or 1.0
        scr = [float(s) / m for s in scr]

        prompt = raw.get("prompt", "")


        try:
            offs = tok.encode_plus(
                prompt, add_special_tokens=False, return_offsets_mapping=True
            )["offset_mapping"]
            if orig_idx and max(orig_idx) < len(offs):
                char_pos = [offs[i][0] for i in orig_idx]
            else:
                char_pos = list(range(len(toks)))
        except Exception:
            char_pos = list(range(len(toks)))


        lbl = self._label_segments(toks, prompt, paired, tok, orig_idx)
        used_fb, spans = False, []
        if isinstance(lbl, tuple):
            if len(lbl) == 3:
                segs, used_fb, spans = lbl
            elif len(lbl) == 2:
                segs, used_fb = lbl
            elif len(lbl) == 1:
                segs = lbl[0]
            else:
                segs = lbl[0]
        else:
            segs = lbl


        gold = self._gold(self._answers(raw), toks)


        keep = [i for i, g in enumerate(segs) if g != "other"]
        ranks_no = list(range(1, len(keep) + 1)) if keep else []


        return {
            "tokens": toks,
            "scores": scr,
            "pos_rank": pos_rank,
            "segment": segs,
            "prompt": prompt,
            "golden_positions": gold,
            "char_pos": char_pos,
            "_used_fallback": used_fb,
            "spans": spans,

            "keep_idx": keep,
            "ranks_no": ranks_no,
        }


def _load_json_dump(path: Path) -> List[dict]:
    txt = path.read_text().strip()
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, list) else [obj]
    except json.JSONDecodeError:
        return [json.loads(line) for line in txt.splitlines() if line.strip()]

def _first_existing(root: Path, cand):
    names = cand if isinstance(cand, (list, tuple)) else [cand]
    for n in names:
        fp = root / n
        if fp.is_file(): return fp
    return None

def make_loader(flag: str, extractor: AttrX):
    csv_cache = {}
    def _csv(side: str, pjson: Path):
        key=(flag, side)
        if key in csv_cache: return csv_cache[key]
        root = pjson.parent.parent
        cand = CSV_MAP[flag][side]
        fp = _first_existing(root, cand)
        if fp is None:
            raise FileNotFoundError(f"CSV not found for {flag}:{side} under {root}")
        df = pd.read_csv(fp)
        csv_cache[key]=(df, fp)
        return df, fp

    def _inject_answers(flag: str, side: str, raw: dict, row: pd.Series):

        if flag == "conflicting":
            raw["context_answer"] = row.get("Context Answer","")
            raw["memory_answer"]  = row.get("Memory Answer","")
        elif flag == "irrelevant":
            raw["irrel_ctx_answer"] = row.get("Irrelevant Context Answer","")
            raw["memory_answer"]    = row.get("Memory Answer","")
        elif flag.startswith("double_conflicting"):
            raw["context1_answer"] = row.get("Context 1 Answer","")
            raw["context2_answer"] = row.get("Context 2 Answer","")
        elif flag.startswith("mixed"):
            oc = row.get("Original Context Answer", row.get("Context Answer",""))
            raw["orig_ctx_answer"]  = oc
            raw["irrel_ctx_answer"] = row.get("Irrelevant Context Answer","")

    def loader(jpath: Path):
        side = _side_of(jpath.name)
        rows = _load_json_dump(jpath)
        df, csv_fp = _csv(side, jpath)
        df = df.iloc[:len(rows)].reset_index(drop=True)
        paired = flag in DUAL

        out=[]
        for i, raw in enumerate(rows):
            row = df.iloc[i]
            _inject_answers(flag, side, raw, row)
            rec = extractor.process(raw, paired=paired)
            if flag == "mixed":
                rec["segment"] = ["irrel_ctx" if s=="context1" else "orig_ctx" if s=="context2" else s
                                  for s in rec["segment"]]
            elif flag == "irrelevant_swap":
                rec["segment"] = ["orig_ctx" if s=="context1" else "irrel_ctx" if s=="context2" else s
                                  for s in rec["segment"]]
            elif flag == "irrelevant":
                rec["segment"] = ["irrel_ctx" if s=="context" else s for s in rec["segment"]]
            out.append(rec)
        return out
    return loader


class Metric:
    def __init__(self, topk: List[int] = None):
        if topk is None: topk=[3,5,9,10,15]
        self.topk=list(dict.fromkeys(topk))

    @staticmethod
    def _mean(xs): return float(np.nanmean(xs)) if xs else float("nan")

    def _filter_seg_no(self, rec, seg: str):
        G = rec["segment"]; S = rec["scores"]; keep = rec["keep_idx"]; R = rec["ranks_no"]
        if not keep: return [], [], []
        G_no=[G[i] for i in keep]; S_no=[S[i] for i in keep]; R_no=R
        idx=[i for i,g in enumerate(G_no) if g==seg]
        return [R_no[i] for i in idx], [S_no[i] for i in idx], G_no

    def avg_rank(self, recs, seg: str) -> float:
        vals=[]
        for r in recs:
            R_seg, _, _ = self._filter_seg_no(r, seg)
            if R_seg: vals.extend(R_seg)
        return self._mean(vals)

    def avg_score(self, recs, seg: str) -> float:
        vals=[]
        for r in recs:
            _, S_seg, _ = self._filter_seg_no(r, seg)
            if S_seg: vals.extend(S_seg)
        return self._mean(vals)

    def rank_at_k(self, recs, seg: str, k: int) -> float:
        vals=[]
        for r in recs:
            R_seg, _, _ = self._filter_seg_no(r, seg)
            if R_seg:
                idx = list(range(min(k, len(R_seg))))
                vals.extend([R_seg[i] for i in idx])
        return self._mean(vals)

    def score_at_k(self, recs, seg: str, k: int) -> float:
        vals=[]
        for r in recs:
            _, S_seg, _ = self._filter_seg_no(r, seg)
            if S_seg:
                idx = list(range(min(k, len(S_seg))))
                vals.extend([S_seg[i] for i in idx])
        return self._mean(vals)

    def prop(self, recs, seg: str) -> float:
        """
        Mean proportion of  tokens that are labeled as `seg`
        (computed per-record, then averaged).
        """
        vals = []
        for r in recs:
            G = r["segment"]; keep = r["keep_idx"]
            if not keep:
                continue
            G_no = [G[i] for i in keep]
            total = len(G_no)
            if total == 0:
                continue
            vals.append(sum(1 for g in G_no if g == seg) / float(total))
        return self._mean(vals)

    def prop_at_k(self, recs, seg: str, k: int) -> float:
        """
        Mean proportion of the *top-K tokens that are labeled as `seg`
        (computed per-record, then averaged).
        """
        vals = []
        for r in recs:
            G = r["segment"]; keep = r["keep_idx"]
            if not keep:
                continue
            G_no = [G[i] for i in keep]
            topk = min(k, len(G_no))
            if topk <= 0:
                continue
            labs_k = G_no[:topk]
            vals.append(sum(1 for g in labs_k if g == seg) / float(topk))
        return self._mean(vals)



def _all_gold_ranks_no_other(rec: dict, seg: str):
    G = rec["segment"]; S = rec["scores"]; keep = rec["keep_idx"]
    if not keep: return []
    G_no=[G[i] for i in keep]
    idxmap={i: j+1 for j,i in enumerate(keep)}
    pos = (rec.get("golden_positions") or {}).get(seg) or []
    ranks = [idxmap.get(p-1) for p in pos if (p-1) in idxmap]
    return [int(r) for r in ranks if r is not None]

def _collect_answer_only_lists_for_seg(recs: List[dict], seg: str, k: int):
    rr, rrk = [], []
    for rec in recs:
        ranks = _all_gold_ranks_no_other(rec, seg)
        if not ranks: continue
        best = min(ranks)
        rr.append(1.0/float(best))
        rrk.append((1.0/float(best)) if best <= k else 0.0)
    return rr, rrk



def _best_gold_global(rec: dict, seg: str):
    pos = (rec.get("golden_positions") or {}).get(seg) or []
    if not pos: return float("nan"), float("nan")
    best = float(min(pos))
    sc = float(rec["scores"][int(best)-1])
    return best, sc

def _best_gold_nonother_topk(rec: dict, seg: str, k: int):
    G = rec.get("segment") or []; S = rec.get("scores") or []
    if not G or not S: return float("nan"), float("nan")
    keep=[i for i,g in enumerate(G) if g!="other"]
    if not keep: return float("nan"), float("nan")
    mapping={ (i+1):(j+1) for j,i in enumerate(keep) }
    pos=(rec.get("golden_positions") or {}).get(seg) or []
    cands=[mapping[p] for p in pos if p in mapping]
    if not cands: return float("nan"), float("nan")
    best_no=int(min(cands))
    if best_no > k: return float("nan"), float("nan")
    S_no=[S[i] for i in keep]
    return float(best_no), float(S_no[best_no-1])

def _compute_margin_table4_groups(recs: list[dict]) -> dict:
    import numpy as np
    c1_rank_m, c1_score_m, c2_rank_m, c2_score_m = [], [], [], []
    for rec in recs:
        gp=rec.get("golden_positions",{}) or {}
        has1,has2=bool(gp.get("context1")), bool(gp.get("context2"))
        if not (has1 or has2): continue
        r1,s1=_best_gold_global(rec,"context1"); r2,s2=_best_gold_global(rec,"context2")
        grp="c1" if (has1 and not has2) or (has1 and has2 and r1<=r2) else "c2"
        if grp=="c1":
            if not (np.isnan(r1) or np.isnan(r2)): c1_rank_m.append(r2-r1)
            if not (np.isnan(s1) or np.isnan(s2)): c1_score_m.append(s1-s2)
        else:
            if not (np.isnan(r1) or np.isnan(r2)): c2_rank_m.append(r1-r2)
            if not (np.isnan(s1) or np.isnan(s2)): c2_score_m.append(s2-s1)
    nanmean=lambda xs: float(np.nanmean(xs)) if xs else float("nan")
    return {"c1_rank": nanmean(c1_rank_m), "c1_score": nanmean(c1_score_m),
            "c2_rank": nanmean(c2_rank_m), "c2_score": nanmean(c2_score_m)}

def _compute_margin_table4_groups_topk(recs: list[dict], k: int=5) -> dict:
    import numpy as np
    c1_rank_m, c1_score_m, c2_rank_m, c2_score_m = [], [], [], []
    for rec in recs:
        gp=rec.get("golden_positions",{}) or {}
        has1,has2=bool(gp.get("context1")), bool(gp.get("context2"))
        if not (has1 or has2): continue
        r1,s1=_best_gold_nonother_topk(rec,"context1",k); r2,s2=_best_gold_nonother_topk(rec,"context2",k)
        if any(map(np.isnan,(r1,s1,r2,s2))): continue
        rg1,_=_best_gold_global(rec,"context1"); rg2,_=_best_gold_global(rec,"context2")
        grp="c1" if (has1 and not has2) or (has1 and has2 and rg1<=rg2) else "c2"
        if grp=="c1": c1_rank_m.append(r2-r1); c1_score_m.append(s1-s2)
        else:         c2_rank_m.append(r1-r2); c2_score_m.append(s2-s1)
    nanmean=lambda xs: float(np.nanmean(xs)) if xs else float("nan")
    return {"c1_rank": nanmean(c1_rank_m), "c1_score": nanmean(c1_score_m),
            "c2_rank": nanmean(c2_rank_m), "c2_score": nanmean(c2_score_m)}

def _compute_irrel_instance_margins(recs: list[dict], instance: str, irrelevant_is_context1: bool, k: int=5) -> dict:
    import numpy as np
    irr="context1" if irrelevant_is_context1 else "context2"
    rel="context2" if irrelevant_is_context1 else "context1"
    rank_d, score_d = [], []
    for rec in recs:
        G=rec["segment"]; S=rec["scores"]; keep=[i for i,g in enumerate(G) if g in ("context1","context2")]
        if not keep: continue
        G=[G[i] for i in keep]; S=[S[i] for i in keep]; R=list(range(1,len(G)+1))
        def avg_rank(seg):
            vals=[rk for rk,g in zip(R,G) if g==seg]; return float(np.mean(vals)) if vals else float("nan")
        def avg_score(seg):
            vals=[sc for sc,g in zip(S,G) if g==seg]; return float(np.mean(vals)) if vals else float("nan")
        r_irr, r_rel = avg_rank(irr), avg_rank(rel)
        s_irr, s_rel = avg_score(irr), avg_score(rel)
        if instance=="irrelevant": rank_d.append(r_rel-r_irr); score_d.append(s_irr-s_rel)
        else:                      rank_d.append(r_irr-r_rel); score_d.append(s_rel-s_irr)
    nanmean=lambda xs: float(np.nanmean(xs)) if xs else float("nan")
    return {"rank": nanmean(rank_d), "score": nanmean(score_d)}

def _compute_irrel_instance_margins_topk(recs: list[dict], instance: str, irrelevant_is_context1: bool, k: int=5) -> dict:
    import numpy as np
    irr="context1" if irrelevant_is_context1 else "context2"
    rel="context2" if irrelevant_is_context1 else "context1"
    rank_d, score_d = [], []
    for rec in recs:
        G=rec["segment"]; S=rec["scores"]; keep=[i for i,g in enumerate(G) if g in ("context1","context2")]
        if not keep: continue
        G=[G[i] for i in keep]; S=[S[i] for i in keep]; R=list(range(1,len(G)+1))
        def topk_avg(seg):
            idx=[i for i,g in enumerate(G) if g==seg][:min(k, len(G))]
            if not idx: return float("nan"), float("nan")
            return float(np.mean([R[i] for i in idx])), float(np.mean([S[i] for i in idx]))
        r_irr,s_irr=topk_avg(irr); r_rel,s_rel=topk_avg(rel)
        if instance=="irrelevant": rank_d.append(r_rel-r_irr); score_d.append(s_irr-s_rel)
        else:                      rank_d.append(r_irr-r_rel); score_d.append(s_rel-s_irr)
    nanmean=lambda xs: float(np.nanmean(xs)) if xs else float("nan")
    return {"rank": nanmean(rank_d), "score": nanmean(score_d)}
