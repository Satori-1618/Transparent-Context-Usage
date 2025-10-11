#!/usr/bin/env python3
"""
mi_heads/generate_heads.py
--------------------------
Adapter that runs the legacy MI head identification pipeline and emits
per-row head IDs ("L<n>H<m>") as:

  data/<dataset>_results_<model>[_<base>]/
      mi_score_<source_csv>.csv   # with column "Context Head" or "Memory Head"

These files are consumed by explanation_generation/run_explanations.py when
--method mi is selected.

We do NOT modify the legacy code; we try to import it, else call it via
a subprocess. If neither is possible, we raise a clear error with steps.

Credits: Legacy pipeline by @mainuliitkgp (see README and CONTRIBUTORS.md).
"""
from __future__ import annotations
import argparse, sys, subprocess, json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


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

def find_csv(folder: Path, name_or_stem: str) -> Optional[Path]:
    stem = name_or_stem[:-4] if name_or_stem.endswith(".csv") else name_or_stem
    for cand in (f"{stem}.csv", f"{stem}_file.csv", name_or_stem):
        fp = folder / cand
        if fp.exists():
            return fp
    hits = sorted(folder.glob(f"{stem}*.csv"))
    return hits[0] if hits else None

def parse_args():
    ap = argparse.ArgumentParser(description="Generate per-row MI heads (adapter around legacy code).")
    ap.add_argument("--model", required=True, help="HF model id (e.g., EleutherAI/pythia-6.9b)")
    ap.add_argument("--dataset", choices=list(DATASETS.keys()), required=True)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--base-dataset", default="")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--max-rows", type=int, default=100000, help="optional cap per instance CSV")

    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--layers", type=str, default="", help="optional layer filter, e.g. '0-31'")
    return ap.parse_args()

def _legacy_imports_ok():
    try:
        import mi_heads.legacy.context_vs_memory_head_identification_cli as _  # noqa: F401
        return True
    except Exception:
        return False

def _run_legacy_python(args_list: List[str]) -> int:
    print("[adapter] subprocess:", " ".join(args_list))
    return subprocess.call(args_list)

def main():
    args = parse_args()
    alias = Path(args.model).name
    base_tag = f"_{args.base_dataset.split('.')[0]}" if args.base_dataset else ""
    folder = Path(args.data_root) / DATASETS[args.dataset]["folder"].format(a=alias, b=base_tag)

    if not folder.exists():
        sys.exit(f"[ERR] dataset folder not found: {folder}")


    spec = DATASETS[args.dataset]
    for inst, entry in spec["files"].items():
        stems = entry if isinstance(entry, (list, tuple)) else [entry]
        csv_path = next((find_csv(folder, s) for s in stems if find_csv(folder, s)), None)
        if csv_path is None:
            print(f"[warn] no CSV found for {inst}: {stems}")
            continue


        df = pd.read_csv(csv_path)
        if df.empty:
            print(f"[warn] empty CSV for {inst}: {csv_path.name}")
            continue
        if len(df) > args.max_rows:
            df = df.head(args.max_rows)
            print(f"[info] capping {inst} to {args.max_rows} rows for MI head discovery")


        tmp_in = csv_path.parent / f"__mi_in_{inst}.csv"
        df.to_csv(tmp_in, index=False)


        out_csv = csv_path.parent / f"mi_score_{csv_path.name}"


        ran_ok = False
        if _legacy_imports_ok():
            try:

                cmd = [
                    sys.executable, "-m", "mi_heads.legacy.context_vs_memory_head_identification_cli",
                    "--model", args.model,
                    "--input", str(tmp_in),
                    "--dataset", args.dataset,
                    "--device", args.device,
                    "--topk", str(args.topk),
                    "--batch-size", str(args.batch_size),
                    "--layers", args.layers,
                    "--out", str(out_csv),
                ]
                rc = _run_legacy_python(cmd)
                ran_ok = (rc == 0 and out_csv.exists())
            except Exception as e:
                print(f"[adapter] import path failed: {e}")


        if not ran_ok:
            cmd = [
                sys.executable, "-m", "mi_heads.legacy.context_vs_memory_head_identification_cli",
                "--model", args.model,
                "--input", str(tmp_in),
                "--dataset", args.dataset,
                "--device", args.device,
                "--topk", str(args.topk),
                "--batch-size", str(args.batch_size),
                "--layers", args.layers,
                "--out", str(out_csv),
            ]
            rc = _run_legacy_python(cmd)
            ran_ok = (rc == 0 and out_csv.exists())

        if not ran_ok:
            msg = (
                f"[ERR] Could not execute legacy MI pipeline for {inst}.\n"
                f"  Tried to run: python -m mi_heads.legacy.context_vs_memory_head_identification ...\n"
                f"  Please open mi_heads/legacy/context_vs_memory_head_identification_cli.py and check its CLI.\n"
                f"  Ensure dependencies are installed. You can then write a CSV at:\n"
                f"      {out_csv}\n"
                f"  with a single column named "
                f"{'Memory Head' if 'memory' in inst else 'Context Head'} containing values like 'L12H7'."
            )
            sys.exit(msg)


        midf = pd.read_csv(out_csv)
        want_col = "Memory Head" if ("memory" in inst) else "Context Head"
        if want_col not in midf.columns:

            variants = [c for c in midf.columns if c.lower().replace(" ", "") in ("memoryhead", "contexthead", "head")]
            if variants:
                midf = midf.rename(columns={variants[0]: want_col})
                midf.to_csv(out_csv, index=False)
                print(f"[normalize] renamed legacy column '{variants[0]}' → '{want_col}' in {out_csv.name}")
            else:
                sys.exit(f"[ERR] {out_csv.name} missing '{want_col}' column.")

        if len(midf) < len(df):
            print(f"[warn] {out_csv.name}: {len(midf)} heads < {len(df)} rows; missing rows will be skipped during MI attribution.")
        print(f"[done] wrote {out_csv.name} for {inst}")


        try:
            tmp_in.unlink(missing_ok=True)
        except Exception:
            pass

    print("[DONE] All MI head files generated.")

if __name__ == "__main__":
    main()
