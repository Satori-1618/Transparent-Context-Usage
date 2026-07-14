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

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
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


def _remove_stale_selector_outputs(folder: Path, stems: List[str]) -> None:
    source_names: set[str] = set()
    for value in stems:
        stem = value[:-4] if value.endswith(".csv") else value
        source_names.update({f"{stem}.csv", f"{stem}_file.csv"})
        if value.endswith(".csv"):
            source_names.add(value)
    for source_name in source_names:
        (folder / f"mi_score_{source_name}").unlink(missing_ok=True)

def parse_args():
    ap = argparse.ArgumentParser(description="Generate per-row MI heads (adapter around legacy code).")
    ap.add_argument("--model", required=True, help="HF model id (e.g., EleutherAI/pythia-6.9b)")
    ap.add_argument("--dataset", choices=list(DATASETS.keys()), required=True)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--base-dataset", default="")
    ap.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    ap.add_argument("--revision", default=None, help="Pinned model revision")
    ap.add_argument(
        "--tokenizer-revision",
        default=None,
        help="Pinned tokenizer revision (defaults to --revision)",
    )
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--max-rows", type=int, default=100000, help="optional cap per instance CSV")

    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--layers", type=str, default="", help="optional layer filter, e.g. '0-31'")
    return ap.parse_args()

def _run_legacy_python(args_list: List[str]) -> int:
    print("[adapter] subprocess:", " ".join(args_list))
    return subprocess.call(args_list)


def _target_side(dataset: str, instance: str) -> str:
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _constant_value(frame: pd.DataFrame, column: str) -> str:
    if column not in frame.columns:
        raise ValueError(f"missing selector provenance column {column!r}")
    values = {
        str(value).strip()
        for value in frame[column].tolist()
        if pd.notna(value) and str(value).strip()
    }
    if len(values) > 1:
        raise ValueError(f"non-constant selector provenance {column!r}: {sorted(values)!r}")
    return next(iter(values), "")


def _selector_layers(frame: pd.DataFrame) -> list[int]:
    raw = _constant_value(frame, "Head Selection Layers")
    pieces = raw.split(",")
    if not raw or any(not piece.strip() for piece in pieces):
        raise ValueError("Head Selection Layers is empty or malformed")
    try:
        layers = [int(piece) for piece in pieces]
    except ValueError as error:
        raise ValueError("Head Selection Layers is malformed") from error
    if layers != sorted(set(layers)) or any(layer < 0 for layer in layers):
        raise ValueError("Head Selection Layers must be sorted unique non-negative integers")
    return layers


def _validate_selector_output(
    frame: pd.DataFrame,
    *,
    head_column: str,
    expected_rows: int,
    expected_input_sha256: str,
    model_id: str,
    model_revision: str | None,
    tokenizer_revision: str | None,
    target_side: str,
) -> pd.Series:
    if len(frame) != expected_rows:
        raise ValueError(
            f"selector returned {len(frame)} rows for {expected_rows} input rows"
        )
    usable = frame[head_column].notna() & frame[head_column].astype(str).str.strip().ne("")
    if int(usable.sum()) == 0:
        raise ValueError("selector contains zero usable MI heads")

    expected_constants = {
        "Head Selection Schema Version": "1",
        "Head Selection Objective": "first_candidate_token_logit_difference",
        "Head Selection Model ID": model_id,
        "Head Selection Loader Model ID": model_id,
        "Head Selection Model Revision Requested": model_revision or "",
        "Head Selection Tokenizer Revision Requested": tokenizer_revision or "",
        "Head Selection Target Side": target_side,
        "Head Selection Prompt Add Special Tokens": "True",
        "Head Selection Candidate Add Special Tokens": "False",
        "Head Selection Candidate Leading Space": "True",
        "Head Selection Input SHA256": expected_input_sha256,
        "Head Selection Input Row Count": str(expected_rows),
    }
    for column, expected in expected_constants.items():
        actual = _constant_value(frame, column)
        if actual != expected:
            raise ValueError(
                f"selector provenance mismatch: {column}={actual!r}, expected {expected!r}"
            )

    effective_model = _constant_value(
        frame, "Head Selection Model Revision Effective"
    )
    effective_tokenizer = _constant_value(
        frame, "Head Selection Tokenizer Revision Effective"
    )
    if model_revision and effective_model != model_revision:
        raise ValueError(
            "effective selector model revision does not equal the requested revision"
        )
    if tokenizer_revision and effective_tokenizer != tokenizer_revision:
        raise ValueError(
            "effective selector tokenizer revision does not equal the requested revision"
        )

    layers = _selector_layers(frame)
    required_row_columns = (
        "Head Selection Source Index",
        "Head Selection Prompt SHA256",
        "Head Selection Target Token ID",
        "Head Selection Alternative Token ID",
    )
    missing = [column for column in required_row_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"selector output lacks row provenance: {missing}")
    source_indices = [int(value) for value in frame["Head Selection Source Index"]]
    if source_indices != list(range(expected_rows)):
        raise ValueError("selector source indices do not match input row order")

    for index in frame.index[usable]:
        head = str(frame.at[index, head_column]).strip()
        match = re.fullmatch(r"L(\d+)H(\d+)", head)
        if match is None:
            raise ValueError(f"selector row {index} has malformed head {head!r}")
        if int(match.group(1)) not in layers:
            raise ValueError(
                f"selector row {index} chose a head outside the frozen layer search"
            )
        prompt_digest = str(frame.at[index, "Head Selection Prompt SHA256"]).strip()
        if len(prompt_digest) != 64 or any(
            character not in "0123456789abcdef" for character in prompt_digest
        ):
            raise ValueError(f"selector row {index} has invalid prompt SHA-256")
        target = frame.at[index, "Head Selection Target Token ID"]
        alternative = frame.at[index, "Head Selection Alternative Token ID"]
        if pd.isna(target) or pd.isna(alternative) or int(target) == int(alternative):
            raise ValueError(f"selector row {index} has invalid candidate token ids")
    return usable


def _write_temporary_frame(
    frame: pd.DataFrame,
    *,
    directory: Path,
    prefix: str,
) -> Path:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=directory,
            prefix=prefix,
            suffix=".csv",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            frame.to_csv(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        return temporary
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _generate_instance_heads(
    args: argparse.Namespace,
    *,
    instance: str,
    csv_path: Path,
    frame: pd.DataFrame,
) -> None:
    tmp_in = _write_temporary_frame(
        frame,
        directory=csv_path.parent,
        prefix=f".__mi_in_{instance}_",
    )
    selector_out: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=csv_path.parent,
            prefix=f".mi_score_{instance}_",
            suffix=".csv",
            delete=False,
        ) as handle:
            selector_out = Path(handle.name)
        selector_out.unlink()

        out_csv = csv_path.parent / f"mi_score_{csv_path.name}"
        target_side = _target_side(args.dataset, instance)
        tmp_input_sha256 = _sha256_file(tmp_in)
        revision_flags: List[str] = []
        if args.revision:
            revision_flags.extend(["--revision", args.revision])
        if args.tokenizer_revision:
            revision_flags.extend(
                ["--tokenizer-revision", args.tokenizer_revision]
            )
        if args.local_files_only:
            revision_flags.append("--local-files-only")
        command = [
            sys.executable,
            "-m",
            "mi_heads.legacy.context_vs_memory_head_identification_cli",
            "--model",
            args.model,
            "--input",
            str(tmp_in),
            "--dataset",
            args.dataset,
            "--target-side",
            target_side,
            "--device",
            args.device,
            "--topk",
            str(args.topk),
            "--batch-size",
            str(args.batch_size),
            "--layers",
            args.layers,
            "--out",
            str(selector_out),
            *revision_flags,
        ]
        return_code = _run_legacy_python(command)
        if return_code != 0 or not selector_out.exists():
            raise SystemExit(
                f"[ERR] Could not execute MI pipeline for {instance}.\n"
                "  Inspect the selector error above and install requirements-mi.txt.\n"
                "  A valid output must include the complete audited head-selection "
                "schema; a head-only CSV is intentionally rejected."
            )

        selector_frame = pd.read_csv(selector_out)
        head_column = (
            "Memory Head" if "memory" in instance else "Context Head"
        )
        if head_column not in selector_frame.columns:
            variants = [
                column
                for column in selector_frame.columns
                if column.lower().replace(" ", "")
                in ("memoryhead", "contexthead", "head")
            ]
            if not variants:
                raise SystemExit(
                    f"[ERR] {out_csv.name} missing '{head_column}' column."
                )
            selector_frame = selector_frame.rename(
                columns={variants[0]: head_column}
            )
            print(
                f"[normalize] renamed selector column '{variants[0]}' → "
                f"'{head_column}' in {out_csv.name}"
            )

        try:
            usable_mask = _validate_selector_output(
                selector_frame,
                head_column=head_column,
                expected_rows=len(frame),
                expected_input_sha256=tmp_input_sha256,
                model_id=args.model,
                model_revision=args.revision,
                tokenizer_revision=args.tokenizer_revision or args.revision,
                target_side=target_side,
            )
        except (TypeError, ValueError) as error:
            raise SystemExit(
                f"[ERR] {out_csv.name} is not auditable: {error}"
            ) from error
        if int(usable_mask.sum()) < len(selector_frame):
            print(
                f"[warn] {out_csv.name}: "
                f"{len(selector_frame) - int(usable_mask.sum())} row(s) have "
                "no usable MI head"
            )
        selector_frame.to_csv(selector_out, index=False)
        os.replace(selector_out, out_csv)
        print(f"[done] wrote {out_csv.name} for {instance}")
    finally:
        if selector_out is not None:
            selector_out.unlink(missing_ok=True)
        tmp_in.unlink(missing_ok=True)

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
            _remove_stale_selector_outputs(folder, list(stems))
            print(f"[warn] no CSV found for {inst}: {stems}")
            continue


        df = pd.read_csv(csv_path)
        if df.empty:
            (csv_path.parent / f"mi_score_{csv_path.name}").unlink(missing_ok=True)
            print(f"[warn] empty CSV for {inst}: {csv_path.name}")
            continue
        if len(df) > args.max_rows:
            df = df.head(args.max_rows)
            print(f"[info] capping {inst} to {args.max_rows} rows for MI head discovery")


        _generate_instance_heads(
            args,
            instance=inst,
            csv_path=csv_path,
            frame=df,
        )

    print("[DONE] All MI head files generated.")

if __name__ == "__main__":
    main()
