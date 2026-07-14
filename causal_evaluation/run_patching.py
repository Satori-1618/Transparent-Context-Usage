"""CLI for layerwise causal validation of frozen highlight cases.

SPDX-License-Identifier: MIT
Copyright (c) 2026 Felix Borck.

The command deliberately keeps model loading, case review, intervention, and
artifact publication as separate gates.  Result files are replaced atomically,
and the run manifest is written last so its presence signals a complete output
set.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import numbers
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .activation_patching import get_num_layers
from .runner import CausalPatchingRun, run_causal_patching
from .runtime import LoadedModel, load_model
from .schema import (
    CausalHighlightCase,
    case_sha256,
    case_to_dict,
    confirmatory_contract_issues,
    load_cases,
)


PROTOCOL_VERSION = "causal_highlight_patch_v2"
MANIFEST_VERSION = "causal_highlight_run_manifest_v1"
CONFIRMATORY_NULL_TOLERANCE = 1e-5
CONFIRMATORY_MIN_GOLD_ANCHOR_FRACTION = 0.8
OUTPUT_FILENAMES = (
    "patch_rows.csv",
    "summary.json",
    "skips.json",
    "run_manifest.json",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Patch donor block-output states into reviewed highlight cases and "
            "compare gold, highlighted, matched-control, and sham interventions."
        )
    )
    parser.add_argument("--model", required=True, help="Hugging Face model id or path")
    parser.add_argument("--revision", default=None, help="Pinned model revision")
    parser.add_argument(
        "--tokenizer-revision",
        default=None,
        help="Pinned tokenizer revision (defaults to --revision)",
    )
    parser.add_argument("--cases", type=Path, required=True, help="Frozen case JSONL")
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
    )
    parser.add_argument(
        "--torch-dtype",
        choices=["float32", "float16", "bfloat16"],
        default=None,
        help="Defaults to the runtime-safe float32 policy (also on MPS)",
    )
    parser.add_argument(
        "--layers",
        default="auto-six-plus-last",
        help="all, auto-six-plus-last, or a comma-separated zero-based layer list",
    )
    parser.add_argument("--max-cases", type=int, default=0, help="0 means all eligible cases")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument(
        "--null-tolerance",
        type=float,
        default=CONFIRMATORY_NULL_TOLERANCE,
        help="Maximum absolute sham and structural-last-layer effect for PASS",
    )
    parser.add_argument(
        "--min-gold-anchor-fraction",
        type=float,
        default=CONFIRMATORY_MIN_GOLD_ANCHOR_FRACTION,
        help="Minimum fraction of cases with a positive non-final gold-anchor effect",
    )
    parser.add_argument(
        "--require-behavior-flip",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Require receiver<0 and donor>0 on the donor-answer margin; disabling "
            "this is exploratory and also requires --allow-pending-review"
        ),
    )
    parser.add_argument(
        "--allow-pending-review",
        action="store_true",
        help="Include pending cases in an explicitly exploratory run; rejected cases stay excluded",
    )
    parser.add_argument(
        "--error-policy",
        choices=["raise", "warn_skip", "skip_silent"],
        default="warn_skip",
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--allow-model-mismatch",
        action="store_true",
        help=(
            "Allow a model id different from the model recorded during case "
            "construction; intended only for an explicit transfer experiment"
        ),
    )
    parser.add_argument("--run-id", default="")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing complete or partial output set",
    )
    parser.add_argument("--no-progress", action="store_true")
    return parser


def select_layers(specification: str, *, n_layers: int) -> list[int]:
    """Resolve a validated layer specification against the loaded model."""

    if isinstance(n_layers, bool) or int(n_layers) != n_layers or n_layers < 1:
        raise ValueError("n_layers must be an integer >= 1")
    value = str(specification).strip().lower()
    if value == "all":
        return list(range(int(n_layers)))
    if value == "auto-six-plus-last":
        if n_layers == 1:
            return [0]
        nonfinal_count = min(6, n_layers - 1)
        last_nonfinal = n_layers - 2
        if nonfinal_count == 1:
            nonfinal = [0]
        else:
            nonfinal = [
                int(math.floor(index * last_nonfinal / (nonfinal_count - 1) + 0.5))
                for index in range(nonfinal_count)
            ]
        return list(dict.fromkeys([*nonfinal, n_layers - 1]))
    if not value:
        raise ValueError("layers must be all, auto-six-plus-last, or comma-separated indices")
    try:
        layers = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise ValueError(
            "layers must be all, auto-six-plus-last, or comma-separated indices"
        ) from error
    if not layers:
        raise ValueError("explicit layer list must be non-empty")
    if len(set(layers)) != len(layers):
        raise ValueError("explicit layer list must not contain duplicates")
    if any(layer < 0 or layer >= n_layers for layer in layers):
        raise ValueError(f"layers out of range [0, {n_layers}): {layers}")
    return layers


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _selected_cases_sha256(cases: Sequence[CausalHighlightCase]) -> str:
    payload = b"".join(
        (
            json.dumps(
                case_to_dict(case),
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        ).encode("utf-8")
        for case in cases
    )
    return _sha256_bytes(payload)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_jsonable(item) for item in value]
    return str(value)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _atomic_write_json(path: Path, value: Any) -> None:
    payload = json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )
    _atomic_write_text(path, payload + "\n")


def _atomic_write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = sorted({str(key) for row in rows for key in row})
    if not fieldnames:
        fieldnames = [
            "run_id",
            "case_id",
            "source_example_id",
            "layer",
            "intervention",
            "effect",
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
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
            temporary_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: _jsonable(value) for key, value in row.items()})
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _git_provenance() -> dict[str, Any]:
    repository = Path(__file__).resolve().parents[1]

    def run(*arguments: str) -> str | None:
        completed = subprocess.run(
            ["git", "-C", str(repository), *arguments],
            check=False,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip() if completed.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=normal")
    return {
        "repository": str(repository),
        "commit": commit,
        "dirty": None if status is None else bool(status),
    }


def _review_selection(
    cases: Sequence[CausalHighlightCase],
    *,
    allow_pending_review: bool,
) -> tuple[list[CausalHighlightCase], dict[str, int]]:
    counts = {"approved": 0, "pending": 0, "rejected": 0}
    for case in cases:
        counts[str(case.annotation["status"])] += 1
        if case.annotation["status"] == "approved":
            confirmatory_issues = confirmatory_contract_issues(case)
            if confirmatory_issues:
                preview = "; ".join(confirmatory_issues[:5])
                raise SystemExit(
                    f"approved review contract failed for {case.case_id}: "
                    f"confirmatory provenance is incomplete ({preview})"
                )
            if case.annotation.get("blind_to_patch_results") is not True:
                raise SystemExit(
                    f"approved review contract failed for {case.case_id}: "
                    "blind_to_patch_results must be true"
                )
            checks = (
                "semantic_category_review",
                "donor_fluency_review",
                "control_match_review",
            )
            failed = [name for name in checks if case.annotation.get(name) != "pass"]
            if failed:
                raise SystemExit(
                    f"approved review contract failed for {case.case_id}: "
                    f"review checks are not pass: {failed}"
                )
            manual_review = case.provenance.get("manual_review", {})
            review_hash = (
                manual_review.get("review_csv_sha256", "")
                if isinstance(manual_review, Mapping)
                else ""
            )
            if (
                not isinstance(manual_review, Mapping)
                or not str(manual_review.get("reviewer", "")).strip()
                or not str(manual_review.get("reviewed_at_utc", "")).strip()
                or manual_review.get("blind_to_patch_results") is not True
                or len(str(review_hash)) != 64
                or any(character not in "0123456789abcdef" for character in str(review_hash))
            ):
                raise SystemExit(
                    f"approved review contract failed for {case.case_id}: "
                    "missing hashed manual-review provenance"
                )
    if counts["pending"] and not allow_pending_review:
        pending_ids = [
            case.case_id for case in cases if case.annotation["status"] == "pending"
        ]
        preview = ", ".join(pending_ids[:5])
        raise SystemExit(
            "manual review gate failed: pending cases require approval or the explicitly "
            "exploratory --allow-pending-review flag "
            f"(pending={len(pending_ids)}; first={preview})"
        )
    allowed_statuses = {"approved", "pending"} if allow_pending_review else {"approved"}
    selected = [case for case in cases if case.annotation["status"] in allowed_statuses]
    if not selected:
        raise SystemExit("no approved or explicitly allowed pending cases selected")
    return selected, counts


def _validate_case_model_identity(
    cases: Sequence[CausalHighlightCase],
    *,
    model_name_or_path: str,
    model_revision: str | None,
    tokenizer_revision: str | None,
    allow_model_mismatch: bool,
) -> None:
    """Prevent an accidental cross-model run before any checkpoint is loaded."""

    mismatches: list[tuple[str, str]] = []
    revision_mismatches: list[tuple[str, str]] = []
    tokenizer_mismatches: list[tuple[str, str]] = []
    effective_tokenizer_revision = tokenizer_revision or model_revision
    for case in cases:
        recorded = str(case.provenance.get("model_id", "")).strip()
        if recorded and recorded != str(model_name_or_path):
            mismatches.append((case.case_id, recorded))
        recorded_revision = str(
            case.provenance.get("model_revision_requested", "")
        ).strip()
        if recorded_revision and recorded_revision != str(model_revision or ""):
            revision_mismatches.append((case.case_id, recorded_revision))
        if case.tokenizer_name_or_path != str(model_name_or_path):
            tokenizer_mismatches.append(
                (case.case_id, case.tokenizer_name_or_path)
            )
        recorded_tokenizer_revision = str(
            case.provenance.get(
                "tokenizer_revision_requested", case.tokenizer_revision or ""
            )
        ).strip()
        if recorded_tokenizer_revision and recorded_tokenizer_revision != str(
            effective_tokenizer_revision or ""
        ):
            tokenizer_mismatches.append(
                (case.case_id, recorded_tokenizer_revision)
            )
    if (
        mismatches or revision_mismatches or tokenizer_mismatches
    ) and not allow_model_mismatch:
        preview = ", ".join(
            f"{case_id}={recorded}"
            for case_id, recorded in [
                *mismatches,
                *revision_mismatches,
                *tokenizer_mismatches,
            ][:5]
        )
        raise SystemExit(
            "case/model identity gate failed: the requested model, tokenizer, or revision differs "
            "from case-construction provenance "
            f"(requested={model_name_or_path}@{model_revision}, "
            f"tokenizer_revision={effective_tokenizer_revision}; first={preview}); pass "
            "--allow-model-mismatch only for a deliberate transfer experiment"
        )


def _validate_loaded_revisions(
    cases: Sequence[CausalHighlightCase],
    *,
    loaded: LoadedModel,
    allow_model_mismatch: bool,
) -> None:
    mismatches: list[str] = []
    for case in cases:
        expected_model = str(
            case.provenance.get("model_revision_effective", "")
        ).strip()
        expected_tokenizer = str(
            case.provenance.get("tokenizer_revision_effective", "")
        ).strip()
        if expected_model and expected_model != str(loaded.model_revision_effective or ""):
            mismatches.append(
                f"{case.case_id}:model={expected_model}!={loaded.model_revision_effective}"
            )
        if expected_tokenizer and expected_tokenizer != str(
            loaded.tokenizer_revision_effective or ""
        ):
            mismatches.append(
                f"{case.case_id}:tokenizer={expected_tokenizer}!="
                f"{loaded.tokenizer_revision_effective}"
            )
    if mismatches and not allow_model_mismatch:
        raise SystemExit(
            "effective revision gate failed: "
            + ", ".join(mismatches[:5])
            + "; use --allow-model-mismatch only for a deliberate transfer experiment"
        )


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.max_cases < 0:
        parser.error("--max-cases must be >= 0")
    if args.bootstrap_n < 1:
        parser.error("--bootstrap-n must be >= 1")
    if not 0.0 < args.ci < 1.0:
        parser.error("--ci must be in (0, 1)")
    if args.null_tolerance < 0.0:
        parser.error("--null-tolerance must be >= 0")
    if not 0.0 <= args.min_gold_anchor_fraction <= 1.0:
        parser.error("--min-gold-anchor-fraction must be in [0, 1]")
    if not str(args.run_id).strip() and args.run_id:
        parser.error("--run-id must not be whitespace")
    if args.allow_model_mismatch and not args.allow_pending_review:
        parser.error(
            "--allow-model-mismatch is an exploratory transfer mode and requires "
            "--allow-pending-review so the run cannot be labelled confirmatory"
        )
    if not args.require_behavior_flip and not args.allow_pending_review:
        parser.error(
            "--no-require-behavior-flip is exploratory and requires "
            "--allow-pending-review so the run cannot be labelled confirmatory"
        )
    if not args.allow_pending_review and not math.isclose(
        float(args.null_tolerance),
        CONFIRMATORY_NULL_TOLERANCE,
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        parser.error(
            "confirmatory runs freeze --null-tolerance at "
            f"{CONFIRMATORY_NULL_TOLERANCE}; use --allow-pending-review for an "
            "explicitly exploratory threshold"
        )
    if not args.allow_pending_review and not math.isclose(
        float(args.min_gold_anchor_fraction),
        CONFIRMATORY_MIN_GOLD_ANCHOR_FRACTION,
        rel_tol=0.0,
        abs_tol=0.0,
    ):
        parser.error(
            "confirmatory runs freeze --min-gold-anchor-fraction at "
            f"{CONFIRMATORY_MIN_GOLD_ANCHOR_FRACTION}; use "
            "--allow-pending-review for an explicitly exploratory threshold"
        )


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _artifact_metadata(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "sha256": _sha256_file(path),
        "bytes": path.stat().st_size,
    }


def _output_paths(output_dir: Path) -> dict[str, Path]:
    return {name: output_dir / name for name in OUTPUT_FILENAMES}


def _assert_output_policy(paths: Mapping[str, Path], *, overwrite: bool) -> None:
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing and not overwrite:
        preview = ", ".join(existing[:4])
        raise SystemExit(
            f"output artifacts already exist ({preview}); pass --overwrite to replace them"
        )


def _invalidate_old_manifest(paths: Mapping[str, Path], *, overwrite: bool) -> None:
    """Make a crashed overwrite visibly incomplete before replacing data files."""

    manifest = paths["run_manifest.json"]
    if overwrite and manifest.exists():
        manifest.unlink()


def _validity_gate_failures(
    summary: Mapping[str, Any],
    *,
    null_tolerance: float,
    min_gold_anchor_fraction: float,
) -> list[str]:
    diagnostics = summary.get("diagnostics", {})
    if not isinstance(diagnostics, Mapping):
        return ["missing diagnostics"]
    failures: list[str] = []
    structural_layer = summary.get("structural_null_layer")
    selected_layers = summary.get("layers", [])
    if not isinstance(selected_layers, Sequence) or isinstance(
        selected_layers, (str, bytes)
    ):
        failures.append("selected layer provenance is missing")
        selected_layers = []
    if structural_layer not in selected_layers:
        failures.append("selected layers must include the structural final-layer null")
    if isinstance(structural_layer, int):
        nonfinal = [layer for layer in selected_layers if int(layer) < structural_layer]
        if len(nonfinal) < 2:
            failures.append("depth AUC requires at least two non-final selected layers")
    for key, label in (
        ("sham", "receiver self-patch sham"),
        ("structural_last_layer_null", "structural last-layer null"),
    ):
        record = diagnostics.get(key, {})
        value = record.get("max_abs_effect") if isinstance(record, Mapping) else None
        if value is None:
            failures.append(f"{label} diagnostic is missing")
        elif float(value) > float(null_tolerance):
            failures.append(
                f"{label} max_abs_effect={float(value):.6g} exceeds "
                f"tolerance={float(null_tolerance):.6g}"
            )
    gold = diagnostics.get("gold_anchor", {})
    fraction = (
        gold.get("fraction_cases_with_positive_nonfinal_layer")
        if isinstance(gold, Mapping)
        else None
    )
    if fraction is None:
        failures.append("gold-anchor diagnostic is missing")
    elif float(fraction) < float(min_gold_anchor_fraction):
        failures.append(
            f"gold-anchor fraction={float(fraction):.6g} is below "
            f"minimum={float(min_gold_anchor_fraction):.6g}"
        )
    return failures


def _augment_rows(
    result: CausalPatchingRun,
    *,
    loaded: LoadedModel,
    git: Mapping[str, Any],
    cases_file_sha256: str,
    selected_cases_sha256: str,
) -> list[dict[str, Any]]:
    provenance = {
        "protocol_version": PROTOCOL_VERSION,
        "model_name_or_path": loaded.model_name_or_path,
        "model_revision_effective": loaded.model_revision_effective,
        "tokenizer_revision_effective": loaded.tokenizer_revision_effective,
        "architecture": loaded.architecture,
        "device": str(loaded.device),
        "dtype": str(loaded.dtype).removeprefix("torch."),
        "git_commit": git.get("commit"),
        "cases_file_sha256": cases_file_sha256,
        "selected_cases_sha256": selected_cases_sha256,
    }
    return [{**dict(row), **provenance} for row in result.rows]


def _software_versions() -> dict[str, str]:
    import transformers

    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "numpy": str(np.__version__),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    started_at = datetime.now(timezone.utc)
    started_clock = time.perf_counter()

    paths = _output_paths(args.output_dir)
    if args.cases.resolve() in {path.resolve() for path in paths.values()}:
        parser.error("--cases must not be one of the output artifact paths")
    _assert_output_policy(paths, overwrite=bool(args.overwrite))
    all_cases = load_cases(args.cases)
    cases, review_counts = _review_selection(
        all_cases,
        allow_pending_review=bool(args.allow_pending_review),
    )
    if args.max_cases:
        cases = cases[: int(args.max_cases)]
    if not cases:
        raise SystemExit("no cases selected after --max-cases")
    _validate_case_model_identity(
        cases,
        model_name_or_path=args.model,
        model_revision=args.revision,
        tokenizer_revision=args.tokenizer_revision,
        allow_model_mismatch=bool(args.allow_model_mismatch),
    )

    cases_file_sha256 = _sha256_file(args.cases)
    selected_cases_sha256 = _selected_cases_sha256(cases)
    git = _git_provenance()
    _seed_everything(args.seed)

    loaded = load_model(
        args.model,
        device=args.device,
        torch_dtype=args.torch_dtype,
        revision=args.revision,
        tokenizer_revision=args.tokenizer_revision,
        local_files_only=bool(args.local_files_only),
        trust_remote_code=bool(args.trust_remote_code),
    )
    _validate_loaded_revisions(
        cases,
        loaded=loaded,
        allow_model_mismatch=bool(args.allow_model_mismatch),
    )
    n_layers = get_num_layers(loaded.model)
    try:
        layers = select_layers(args.layers, n_layers=n_layers)
    except ValueError as error:
        parser.error(str(error))

    run_id = str(args.run_id).strip() or (
        started_at.strftime("causal-%Y%m%dT%H%M%SZ-") + selected_cases_sha256[:8]
    )
    result = run_causal_patching(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        cases=cases,
        device=loaded.device,
        layers=layers,
        run_id=run_id,
        require_behavior_flip=bool(args.require_behavior_flip),
        bootstrap_n=int(args.bootstrap_n),
        bootstrap_seed=int(args.bootstrap_seed),
        ci=float(args.ci),
        error_policy=str(args.error_policy),
        progress=not bool(args.no_progress),
    )

    rows = _augment_rows(
        result,
        loaded=loaded,
        git=git,
        cases_file_sha256=cases_file_sha256,
        selected_cases_sha256=selected_cases_sha256,
    )
    exploratory_run = bool(
        args.allow_pending_review
        or args.allow_model_mismatch
        or not args.require_behavior_flip
    )
    execution = {
        "run_id": run_id,
        "protocol_version": PROTOCOL_VERSION,
        "model_name_or_path": loaded.model_name_or_path,
        "model_revision_effective": loaded.model_revision_effective,
        "tokenizer_revision_effective": loaded.tokenizer_revision_effective,
        "architecture": loaded.architecture,
        "device": str(loaded.device),
        "dtype": str(loaded.dtype).removeprefix("torch."),
        "layers": layers,
        "exploratory_pending_review": bool(args.allow_pending_review),
        "exploratory_behavior_flip_disabled": not bool(
            args.require_behavior_flip
        ),
        "evidence_tier": "exploratory" if exploratory_run else "confirmatory",
        "validity_thresholds": {
            "null_tolerance": float(args.null_tolerance),
            "min_gold_anchor_fraction": float(args.min_gold_anchor_fraction),
        },
    }
    summary_document = {**dict(result.summary), "execution": execution}

    _invalidate_old_manifest(paths, overwrite=bool(args.overwrite))
    _atomic_write_csv(paths["patch_rows.csv"], rows)
    _atomic_write_json(paths["summary.json"], summary_document)
    _atomic_write_json(paths["skips.json"], result.skips)

    validity_failures = _validity_gate_failures(
        result.summary,
        null_tolerance=float(args.null_tolerance),
        min_gold_anchor_fraction=float(args.min_gold_anchor_fraction),
    )
    if not rows:
        run_status = "FAIL"
        status_reasons = ["no intervention rows were produced", *validity_failures]
    elif validity_failures:
        run_status = "FAIL"
        status_reasons = validity_failures
    elif result.skips:
        run_status = "WARN"
        status_reasons = [f"{len(result.skips)} case(s) were skipped"]
    elif exploratory_run:
        run_status = "EXPLORATORY"
        status_reasons = [
            "exploratory options were enabled; this run is not confirmatory evidence"
        ]
    else:
        run_status = "PASS"
        status_reasons = []

    artifact_manifest = {
        name: _artifact_metadata(paths[name])
        for name in ("patch_rows.csv", "summary.json", "skips.json")
    }
    finished_at = datetime.now(timezone.utc)
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "run_id": run_id,
        "run_status": run_status,
        "run_status_reasons": status_reasons,
        "evidence_tier": "exploratory" if exploratory_run else "confirmatory",
        "created_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "duration_seconds": float(time.perf_counter() - started_clock),
        "argv": [
            "python",
            "-m",
            "causal_evaluation.run_patching",
            *(list(argv) if argv is not None else sys.argv[1:]),
        ],
        "arguments": vars(args),
        "git": git,
        "input_cases": {
            "path": str(args.cases),
            "file_sha256": cases_file_sha256,
            "selected_cases_sha256": selected_cases_sha256,
            "selected_case_hashes": {
                case.case_id: case_sha256(case) for case in cases
            },
            "n_file_cases": len(all_cases),
            "n_selected_cases": len(cases),
            "review_counts": review_counts,
            "review_gate": (
                "approved_or_pending_exploratory"
                if args.allow_pending_review
                else "approved_only"
            ),
        },
        "model": {
            "name_or_path": loaded.model_name_or_path,
            "revision_requested": loaded.model_revision_requested,
            "revision_effective": loaded.model_revision_effective,
            "tokenizer_revision_requested": loaded.tokenizer_revision_requested,
            "tokenizer_revision_effective": loaded.tokenizer_revision_effective,
            "architecture": loaded.architecture,
            "attn_implementation": loaded.attn_implementation,
        },
        "runtime": {
            "device_requested": args.device,
            "device_effective": str(loaded.device),
            "dtype_requested": args.torch_dtype,
            "dtype_effective": str(loaded.dtype).removeprefix("torch."),
            "seed": int(args.seed),
            "bootstrap_seed": int(args.bootstrap_seed),
            "layers": layers,
        },
        "results": {
            "n_rows": len(rows),
            "n_cases_input": len(cases),
            "n_cases_used": int(result.summary["n_cases_used"]),
            "n_cases_skipped": len(result.skips),
        },
        "validity_gates": {
            "passed": not validity_failures,
            "failures": validity_failures,
            "null_tolerance": float(args.null_tolerance),
            "min_gold_anchor_fraction": float(args.min_gold_anchor_fraction),
        },
        "software_versions": _software_versions(),
        "output_artifacts": artifact_manifest,
    }
    _atomic_write_json(paths["run_manifest.json"], manifest)

    print(
        f"status={run_status} cases_used={result.summary['n_cases_used']}/{len(cases)} "
        f"rows={len(rows)} output_dir={args.output_dir}"
    )
    return 1 if run_status == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
