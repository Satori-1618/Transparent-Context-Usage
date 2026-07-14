"""Layerwise causal validation of token-level highlight explanations.

SPDX-License-Identifier: MIT
The low-level intervention design is adapted from AoM_CPT, copyright
(c) 2026 Felix Borck, MIT licensed, source commit 1dc727d.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch

from .activation_patching import (
    PatchSpanSite,
    forward_with_patched_block_output_span,
    get_block_outputs,
    get_num_layers,
)
from .schema import CausalHighlightCase, IndexedPatchSite, token_ids_sha256
from .statistics import bootstrap_ci, clustered_mean_difference_ci


class CausalCaseSkip(RuntimeError):
    """Reason-coded case exclusion raised before or during intervention."""


@dataclass(frozen=True)
class CausalPatchingRun:
    rows: list[dict[str, Any]]
    summary: dict[str, Any]
    skips: list[dict[str, str]]


def _encode_prompt(
    tokenizer,
    prompt: str,
    *,
    add_special_tokens: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = tokenizer(
        str(prompt),
        add_special_tokens=bool(add_special_tokens),
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    else:
        attention_mask = attention_mask.to(device)
    return input_ids, attention_mask


def _candidate_first_token_id(tokenizer, answer: str) -> int:
    continuation = " " + str(answer).strip()
    ids = tokenizer(continuation, add_special_tokens=False)["input_ids"]
    if not ids:
        raise CausalCaseSkip("empty_candidate_continuation")
    return int(ids[0])


def _donor_margin(
    logits: torch.Tensor,
    *,
    donor_token_id: int,
    receiver_token_id: int,
) -> float:
    if logits.ndim != 3 or logits.size(0) != 1:
        raise ValueError("expected logits with shape (1, sequence, vocabulary)")
    final_logits = logits[0, -1].float()
    value = float(
        (final_logits[int(donor_token_id)] - final_logits[int(receiver_token_id)]).item()
    )
    if not math.isfinite(value):
        raise FloatingPointError("non-finite candidate logit margin")
    return value


def _site_ids(input_ids: torch.Tensor, indices: Sequence[int]) -> list[int]:
    return [int(input_ids[0, int(index)].item()) for index in indices]


def _site_text(tokenizer, input_ids: torch.Tensor, indices: Sequence[int]) -> str:
    return str(
        tokenizer.decode(
            _site_ids(input_ids, indices),
            clean_up_tokenization_spaces=False,
        )
    ).strip()


def _span_token_distance(
    left_indices: Sequence[int],
    right_indices: Sequence[int],
) -> int:
    return min(
        abs(int(left) - int(right))
        for left in left_indices
        for right in right_indices
    )


def _nested(mapping: Mapping[str, Any], *path: str, default: Any = "") -> Any:
    current: Any = mapping
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


def _validate_tokenized_case(
    *,
    case: CausalHighlightCase,
    tokenizer,
    donor_ids: torch.Tensor,
    receiver_ids: torch.Tensor,
) -> tuple[int, int]:
    donor_list = [int(value) for value in donor_ids[0].tolist()]
    receiver_list = [int(value) for value in receiver_ids[0].tolist()]
    if token_ids_sha256(donor_list) != case.donor_token_ids_sha256:
        raise CausalCaseSkip("donor_tokenizer_hash_mismatch")
    if token_ids_sha256(receiver_list) != case.receiver_token_ids_sha256:
        raise CausalCaseSkip("receiver_tokenizer_hash_mismatch")
    if donor_ids.size(1) != receiver_ids.size(1):
        raise CausalCaseSkip("prompt_token_length_mismatch")

    actual_divergences = tuple(
        index
        for index, (receiver_id, donor_id) in enumerate(zip(receiver_list, donor_list))
        if receiver_id != donor_id
    )
    if actual_divergences != tuple(case.divergent_indices):
        raise CausalCaseSkip("divergent_indices_mismatch")

    all_sites = [("gold", case.sites["gold"]), ("highlight", case.sites["highlight"])]
    all_sites.extend((f"control_{index}", control) for index, control in enumerate(case.controls))
    for name, site in all_sites:
        if max(site.donor_indices) >= donor_ids.size(1):
            raise CausalCaseSkip(f"{name}_donor_index_out_of_range")
        if max(site.receiver_indices) >= receiver_ids.size(1):
            raise CausalCaseSkip(f"{name}_receiver_index_out_of_range")
        if name != "gold":
            if _site_ids(donor_ids, site.donor_indices) != _site_ids(
                receiver_ids, site.receiver_indices
            ):
                raise CausalCaseSkip(f"{name}_donor_receiver_token_mismatch")
            start = min(site.receiver_indices)
            prefix_count = sum(index < start for index in actual_divergences)
            if prefix_count != int(site.prefix_divergence_count):
                raise CausalCaseSkip(f"{name}_prefix_divergence_count_mismatch")
            if prefix_count < 1:
                raise CausalCaseSkip(f"{name}_has_no_prior_donor_edit")

    highlight_exposure = int(case.sites["highlight"].prefix_divergence_count)
    if any(int(control.prefix_divergence_count) != highlight_exposure for control in case.controls):
        raise CausalCaseSkip("highlight_control_prefix_exposure_mismatch")

    donor_token_id = _candidate_first_token_id(tokenizer, case.donor_answer)
    receiver_token_id = _candidate_first_token_id(tokenizer, case.receiver_answer)
    if donor_token_id != int(case.donor_first_token_id):
        raise CausalCaseSkip("donor_first_token_id_mismatch")
    if receiver_token_id != int(case.receiver_first_token_id):
        raise CausalCaseSkip("receiver_first_token_id_mismatch")
    if donor_token_id == receiver_token_id:
        raise CausalCaseSkip("candidate_first_tokens_identical")
    return donor_token_id, receiver_token_id


def _json_number(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _cluster_values(
    values: Sequence[tuple[str, float]],
) -> list[float]:
    by_source: dict[str, list[float]] = defaultdict(list)
    for source_id, value in values:
        by_source[str(source_id)].append(float(value))
    return [float(np.mean(group)) for group in by_source.values()]


def _bootstrap_record(
    values: Sequence[tuple[str, float]],
    *,
    bootstrap_n: int,
    bootstrap_seed: int,
    ci: float,
) -> dict[str, Any]:
    clustered = _cluster_values(values)
    mean, low, high = bootstrap_ci(
        clustered,
        n_bootstrap=int(bootstrap_n),
        seed=int(bootstrap_seed),
        ci=float(ci),
    )
    return {
        "n_source_examples": len(clustered),
        "mean": _json_number(mean),
        "ci_low": _json_number(low),
        "ci_high": _json_number(high),
    }


def _normalized_auc(
    layer_effects: Mapping[int, float],
    *,
    n_layers: int,
) -> float:
    usable = sorted(
        (int(layer), float(effect))
        for layer, effect in layer_effects.items()
        if int(layer) < int(n_layers) - 1
    )
    if not usable:
        return float("nan")
    if len(usable) == 1:
        return float(usable[0][1])
    depths = np.asarray([layer / max(1, n_layers - 1) for layer, _ in usable], dtype=float)
    effects = np.asarray([effect for _, effect in usable], dtype=float)
    width = float(depths[-1] - depths[0])
    if width <= 0.0:
        return float(effects.mean())
    return float(np.trapz(effects, depths) / width)


def aggregate_causal_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_layers: int,
    bootstrap_n: int,
    bootstrap_seed: int,
    ci: float,
) -> dict[str, Any]:
    by_case_layer: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    case_meta: dict[str, tuple[str, str]] = {}
    for row in rows:
        case_id = str(row["case_id"])
        layer = int(row["layer"])
        intervention = str(row["intervention"])
        by_case_layer[(case_id, layer)][intervention].append(float(row["effect"]))
        case_meta[case_id] = (str(row["source_example_id"]), str(row["target_category"]))

    deltas_by_layer_category: dict[tuple[int, str], list[tuple[str, float]]] = defaultdict(list)
    gold_by_layer: dict[int, list[tuple[str, float]]] = defaultdict(list)
    sham_by_layer: dict[int, list[tuple[str, float]]] = defaultdict(list)
    delta_by_case: dict[str, dict[int, float]] = defaultdict(dict)
    gold_positive_by_case: dict[str, bool] = defaultdict(bool)
    for (case_id, layer), effects in by_case_layer.items():
        source_id, category = case_meta[case_id]
        highlight = effects.get("highlight", [])
        controls = effects.get("matched_control", [])
        if highlight and controls:
            delta = float(np.mean(highlight) - np.mean(controls))
            deltas_by_layer_category[(layer, category)].append((source_id, delta))
            delta_by_case[case_id][layer] = delta
        if effects.get("gold"):
            gold = float(np.mean(effects["gold"]))
            gold_by_layer[layer].append((source_id, gold))
            if layer < n_layers - 1 and gold > 0.0:
                gold_positive_by_case[case_id] = True
        if effects.get("sham_highlight"):
            sham_by_layer[layer].append((source_id, float(np.mean(effects["sham_highlight"]))))

    by_layer_category: list[dict[str, Any]] = []
    for (layer, category), values in sorted(deltas_by_layer_category.items()):
        record = _bootstrap_record(
            values,
            bootstrap_n=bootstrap_n,
            bootstrap_seed=bootstrap_seed,
            ci=ci,
        )
        record.update(
            {
                "layer": int(layer),
                "normalized_depth": float(layer / max(1, n_layers - 1)),
                "category": category,
            }
        )
        by_layer_category.append(record)

    case_auc: list[dict[str, Any]] = []
    auc_by_category: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for case_id, layer_effects in sorted(delta_by_case.items()):
        source_id, category = case_meta[case_id]
        value = _normalized_auc(layer_effects, n_layers=n_layers)
        case_auc.append(
            {
                "case_id": case_id,
                "source_example_id": source_id,
                "category": category,
                "auc": _json_number(value),
                "layers": sorted(layer_effects),
            }
        )
        if math.isfinite(value):
            auc_by_category[category].append((source_id, value))

    category_means: list[dict[str, Any]] = []
    for category, values in sorted(auc_by_category.items()):
        record = _bootstrap_record(
            values,
            bootstrap_n=bootstrap_n,
            bootstrap_seed=bootstrap_seed,
            ci=ci,
        )
        record["category"] = category
        category_means.append(record)

    cluster_auc: dict[str, dict[str, float]] = {}
    for category, values in auc_by_category.items():
        grouped: dict[str, list[float]] = defaultdict(list)
        for source_id, value in values:
            grouped[source_id].append(value)
        cluster_auc[category] = {
            source_id: float(np.mean(group)) for source_id, group in grouped.items()
        }

    category_contrasts: list[dict[str, Any]] = []
    for other in ("generic", "question_focus"):
        nearby = cluster_auc.get("nearby_descriptor_entity", {})
        comparison = cluster_auc.get(other, {})
        if nearby and comparison:
            values: list[float] = []
            groups: list[str] = []
            source_ids: list[str] = []
            for source_id, value in nearby.items():
                values.append(float(value))
                groups.append("nearby_descriptor_entity")
                source_ids.append(source_id)
            for source_id, value in comparison.items():
                values.append(float(value))
                groups.append(other)
                source_ids.append(source_id)
            mean, low, high = clustered_mean_difference_ci(
                values,
                groups,
                source_ids,
                group_a="nearby_descriptor_entity",
                group_b=other,
                n_bootstrap=int(bootstrap_n),
                ci=float(ci),
                seed=int(bootstrap_seed),
            )
            category_contrasts.append(
                {
                    "contrast": f"nearby_descriptor_entity_minus_{other}",
                    "n_nearby": len(nearby),
                    "n_other": len(comparison),
                    "n_unique_source_examples": len(set(source_ids)),
                    "mean": float(mean),
                    "ci_low": float(low),
                    "ci_high": float(high),
                }
            )

    all_shams = [abs(value) for values in sham_by_layer.values() for _, value in values]
    last_layer_effects = [
        abs(float(row["effect"]))
        for row in rows
        if int(row["layer"]) == n_layers - 1
    ]
    return {
        "by_layer_category": by_layer_category,
        "case_auc": case_auc,
        "category_means": category_means,
        "category_contrasts": category_contrasts,
        "diagnostics": {
            "gold_anchor": {
                "n_cases": len(case_meta),
                "n_cases_with_positive_nonfinal_layer": sum(
                    bool(gold_positive_by_case.get(case_id, False)) for case_id in case_meta
                ),
                "fraction_cases_with_positive_nonfinal_layer": (
                    float(
                        sum(bool(gold_positive_by_case.get(case_id, False)) for case_id in case_meta)
                        / len(case_meta)
                    )
                    if case_meta
                    else None
                ),
            },
            "sham": {
                "n": len(all_shams),
                "max_abs_effect": max(all_shams) if all_shams else None,
                "mean_abs_effect": float(np.mean(all_shams)) if all_shams else None,
            },
            "structural_last_layer_null": {
                "n": len(last_layer_effects),
                "max_abs_effect": max(last_layer_effects) if last_layer_effects else None,
                "mean_abs_effect": (
                    float(np.mean(last_layer_effects)) if last_layer_effects else None
                ),
            },
        },
    }


@torch.inference_mode()
def run_causal_patching(
    *,
    model,
    tokenizer,
    cases: Sequence[CausalHighlightCase],
    device: torch.device,
    layers: Optional[Sequence[int]] = None,
    run_id: str = "",
    require_behavior_flip: bool = True,
    bootstrap_n: int = 1000,
    bootstrap_seed: int = 42,
    ci: float = 0.95,
    error_policy: str = "warn_skip",
    progress: bool = False,
) -> CausalPatchingRun:
    if error_policy not in {"raise", "warn_skip", "skip_silent"}:
        raise ValueError("error_policy must be raise, warn_skip, or skip_silent")
    n_layers = int(get_num_layers(model))
    layer_list = list(range(n_layers)) if layers is None else [int(layer) for layer in layers]
    if not layer_list:
        raise ValueError("layers must be non-empty")
    if len(set(layer_list)) != len(layer_list):
        raise ValueError("layers must not contain duplicates")
    if any(layer < 0 or layer >= n_layers for layer in layer_list):
        raise ValueError(f"layers out of range [0, {n_layers}): {layer_list}")

    rows: list[dict[str, Any]] = []
    skips: list[dict[str, str]] = []
    behavior_flip_count = 0

    for case_index, case in enumerate(cases, start=1):
        case_row_start = len(rows)
        if progress:
            print(f"[causal] case {case_index}/{len(cases)} id={case.case_id}", flush=True)
        try:
            donor_ids, donor_mask = _encode_prompt(
                tokenizer,
                case.donor_prompt,
                add_special_tokens=case.add_special_tokens,
                device=device,
            )
            receiver_ids, receiver_mask = _encode_prompt(
                tokenizer,
                case.receiver_prompt,
                add_special_tokens=case.add_special_tokens,
                device=device,
            )
            donor_candidate_id, receiver_candidate_id = _validate_tokenized_case(
                case=case,
                tokenizer=tokenizer,
                donor_ids=donor_ids,
                receiver_ids=receiver_ids,
            )

            receiver_logits = model(
                input_ids=receiver_ids,
                attention_mask=receiver_mask,
                use_cache=False,
                return_dict=True,
            ).logits
            donor_logits = model(
                input_ids=donor_ids,
                attention_mask=donor_mask,
                use_cache=False,
                return_dict=True,
            ).logits
            receiver_margin = _donor_margin(
                receiver_logits,
                donor_token_id=donor_candidate_id,
                receiver_token_id=receiver_candidate_id,
            )
            donor_margin = _donor_margin(
                donor_logits,
                donor_token_id=donor_candidate_id,
                receiver_token_id=receiver_candidate_id,
            )
            behavior_flip = bool(receiver_margin < 0.0 and donor_margin > 0.0)
            behavior_flip_count += int(behavior_flip)
            if require_behavior_flip and not behavior_flip:
                raise CausalCaseSkip("donor_receiver_behavior_flip_missing")

            donor_outputs = get_block_outputs(
                model,
                donor_ids,
                layers=layer_list,
                attention_mask=donor_mask,
            )
            receiver_outputs = get_block_outputs(
                model,
                receiver_ids,
                layers=layer_list,
                attention_mask=receiver_mask,
            )

            attribution_method = str(
                _nested(case.provenance, "explanation", "method", default="")
                or case.provenance.get("attribution_method", "")
            )
            target_rank = _nested(case.provenance, "explanation", "target_rank", default=None)
            target_score = _nested(case.provenance, "explanation", "target_score", default=None)
            if target_rank is None:
                target_rank = _nested(case.annotation, "highlight", "rank", default=None)
            if target_score is None:
                target_score = _nested(case.annotation, "highlight", "score", default=None)
            dataset = str(
                _nested(case.provenance, "source", "dataset", default="")
                or case.provenance.get("dataset", "")
            )
            base_dataset = str(case.provenance.get("base_dataset", ""))
            source_index = case.provenance.get("source_index")
            source_row_id = case.provenance.get("row_id")
            gold_indices = case.sites["gold"].receiver_indices
            highlight_distance = _span_token_distance(
                case.sites["highlight"].receiver_indices,
                gold_indices,
            )
            control_distances = [
                _span_token_distance(control.receiver_indices, gold_indices)
                for control in case.controls
            ]
            primary_control_distance = (
                control_distances[0] if len(control_distances) == 1 else None
            )
            signed_distance_gap = (
                primary_control_distance - highlight_distance
                if primary_control_distance is not None
                else None
            )

            for layer in layer_list:
                conditions: list[
                    tuple[str, Optional[str], IndexedPatchSite, torch.Tensor, str]
                ] = [
                    ("gold", None, case.sites["gold"], donor_outputs[layer], "donor"),
                    (
                        "highlight",
                        None,
                        case.sites["highlight"],
                        donor_outputs[layer],
                        "donor",
                    ),
                ]
                conditions.extend(
                    (
                        "matched_control",
                        f"c{control_index}",
                        control,
                        donor_outputs[layer],
                        "donor",
                    )
                    for control_index, control in enumerate(case.controls)
                )
                conditions.append(
                    (
                        "sham_highlight",
                        None,
                        case.sites["highlight"],
                        receiver_outputs[layer],
                        "receiver",
                    )
                )

                for intervention, control_id, site, source_hidden, source_role in conditions:
                    source_indices = (
                        site.donor_indices if source_role == "donor" else site.receiver_indices
                    )
                    replacement = source_hidden[0, list(source_indices), :].detach()
                    patched_logits = forward_with_patched_block_output_span(
                        model,
                        input_ids=receiver_ids,
                        attention_mask=receiver_mask,
                        site=PatchSpanSite(
                            layer=int(layer),
                            token_indices=tuple(site.receiver_indices),
                        ),
                        replacement=replacement,
                    )
                    patched_margin = _donor_margin(
                        patched_logits,
                        donor_token_id=donor_candidate_id,
                        receiver_token_id=receiver_candidate_id,
                    )
                    if intervention == "gold":
                        intervention_distance = 0
                    elif intervention == "matched_control":
                        control_number = int(str(control_id or "c0").removeprefix("c"))
                        intervention_distance = control_distances[control_number]
                    else:
                        intervention_distance = highlight_distance
                    rows.append(
                        {
                            "run_id": str(run_id),
                            "case_id": case.case_id,
                            "source_example_id": case.source_example_id,
                            "dataset": dataset,
                            "base_dataset": base_dataset,
                            "source_index": source_index,
                            "source_row_id": source_row_id,
                            "attribution_method": attribution_method,
                            "target_category": case.category,
                            "layer": int(layer),
                            "normalized_depth": float(layer / max(1, n_layers - 1)),
                            "intervention": intervention,
                            "control_id": control_id,
                            "source_prompt_role": source_role,
                            "source_indices_json": "["
                            + ",".join(str(int(index)) for index in source_indices)
                            + "]",
                            "target_indices_json": "["
                            + ",".join(str(int(index)) for index in site.receiver_indices)
                            + "]",
                            "source_site_text": _site_text(
                                tokenizer,
                                donor_ids if source_role == "donor" else receiver_ids,
                                source_indices,
                            ),
                            "target_site_text": _site_text(
                                tokenizer, receiver_ids, site.receiver_indices
                            ),
                            "receiver_baseline_margin": float(receiver_margin),
                            "donor_baseline_margin": float(donor_margin),
                            "patched_margin": float(patched_margin),
                            "effect": float(patched_margin - receiver_margin),
                            "behavior_flip_pass": bool(behavior_flip),
                            "prefix_divergence_count": int(site.prefix_divergence_count),
                            "lag_from_last_divergence": site.lag_from_last_divergence,
                            "intervention_distance_to_gold": intervention_distance,
                            "highlight_distance_to_gold": highlight_distance,
                            "matched_control_distance_to_gold": primary_control_distance,
                            "control_signed_distance_gap": signed_distance_gap,
                            "control_absolute_distance_gap": (
                                abs(signed_distance_gap)
                                if signed_distance_gap is not None
                                else None
                            ),
                            "matched_gold_occurrence": case.provenance.get(
                                "gold_occurrence"
                            ),
                            "declared_control_distance_caliper": case.provenance.get(
                                "max_control_distance_gap"
                            ),
                            "target_rank": target_rank,
                            "target_score": target_score,
                            "manual_review_status": str(case.annotation.get("status", "")),
                            "donor_candidate_token_id": int(donor_candidate_id),
                            "receiver_candidate_token_id": int(receiver_candidate_id),
                        }
                    )
        except Exception as error:
            if error_policy == "raise":
                raise
            # A case is the atomic inference unit. Never retain early
            # interventions when a later layer/site in that case fails.
            del rows[case_row_start:]
            skips.append(
                {
                    "case_id": case.case_id,
                    "reason": str(error),
                    "error_type": type(error).__name__,
                }
            )
            if progress and error_policy != "skip_silent":
                print(f"[causal] skip id={case.case_id} reason={error}", flush=True)

    used_case_ids = {str(row["case_id"]) for row in rows}
    aggregates = aggregate_causal_rows(
        rows,
        n_layers=n_layers,
        bootstrap_n=int(bootstrap_n),
        bootstrap_seed=int(bootstrap_seed),
        ci=float(ci),
    )
    summary = {
        "protocol_version": "causal_highlight_patch_v2",
        "margin": "donor_first_token_logit_minus_receiver_first_token_logit",
        "primary_estimand": "highlight_effect_minus_mean_matched_control_effect",
        "case_scalar": "signed_normalized_depth_auc_excluding_last_resid_post",
        "control_matching": {
            "same_gold_occurrence": True,
            "equal_prefix_divergence_exposure": True,
            "declared_distance_calipers": sorted(
                {
                    int(case.provenance["max_control_distance_gap"])
                    for case in cases
                    if isinstance(
                        case.provenance.get("max_control_distance_gap"), int
                    )
                    and not isinstance(
                        case.provenance.get("max_control_distance_gap"), bool
                    )
                }
            ),
            "distance_gap_is_reported_per_row": True,
        },
        "layers": layer_list,
        "structural_null_layer": n_layers - 1,
        "n_cases_input": len(cases),
        "n_cases_used": len(used_case_ids),
        "n_cases_skipped": len(skips),
        "n_rows": len(rows),
        "require_behavior_flip": bool(require_behavior_flip),
        "n_behavior_flips_before_gate": int(behavior_flip_count),
        "skip_counts_by_reason": dict(
            sorted(Counter(skip["reason"] for skip in skips).items())
        ),
        **aggregates,
    }
    return CausalPatchingRun(rows=rows, summary=summary, skips=skips)
