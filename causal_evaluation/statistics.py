"""Statistics for case-level and source-example-clustered causal effects.

SPDX-License-Identifier: MIT
Derived from AoM commit 1dc727d3b71420ea1af6ab1fb4dade90b8a1a749.
Copyright (c) 2026 Felix Borck.  Retain this notice with substantial copies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class MetricValue:
    value: float
    n: int
    valid: bool
    reason: str | None = None


def _validate_bootstrap_args(*, n_bootstrap: int, ci: float) -> None:
    if isinstance(n_bootstrap, bool) or int(n_bootstrap) != n_bootstrap or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be an integer >= 1")
    if not 0.0 < float(ci) < 1.0:
        raise ValueError("ci must be in (0, 1)")


def _percentile_interval(samples: np.ndarray, *, ci: float) -> tuple[float, float]:
    alpha = 1.0 - float(ci)
    return (
        float(np.percentile(samples, 100.0 * alpha / 2.0)),
        float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0))),
    )


def bootstrap_ci_metric(
    values: Sequence[float],
    *,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[MetricValue, float, float]:
    """Percentile bootstrap CI for an arithmetic mean."""

    _validate_bootstrap_args(n_bootstrap=n_bootstrap, ci=ci)
    array = np.asarray(list(values), dtype=float)
    n = int(array.size)
    if n == 0:
        nan = float("nan")
        return MetricValue(nan, 0, False, "empty sample"), nan, nan
    if not np.isfinite(array).all():
        nan = float("nan")
        return MetricValue(nan, n, False, "non-finite sample"), nan, nan
    rng = np.random.RandomState(int(seed))
    indices = rng.randint(0, n, size=(int(n_bootstrap), n))
    means = array[indices].mean(axis=1)
    low, high = _percentile_interval(means, ci=ci)
    return MetricValue(float(array.mean()), n, True), low, high


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    metric, low, high = bootstrap_ci_metric(
        values, n_bootstrap=n_bootstrap, ci=ci, seed=seed
    )
    return metric.value, low, high


def _cluster_arrays(
    values: Sequence[float],
    cluster_ids: Sequence[Hashable],
) -> tuple[np.ndarray, tuple[Hashable, ...], dict[Hashable, np.ndarray]]:
    array = np.asarray(list(values), dtype=float)
    ids = list(cluster_ids)
    if len(ids) != int(array.size):
        raise ValueError("values and cluster_ids must have the same length")
    if array.size and not np.isfinite(array).all():
        raise ValueError("clustered bootstrap values must all be finite")
    groups: dict[Hashable, list[float]] = {}
    for value, cluster_id in zip(array.tolist(), ids):
        try:
            hash(cluster_id)
        except TypeError as error:
            raise ValueError("cluster_ids must be hashable") from error
        groups.setdefault(cluster_id, []).append(float(value))
    order = tuple(groups)
    return array, order, {
        cluster_id: np.asarray(groups[cluster_id], dtype=float) for cluster_id in order
    }


def cluster_means(
    values: Sequence[float],
    cluster_ids: Sequence[Hashable],
) -> dict[Hashable, float]:
    """Return one mean per cluster, preserving first-seen cluster order."""

    _array, order, groups = _cluster_arrays(values, cluster_ids)
    return {cluster_id: float(groups[cluster_id].mean()) for cluster_id in order}


def clustered_bootstrap_ci(
    values: Sequence[float],
    cluster_ids: Sequence[Hashable],
    *,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap the mean by resampling complete source-example clusters.

    Cluster members remain together.  This is the intended inference unit when
    multiple frozen causal cases originate from the same upstream example.
    """

    _validate_bootstrap_args(n_bootstrap=n_bootstrap, ci=ci)
    array, order, groups = _cluster_arrays(values, cluster_ids)
    if array.size == 0:
        nan = float("nan")
        return nan, nan, nan
    rng = np.random.RandomState(int(seed))
    n_clusters = len(order)
    bootstrap_means = np.empty(int(n_bootstrap), dtype=float)
    for sample_index in range(int(n_bootstrap)):
        selected = rng.randint(0, n_clusters, size=n_clusters)
        sample = np.concatenate([groups[order[index]] for index in selected])
        bootstrap_means[sample_index] = float(sample.mean())
    low, high = _percentile_interval(bootstrap_means, ci=ci)
    return float(array.mean()), low, high


# Natural spelling for callers that put the resampling unit first.
bootstrap_clustered_ci = clustered_bootstrap_ci


def clustered_mean_difference_ci(
    values: Sequence[float],
    groups: Sequence[str],
    cluster_ids: Sequence[Hashable],
    *,
    group_a: str,
    group_b: str,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster-bootstrap ``mean(group_a) - mean(group_b)``."""

    _validate_bootstrap_args(n_bootstrap=n_bootstrap, ci=ci)
    array = np.asarray(list(values), dtype=float)
    labels = list(groups)
    ids = list(cluster_ids)
    if len(labels) != array.size or len(ids) != array.size:
        raise ValueError("values, groups, and cluster_ids must have the same length")
    if not np.isfinite(array).all():
        raise ValueError("contrast values must all be finite")
    mask_a = np.asarray([label == group_a for label in labels], dtype=bool)
    mask_b = np.asarray([label == group_b for label in labels], dtype=bool)
    if not mask_a.any() or not mask_b.any():
        raise ValueError("both contrast groups must have at least one observation")
    observed = float(array[mask_a].mean() - array[mask_b].mean())

    unique_clusters = tuple(dict.fromkeys(ids))
    rows_by_cluster = {
        cluster: np.asarray([i for i, item in enumerate(ids) if item == cluster], dtype=int)
        for cluster in unique_clusters
    }
    rng = np.random.RandomState(int(seed))
    draws: list[float] = []
    # A resample can omit a small group completely; redraw rather than encoding NaN.
    max_attempts = max(100, int(n_bootstrap) * 20)
    for _ in range(max_attempts):
        chosen = rng.randint(0, len(unique_clusters), size=len(unique_clusters))
        sampled_rows = np.concatenate(
            [rows_by_cluster[unique_clusters[index]] for index in chosen]
        )
        sampled_labels = [labels[index] for index in sampled_rows]
        sampled_a = np.asarray([label == group_a for label in sampled_labels], dtype=bool)
        sampled_b = np.asarray([label == group_b for label in sampled_labels], dtype=bool)
        if sampled_a.any() and sampled_b.any():
            sampled_values = array[sampled_rows]
            draws.append(float(sampled_values[sampled_a].mean() - sampled_values[sampled_b].mean()))
        if len(draws) == int(n_bootstrap):
            break
    if len(draws) != int(n_bootstrap):
        raise RuntimeError("unable to draw enough valid clustered contrast bootstrap samples")
    low, high = _percentile_interval(np.asarray(draws, dtype=float), ci=ci)
    return observed, low, high


def normalized_depth_auc(
    effects_by_layer: Mapping[int, float],
    *,
    n_layers: int,
    exclude_last_layer: bool = True,
) -> float:
    """Signed trapezoid AUC over normalized decoder depth.

    The final ``resid_post`` block is excluded by default: for non-final prompt
    positions it has no later token-mixing operation and is a structural-null
    diagnostic rather than part of the primary estimand.
    """

    if isinstance(n_layers, bool) or not isinstance(n_layers, int) or n_layers < 2:
        raise ValueError("n_layers must be an integer >= 2")
    if not effects_by_layer:
        raise ValueError("effects_by_layer must be non-empty")
    parsed: list[tuple[int, float]] = []
    for layer, effect in effects_by_layer.items():
        if isinstance(layer, bool) or not isinstance(layer, int):
            raise ValueError("layer keys must be integers")
        if layer < 0 or layer >= n_layers:
            raise ValueError(f"layer {layer} out of range [0, {n_layers})")
        value = float(effect)
        if not np.isfinite(value):
            raise ValueError("layer effects must be finite")
        if exclude_last_layer and layer == n_layers - 1:
            continue
        parsed.append((layer, value))
    parsed.sort()
    if len(parsed) < 2:
        raise ValueError("normalized AUC requires at least two non-excluded layers")
    layers = np.asarray([layer for layer, _effect in parsed], dtype=float)
    if np.unique(layers).size != layers.size:
        raise ValueError("effects_by_layer contains duplicate layers")
    depth = layers / float(n_layers - 1)
    effects = np.asarray([effect for _layer, effect in parsed], dtype=float)
    width = float(depth[-1] - depth[0])
    if width <= 0.0:
        raise ValueError("normalized AUC requires increasing layer depths")
    return float(np.trapz(effects, depth) / width)


def primary_layer_grid(n_layers: int, *, n_points: int = 6) -> tuple[int, ...]:
    """Return a preregisterable sparse layer grid excluding the structural null."""

    if n_layers < 2:
        raise ValueError("n_layers must be >= 2")
    if n_points < 2:
        raise ValueError("n_points must be >= 2")
    values = np.linspace(0, n_layers - 2, min(int(n_points), n_layers - 1))
    return tuple(sorted({int(round(value)) for value in values}))


def holm_adjusted_pvalues(pvalues: Sequence[float]) -> tuple[float, ...]:
    """Holm step-down family-wise adjusted p-values."""

    array = np.asarray(list(pvalues), dtype=float)
    if array.size == 0:
        return ()
    if not np.isfinite(array).all() or ((array < 0.0) | (array > 1.0)).any():
        raise ValueError("pvalues must be finite values in [0, 1]")
    order = np.argsort(array)
    adjusted = np.empty_like(array)
    running = 0.0
    m = int(array.size)
    for rank, original_index in enumerate(order):
        candidate = min(1.0, float((m - rank) * array[original_index]))
        running = max(running, candidate)
        adjusted[original_index] = running
    return tuple(float(value) for value in adjusted)
