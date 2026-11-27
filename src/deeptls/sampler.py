"""Class-aware tile sampling based on multi-instance exposure.

The sampler operates on annotation-bearing tiles only.  It does not turn
unlabeled regions into negatives and is therefore intentionally limited to
the positive tile pool until annotation completeness is pathologist-verified.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import numpy as np


def build_exposure_rows(
    tile_rows: Iterable[dict[str, str]],
    target_rows: Iterable[dict[str, str]],
    *,
    split: str = "train",
) -> list[dict[str, object]]:
    """Aggregate target instances per tile for one split.

    ``n_primary`` and ``n_secondary`` count target-instance exposures, not
    unique WSI labels.  Duplicate target rows for the same tile/instance are
    rejected because they would silently inflate class exposure.
    """

    tiles = [row for row in tile_rows if row.get("split_v2") == split]
    tile_by_id = {row["tile_id"]: row for row in tiles}
    if len(tile_by_id) != len(tiles):
        raise ValueError("duplicate tile_id in selected manifest")
    grouped: dict[str, list[dict[str, str]]] = {tile_id: [] for tile_id in tile_by_id}
    seen: set[tuple[str, str]] = set()
    for target in target_rows:
        tile_id = target.get("tile_id", "")
        if tile_id not in tile_by_id:
            continue
        instance_id = target.get("instance_id", "")
        key = (tile_id, instance_id)
        if key in seen:
            raise ValueError(f"duplicate tile-instance target: {key}")
        seen.add(key)
        grouped[tile_id].append(target)

    result: list[dict[str, object]] = []
    for tile_id, tile in tile_by_id.items():
        targets = grouped[tile_id]
        if not targets:
            continue
        n_primary = sum(int(row.get("class_id", "-1")) == 0 for row in targets)
        n_secondary = sum(int(row.get("class_id", "-1")) == 1 for row in targets)
        if n_primary + n_secondary != len(targets):
            raise ValueError(f"unknown class_id in tile {tile_id}")
        small_count = 0
        medium_count = 0
        large_count = 0
        for target in targets:
            try:
                width = float(target.get("visible_bbox_xmax", target.get("original_bbox_xmax", 0))) - float(target.get("visible_bbox_xmin", target.get("original_bbox_xmin", 0)))
                height = float(target.get("visible_bbox_ymax", target.get("original_bbox_ymax", 0))) - float(target.get("visible_bbox_ymin", target.get("original_bbox_ymin", 0)))
                shortest = min(width, height)
            except (TypeError, ValueError):
                shortest = float("nan")
            if shortest < 64:
                small_count += 1
            elif shortest < 128:
                medium_count += 1
            else:
                large_count += 1
        size_weight = 1.0 + 2.0 * (small_count / len(targets)) if targets else 1.0
        result.append(
            {
                "tile_id": tile_id,
                "wsi_id": tile["wsi_id"],
                "n_primary": n_primary,
                "n_secondary": n_secondary,
                "instance_ids": tuple(row["instance_id"] for row in targets),
                "small_count": small_count,
                "medium_count": medium_count,
                "large_count": large_count,
                "size_weight": size_weight,
                "hard_miss_count": 0,
                "hard_miss_fraction": 0.0,
            }
        )
    result.sort(key=lambda row: (str(row["wsi_id"]), str(row["tile_id"])))
    return result


def _secondary_fraction(rows: Sequence[dict[str, object]], weights: np.ndarray) -> float:
    primary = sum(float(weight) * int(row["n_primary"]) for row, weight in zip(rows, weights))
    secondary = sum(float(weight) * int(row["n_secondary"]) for row, weight in zip(rows, weights))
    total = primary + secondary
    return secondary / total if total else 0.0


def sampling_weights(
    rows: Sequence[dict[str, object]],
    mode: str,
) -> tuple[np.ndarray, float | None, float]:
    """Return non-negative tile weights, beta and expected secondary exposure.

    Balanced modes use ``weight = n_primary + beta*n_secondary`` and solve
    beta so the expected fraction of secondary *instances* is 0.40 or 0.50.
    Natural is uniform over tiles and has no class reweighting.
    """

    normalized = mode.strip().lower().replace("_", "-")
    if normalized == "natural":
        weights = np.ones(len(rows), dtype=np.float64)
        return weights, None, _secondary_fraction(rows, weights)
    targets = {"balanced-40": 0.40, "balanced-50": 0.50}
    if normalized not in targets:
        if normalized == "wsi-balanced":
            counts: Counter[str] = Counter(str(row["wsi_id"]) for row in rows)
            weights = np.asarray([1.0 / counts[str(row["wsi_id"])] for row in rows], dtype=np.float64)
            return weights, None, _secondary_fraction(rows, weights)
        if normalized == "size-aware":
            weights = np.asarray([float(row.get("size_weight", 1.0)) for row in rows], dtype=np.float64)
            return weights, None, _secondary_fraction(rows, weights)
        if normalized == "hard-example":
            weights = np.asarray([1.0 + float(row.get("hard_miss_fraction", 0.0)) for row in rows], dtype=np.float64)
            return weights, None, _secondary_fraction(rows, weights)
        raise ValueError(f"unknown sampling mode: {mode}")
    target = targets[normalized]
    primary = np.asarray([int(row["n_primary"]) for row in rows], dtype=np.float64)
    secondary = np.asarray([int(row["n_secondary"]) for row in rows], dtype=np.float64)
    if secondary.sum() == 0 or primary.sum() == 0:
        raise ValueError("balanced sampling requires both classes in the tile pool")

    def fraction(beta: float) -> float:
        return _secondary_fraction(rows, primary + beta * secondary)

    lo, hi = 0.0, 1.0
    while fraction(hi) < target and hi < 1e12:
        hi *= 2.0
    if fraction(hi) < target:
        raise ValueError("target exposure fraction is unreachable")
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if fraction(mid) < target:
            lo = mid
        else:
            hi = mid
    beta = (lo + hi) / 2.0
    weights = primary + beta * secondary
    return weights, beta, _secondary_fraction(rows, weights)


def sample_indices(
    rows: Sequence[dict[str, object]],
    mode: str,
    *,
    sample_size: int | None = None,
    seed: int = 20261126,
) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Draw deterministic tile indices and return weights/beta metadata.

    Natural sampling uses one pass without replacement when the requested
    size fits the pool.  Balanced modes use replacement so their target class
    exposure can be reached without discarding the rare-class tile pool.
    """

    if not rows:
        raise ValueError("cannot sample an empty tile pool")
    weights, beta, _ = sampling_weights(rows, mode)
    size = len(rows) if sample_size is None else int(sample_size)
    if size <= 0:
        raise ValueError("sample_size must be positive")
    rng = np.random.default_rng(seed)
    normalized = mode.strip().lower().replace("_", "-")
    replace = normalized != "natural" or size > len(rows)
    if not replace:
        indices = rng.choice(len(rows), size=size, replace=False)
    else:
        probabilities = weights / weights.sum()
        indices = rng.choice(len(rows), size=size, replace=True, p=probabilities)
    return np.asarray(indices, dtype=np.int64), weights, beta


def summarize_draw(rows: Sequence[dict[str, object]], indices: Sequence[int]) -> dict[str, object]:
    """Summarize tile, WSI and instance exposure in a sampled epoch."""

    selected = [rows[int(index)] for index in indices]
    tile_counts = Counter(str(row["tile_id"]) for row in selected)
    wsi_counts = Counter(str(row["wsi_id"]) for row in selected)
    instance_counts: Counter[str] = Counter()
    for row in selected:
        instance_counts.update(str(value) for value in row["instance_ids"])
    primary_exposure = sum(
        int(row["n_primary"]) for row in selected
    )
    secondary_exposure = sum(int(row["n_secondary"]) for row in selected)
    total_exposure = primary_exposure + secondary_exposure
    return {
        "sampled_tile_count": len(selected),
        "unique_tile_count": len(tile_counts),
        "repeated_tile_count": sum(count > 1 for count in tile_counts.values()),
        "unique_wsi_count": len(wsi_counts),
        "wsi_tile_selection_counts": dict(sorted(wsi_counts.items())),
        "unique_instance_count": len(instance_counts),
        "instance_exposures": {
            "primary": primary_exposure,
            "secondary": secondary_exposure,
            "total": total_exposure,
            "secondary_fraction": secondary_exposure / total_exposure if total_exposure else 0.0,
        },
        "instance_repeat_histogram": dict(
            sorted(Counter(instance_counts.values()).items())
        ),
        "size_exposures": {
            "small": sum(int(row.get("small_count", 0)) for row in selected),
            "medium": sum(int(row.get("medium_count", 0)) for row in selected),
            "large": sum(int(row.get("large_count", 0)) for row in selected),
        },
        "hard_miss_exposures": sum(int(row.get("hard_miss_count", 0)) for row in selected),
    }
