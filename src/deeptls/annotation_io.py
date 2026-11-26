"""Load Phase 2 annotation records without changing their geometry."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def read_records(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def points(row: dict[str, str]) -> list[list[float]]:
    value = json.loads(row["polygon_points_json"])
    return [[float(x), float(y)] for x, y in value]


def center(row: dict[str, str]) -> tuple[float, float]:
    return (
        (float(row["xmin"]) + float(row["xmax"])) / 2.0,
        (float(row["ymin"]) + float(row["ymax"])) / 2.0,
    )


def translated_points(row: dict[str, str], origin_x: int, origin_y: int) -> list[list[float]]:
    return [[x - origin_x, y - origin_y] for x, y in points(row)]


def polygon_touches_tile_edge(row: dict[str, str], origin_x: int, origin_y: int, tile_size: int) -> bool:
    local = translated_points(row, origin_x, origin_y)
    return any(x < 0 or y < 0 or x > tile_size or y > tile_size for x, y in local)


def bbox_intersects_tile(row: dict[str, str], origin_x: int, origin_y: int, tile_size: int) -> bool:
    return (
        float(row["xmax"]) >= origin_x
        and float(row["ymax"]) >= origin_y
        and float(row["xmin"]) <= origin_x + tile_size
        and float(row["ymin"]) <= origin_y + tile_size
    )

