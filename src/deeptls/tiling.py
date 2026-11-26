"""Deterministic raw-WSI tile geometry for the DeepTLS reproduction."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping


def clamp_tile_origin(center: float, tile_size: int, image_size: int) -> int:
    """Return an origin that keeps a tile in the image when possible.

    If the image is smaller than the requested tile, zero is returned and the
    reader must explicitly pad the missing right/bottom area.
    """

    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if image_size <= tile_size:
        return 0
    origin = int(math.floor(float(center) - tile_size / 2.0))
    return max(0, min(origin, image_size - tile_size))


def centered_tile_origin(
    center_x: float,
    center_y: float,
    tile_size: int,
    width: int,
    height: int,
) -> tuple[int, int]:
    return (
        clamp_tile_origin(center_x, tile_size, width),
        clamp_tile_origin(center_y, tile_size, height),
    )


def tile_id(wsi_id: str, origin_x: int, origin_y: int, tile_size: int) -> str:
    return f"{wsi_id}__x{int(origin_x)}__y{int(origin_y)}__s{int(tile_size)}"


def instance_id(row: Mapping[str, str]) -> str:
    return f"{row['wsi_id']}::{row['source_xml']}::{row['object_index_0']}"


def stable_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def sha256_rows(rows: Iterable[Mapping[str, object]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(stable_json(dict(row)).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()

