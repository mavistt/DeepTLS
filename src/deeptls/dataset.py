"""Raw-WSI RGB tile dataset for the isolated DeepTLS pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .masks import polygon_bbox, rasterize_polygon
from .wsi import AslideWSI


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def resolve_raw_wsi(old_root: Path, row: dict[str, str]) -> Path:
    for key in ("raw_wsi_link", "raw_wsi_target"):
        value = (row.get(key) or "").strip()
        if not value:
            continue
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = old_root / candidate
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"raw WSI not found for {row.get('wsi_id')}")


def build_mask_target(target_rows: list[dict[str, str]], width: int, height: int) -> dict[str, Any]:
    """Convert the audited clipped Polygon rows into torchvision targets."""

    boxes: list[list[float]] = []
    labels: list[int] = []
    masks: list[np.ndarray] = []
    empty_mask_instances: list[str] = []
    for row in target_rows:
        polygon = json.loads(row["polygon_points_tile_clipped_json"])
        bbox = polygon_bbox(polygon)
        if bbox is None:
            raise ValueError(f"target has no polygon points: {row.get('instance_id')}")
        xmin, ymin, xmax, ymax = bbox
        if xmax <= xmin or ymax <= ymin:
            raise ValueError(f"target has degenerate box: {row.get('instance_id')} {bbox}")
        mask = rasterize_polygon(polygon, width, height)
        if int(mask.sum()) <= 0:
            # A polygon can survive geometric clipping as a sub-pixel fragment
            # at a tile corner.  It is not a trainable instance after rasterize
            # and must not abort an otherwise valid tile containing other TLS.
            empty_mask_instances.append(str(row.get("instance_id")))
            continue
        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(int(row["class_id"]) + 1)  # 0 is reserved for background.
        masks.append(mask)
    if not masks:
        if empty_mask_instances:
            raise ValueError(
                "all target polygons rasterized to empty masks: "
                + ", ".join(empty_mask_instances)
            )
        raise RuntimeError("selected tile contains no TLS instances")
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "masks": torch.from_numpy(np.stack(masks)).to(dtype=torch.uint8),
        "image_id": torch.tensor([0], dtype=torch.int64),
        "area": torch.tensor(
            [(box[2] - box[0]) * (box[3] - box[1]) for box in boxes], dtype=torch.float32
        ),
        "iscrowd": torch.zeros((len(masks),), dtype=torch.int64),
    }


class DeepTLSTileDataset(Dataset):
    """Positive TLS tile dataset backed by raw WSI pixels.

    The current Phase 4 manifest contains annotation-centered positive tiles.
    It is intentionally not presented as a complete negative-sampling dataset:
    unlabeled regions remain outside this class until a reliable tissue/negative
    sampling policy is defined.
    """

    def __init__(
        self,
        *,
        manifest_path: Path,
        target_map_path: Path,
        old_root: Path,
        split: str = "train",
        wsi_id: str | None = None,
        tile_id: str | None = None,
        max_tiles: int | None = None,
        task_mode: str = "dual",
        rgb_cache_dir: Path | None = None,
    ) -> None:
        if task_mode not in {"dual", "single_tls"}:
            raise ValueError(f"unsupported task_mode={task_mode!r}")
        self.task_mode = task_mode
        self.old_root = Path(old_root)
        self.rgb_cache_dir = Path(rgb_cache_dir) if rgb_cache_dir is not None else None
        tile_rows = read_csv(Path(manifest_path))
        target_rows = read_csv(Path(target_map_path))
        targets_by_tile: dict[str, list[dict[str, str]]] = {}
        for row in target_rows:
            targets_by_tile.setdefault(row["tile_id"], []).append(row)
        selected = [
            row
            for row in tile_rows
            if row.get("split_v2") == split
            and (wsi_id is None or row.get("wsi_id") == wsi_id)
            and (tile_id is None or row.get("tile_id") == tile_id)
            and row.get("tile_id") in targets_by_tile
        ]
        selected.sort(key=lambda row: (row["wsi_id"], row["tile_id"]))
        if max_tiles is not None:
            selected = selected[: max(0, int(max_tiles))]
        self.rows = selected
        self.targets_by_tile = targets_by_tile
        self.wsi_rows = {row["wsi_id"]: row for row in read_csv(Path(manifest_path))}
        if not self.rows:
            raise ValueError(f"no positive tiles found for split={split!r}, wsi_id={wsi_id!r}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        wsi_row = self.wsi_rows[row["wsi_id"]]
        source = resolve_raw_wsi(self.old_root, wsi_row)
        tile_size = int(row["tile_size_level0"])
        cache_path = self.rgb_cache_dir / f"{row['tile_id']}.png" if self.rgb_cache_dir is not None else None
        if cache_path is not None and cache_path.exists():
            from PIL import Image

            image = Image.open(cache_path).convert("RGB")
            padding = {
                "pad_left": int(row.get("pad_left", 0)),
                "pad_top": int(row.get("pad_top", 0)),
                "pad_right": int(row.get("pad_right", 0)),
                "pad_bottom": int(row.get("pad_bottom", 0)),
                "visible_width": int(row.get("visible_width", tile_size)),
                "visible_height": int(row.get("visible_height", tile_size)),
            }
        else:
            with AslideWSI(source, self.old_root) as reader:
                image, padding = reader.read_rgb_tile(
                    int(row["origin_x"]),
                    int(row["origin_y"]),
                    tile_size,
                    pad_value=int(row["pad_value"]),
                )
        image_array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
        target = build_mask_target(self.targets_by_tile[row["tile_id"]], tile_size, tile_size)
        source_class_ids = target["labels"].clone()
        if self.task_mode == "single_tls":
            target["labels"] = torch.ones_like(target["labels"])
        meta = {
            "tile_id": row["tile_id"],
            "wsi_id": row["wsi_id"],
            "split_v2": row["split_v2"],
            "source": str(source),
            "origin_x": int(row["origin_x"]),
            "origin_y": int(row["origin_y"]),
            "tile_size_level0": tile_size,
            "padding": padding,
            "instance_ids": [item["instance_id"] for item in self.targets_by_tile[row["tile_id"]]],
            "source_class_ids": source_class_ids.tolist(),
            "task_mode": self.task_mode,
            "image_source": "rgb_cache" if cache_path is not None and cache_path.exists() else "raw_wsi",
        }
        return image_tensor, target, meta


def collate_tiles(batch):
    """Keep variable-length instance targets as lists for torchvision."""

    images, targets, metadata = zip(*batch)
    return list(images), list(targets), list(metadata)
