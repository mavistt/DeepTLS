#!/usr/bin/env python3
"""Run one official torchvision Mask R-CNN target/forward compatibility smoke.

The test reads a raw WSI tile through the independent DeepTLS reader, builds
TLS instance masks from the preserved clipped XML polygons, performs one
training-mode loss forward (and one backward pass), then performs one eval
forward.  It does not download weights, install dependencies, or update model
parameters.  Cell Mask R-CNN remains unavailable because cell-level GT was not
found in the audited inputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.masks import polygon_bbox, rasterize_polygon
from deeptls.models import build_maskrcnn
from deeptls.wsi import AslideWSI


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def resolve_path(old_root: Path, row: dict[str, str]) -> Path:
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


def choose_tile(sample_rows: list[dict[str, str]], tile_rows: list[dict[str, str]], requested: str | None) -> dict[str, str]:
    by_id = {row["tile_id"]: row for row in tile_rows}
    if requested:
        if requested not in by_id:
            raise KeyError(f"tile_id not found: {requested}")
        return by_id[requested]
    pass_ids = [row["tile_id"] for row in sample_rows if row.get("status") == "PASS"]
    for tile_id in pass_ids:
        if tile_id in by_id:
            return by_id[tile_id]
    if tile_rows:
        return sorted(tile_rows, key=lambda row: (row["split_v2"], row["wsi_id"], row["tile_id"]))[0]
    raise RuntimeError("empty RGB tile manifest")


def build_target(target_rows: list[dict[str, str]], width: int, height: int):
    import torch

    boxes: list[list[float]] = []
    labels: list[int] = []
    masks: list[Any] = []
    instance_ids: list[str] = []
    for row in target_rows:
        points = json.loads(row["polygon_points_tile_clipped_json"])
        bbox = polygon_bbox(points)
        if bbox is None:
            raise ValueError(f"target has no polygon points: {row.get('instance_id')}")
        xmin, ymin, xmax, ymax = bbox
        if xmax <= xmin or ymax <= ymin:
            raise ValueError(f"target has degenerate box: {row.get('instance_id')} {bbox}")
        mask = rasterize_polygon(points, width, height)
        if int(mask.sum()) <= 0:
            raise ValueError(f"target rasterized to empty mask: {row.get('instance_id')}")
        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(int(row["class_id"]) + 1)  # torchvision reserves label 0 for background
        masks.append(mask)
        instance_ids.append(row["instance_id"])
    if not masks:
        raise RuntimeError("selected tile contains no TLS instances")
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "masks": torch.from_numpy(__import__("numpy").stack(masks)).to(dtype=torch.uint8),
        "image_id": torch.tensor([0], dtype=torch.int64),
        "area": torch.tensor(
            [(box[2] - box[0]) * (box[3] - box[1]) for box in boxes], dtype=torch.float32
        ),
        "iscrowd": torch.zeros((len(masks),), dtype=torch.int64),
        "_instance_ids": instance_ids,
    }


def move_target(target: dict[str, Any], device):
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in target.items()
        if not key.startswith("_")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--tile-id", default=None)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda:0"))
    parser.add_argument("--requested-variant", default="resnet50_fpn_v2")
    parser.add_argument("--min-size", type=int, default=256)
    parser.add_argument("--max-size", type=int, default=256)
    parser.add_argument("--input-prefix", default="deeptls_rgb_tile")
    parser.add_argument("--sample-report-prefix", default="phase4")
    parser.add_argument("--report-prefix", default="phase5_maskrcnn_smoke")
    args = parser.parse_args()

    import numpy as np
    import torch
    from PIL import Image

    data_root = args.deeptls_root / "data/manifests/deeptls"
    report_root = args.deeptls_root / "reports/deeptls"
    wsi_rows = {row["wsi_id"]: row for row in read_csv(data_root / "deeptls_wsi_manifest.csv")}
    tile_rows = read_csv(data_root / f"{args.input_prefix}_manifest.csv")
    target_rows_all = read_csv(data_root / f"{args.input_prefix}_target_map.csv")
    sample_path = report_root / f"{args.sample_report_prefix}_rgb_tile_samples.csv"
    sample_rows = read_csv(sample_path) if sample_path.exists() else []
    tile = choose_tile(sample_rows, tile_rows, args.tile_id)
    targets_for_tile = [row for row in target_rows_all if row["tile_id"] == tile["tile_id"]]
    if not targets_for_tile:
        raise RuntimeError(f"no target rows for selected tile {tile['tile_id']}")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()

    width = int(tile["tile_size_level0"])
    height = width
    source = resolve_path(args.old_root, wsi_rows[tile["wsi_id"]])
    with AslideWSI(source, args.old_root) as reader:
        image, padding = reader.read_rgb_tile(
            int(tile["origin_x"]), int(tile["origin_y"]), width, pad_value=int(tile["pad_value"])
        )
    image_array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
    target = build_target(targets_for_tile, width, height)
    instance_ids = list(target.pop("_instance_ids"))
    target_device = move_target(target, device)
    image_device = image_tensor.to(device)

    started = time.perf_counter()
    model, resolved_variant, constructor_name = build_maskrcnn(
        num_classes=3,
        variant=args.requested_variant,
        min_size=args.min_size,
        max_size=args.max_size,
        rpn_pre_nms_top_n_train=50,
        rpn_post_nms_top_n_train=20,
        rpn_pre_nms_top_n_test=50,
        rpn_post_nms_top_n_test=20,
        box_detections_per_img=10,
    )
    model.to(device)
    model.train()
    losses = model([image_device], [target_device])
    loss_values = {key: float(value.detach().cpu()) for key, value in losses.items()}
    total_loss = sum(losses.values())
    if not torch.isfinite(total_loss).item():
        raise RuntimeError(f"non-finite Mask R-CNN loss: {loss_values}")
    total_loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    backward_seconds = time.perf_counter() - started

    model.eval()
    with torch.no_grad():
        predictions = model([image_device])
    if len(predictions) != 1:
        raise RuntimeError(f"unexpected prediction batch length: {len(predictions)}")
    prediction_keys = sorted(predictions[0].keys())
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    else:
        peak_memory_mb = None

    result = {
        "status": "PASS_WITH_LIMITATION",
        "task": "TLS instance segmentation smoke",
        "paper_matched_architecture": "NOT_ESTABLISHED",
        "cell_mask_rcnn": "BLOCKED_NOT_FOUND_CELL_GT",
        "torchvision_constructor": constructor_name,
        "requested_variant": args.requested_variant,
        "resolved_variant": resolved_variant,
        "model_class": type(model).__module__ + "." + type(model).__name__,
        "weights": None,
        "weights_backbone": None,
        "weights_downloaded": False,
        "num_classes": 3,
        "device": str(device),
        "torch_version": torch.__version__,
        "torchvision_version": __import__("torchvision").__version__,
        "tile_id": tile["tile_id"],
        "input_prefix": args.input_prefix,
        "wsi_id": tile["wsi_id"],
        "split_v2": tile["split_v2"],
        "raw_wsi": str(source),
        "image_shape_chw": list(image_tensor.shape),
        "resize_min_size": args.min_size,
        "resize_max_size": args.max_size,
        "target_instance_count": len(instance_ids),
        "target_class_ids": [int(row["class_id"]) + 1 for row in targets_for_tile],
        "target_instance_ids": instance_ids,
        "padding": padding,
        "losses": loss_values,
        "loss_total": float(total_loss.detach().cpu()),
        "backward_once": True,
        "backward_seconds": backward_seconds,
        "prediction_keys": prediction_keys,
        "prediction_count": int(predictions[0]["boxes"].shape[0]),
        "cuda_peak_memory_mb": peak_memory_mb,
        "notes": [
            "This is a compatibility smoke test, not a training run or paper reproduction result.",
            "No model weights were downloaded; the model is randomly initialized.",
            "TLS polygons come from the audited XML-derived clipped target map.",
            "Cell-level GT was not found, so Cell Mask R-CNN is not executed.",
        ],
    }
    report_root.mkdir(parents=True, exist_ok=True)
    output_json = report_root / f"{args.report_prefix}.json"
    output_md = report_root / f"{args.report_prefix}.md"
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output_md.write_text(
        "# DeepTLS Phase 5 — Official Mask R-CNN smoke\n\n"
        f"- Status: **{result['status']}**\n"
        f"- Constructor: `{constructor_name}`; resolved variant: `{resolved_variant}`\n"
        f"- Device: `{device}`; weights downloaded: **{result['weights_downloaded']}**\n"
        f"- Tile: `{tile['tile_id']}` ({tile['split_v2']}); TLS targets: {len(instance_ids)}\n"
        f"- Loss total: `{result['loss_total']:.6f}`; predictions: {result['prediction_count']}\n"
        f"- Cell Mask R-CNN: **{result['cell_mask_rcnn']}**\n\n"
        "This confirms target compatibility with an official, randomly initialized "
        "torchvision Mask R-CNN only. It is not evidence of paper-matched weights, "
        "Swin/SENet integration, or reproduction accuracy.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

