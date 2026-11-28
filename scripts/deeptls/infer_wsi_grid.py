#!/usr/bin/env python3
"""Independent tissue-aware WSI grid inference with global deduplication.

This path never reads annotation coordinates. It generates an overlapping grid,
filters near-white tiles by a recorded tissue fraction, restores boxes and
binary masks to Level-0 coordinates, and performs conservative global
cross-tile deduplication. Annotation comparison remains separate and
provisional while completeness is unresolved.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import nms as torchvision_nms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deeptls.dataset import read_csv, resolve_raw_wsi
from deeptls.models import build_maskrcnn
from deeptls.wsi import AslideWSI


def grid_origins(width: int, height: int, tile_size: int, stride: int):
    def axis(length: int):
        values = list(range(0, max(1, length - tile_size + 1), stride))
        last = max(0, length - tile_size)
        if not values or values[-1] != last:
            values.append(last)
        return sorted(set(values))

    return [(x, y) for y in axis(height) for x in axis(width)]


def box_iou(a, b) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def rle_encode(mask: np.ndarray) -> list[int]:
    flat = np.asarray(mask, dtype=np.uint8).reshape(-1)
    padded = np.concatenate(([0], flat, [0]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return np.diff(changes).astype(int).tolist()


def serialize_mask(mask: np.ndarray, origin_x: int, origin_y: int) -> dict:
    return {
        "format": "binary_mask_rle_row_major_starting_with_zero_run",
        "size_hw": [int(mask.shape[0]), int(mask.shape[1])],
        "origin_level0_xy": [int(origin_x), int(origin_y)],
        "rle_row_major": rle_encode(mask),
    }


def deduplicate(detections: list[dict], iou_threshold: float) -> tuple[list[dict], int]:
    if not detections:
        return [], 0

    # The previous Python ``any(box_iou(...))`` loop was O(N^2) in the number
    # of tile detections and became impractical for dense WSI outputs.  NMS
    # implements the same descending-score box-IoU suppression in vectorized
    # Torch code while preserving the persisted detection schema.
    order = sorted(
        range(len(detections)),
        key=lambda index: (-float(detections[index]["score"]), detections[index]["tile_index"]),
    )
    boxes = torch.tensor(
        [detections[index]["box_global_level0"] for index in order],
        dtype=torch.float32,
    )
    scores = torch.tensor(
        [float(detections[index]["score"]) for index in order],
        dtype=torch.float32,
    )
    kept_relative = torchvision_nms(boxes, scores, float(iou_threshold)).tolist()
    kept = []
    for global_index, relative_index in enumerate(kept_relative):
        candidate = dict(detections[order[relative_index]])
        candidate["global_instance_index"] = global_index
        kept.append(candidate)
    return kept, len(detections) - len(kept)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--wsi-id", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=768)
    parser.add_argument("--max-tiles", type=int, default=0, help="0 means all independent-grid tiles")
    parser.add_argument("--batch-size", type=int, default=4, help="number of tissue tiles per model forward pass")
    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--min-tissue-fraction", type=float, default=0.05)
    parser.add_argument("--global-dedupe-iou", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    args.device = torch.device(args.device)
    started_at = time.monotonic()

    wsi_manifest = read_csv(args.deeptls_root / "data/manifests/deeptls/deeptls_wsi_manifest.csv")
    matches = [row for row in wsi_manifest if row.get("wsi_id") == args.wsi_id]
    if not matches:
        raise ValueError(f"WSI not present in WSI manifest: {args.wsi_id}")
    source = resolve_raw_wsi(args.old_root, matches[0])
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    input_size = int(checkpoint.get("input_size", 512))
    model = build_maskrcnn(
        num_classes=2,
        variant="resnet50_fpn_v2",
        min_size=input_size,
        max_size=input_size,
        weights=None,
        rpn_pre_nms_top_n_train=50,
        rpn_post_nms_top_n_train=20,
        rpn_pre_nms_top_n_test=50,
        rpn_post_nms_top_n_test=20,
        box_detections_per_img=100,
    )[0]
    model.load_state_dict(checkpoint["model_state"])
    model.to(args.device).eval()
    model.roi_heads.score_thresh = args.score_threshold
    model.roi_heads.detections_per_img = 100

    tiles: list[dict] = []
    detections: list[dict] = []
    skipped_low_tissue = 0

    def process_batch(pending: list[dict]) -> None:
        """Run a small fixed-size batch while preserving the per-tile output schema."""
        if not pending:
            return
        predictions = model([item["tensor"].to(args.device) for item in pending])
        for item, prediction in zip(pending, predictions):
            origin_x = item["origin_x"]
            origin_y = item["origin_y"]
            tile_index = item["tile_index"]
            padding = item["padding"]
            tissue_fraction = item["tissue_fraction"]
            boxes = prediction["boxes"].detach().cpu().numpy()
            scores = prediction["scores"].detach().cpu().numpy()
            masks = (prediction["masks"].detach().cpu().numpy()[:, 0] >= 0.5) if "masks" in prediction else np.zeros((0, args.tile_size, args.tile_size), dtype=bool)
            labels = prediction["labels"].detach().cpu().numpy() if "labels" in prediction else np.ones((len(boxes),), dtype=np.int64)
            tile_count = 0
            for det_index, (box, score) in enumerate(zip(boxes, scores)):
                if float(score) < args.score_threshold:
                    continue
                mask = masks[det_index] if det_index < len(masks) else np.zeros((args.tile_size, args.tile_size), dtype=bool)
                detection = {
                    "tile_index": tile_index,
                    "origin_x": origin_x,
                    "origin_y": origin_y,
                    "tile_detection_index": int(det_index),
                    "label": int(labels[det_index]) if det_index < len(labels) else 1,
                    "score": float(score),
                    "box_tile": [float(value) for value in box],
                    "box_global_level0": [float(box[0] + origin_x), float(box[1] + origin_y), float(box[2] + origin_x), float(box[3] + origin_y)],
                    "mask_global_level0": serialize_mask(mask, origin_x, origin_y),
                }
                detections.append(detection)
                tile_count += 1
            tiles.append({"tile_index": tile_index, "origin_x": origin_x, "origin_y": origin_y, "tissue_fraction": tissue_fraction, "status": "PROCESSED", "padding": padding, "detection_count": tile_count})
        pending.clear()

    with AslideWSI(source, args.old_root) as reader:
        width, height = reader.dimensions
        origins = grid_origins(width, height, args.tile_size, args.stride)
        candidate_tile_count = len(origins)
        if args.max_tiles > 0:
            origins = origins[: args.max_tiles]
        pending: list[dict] = []
        with torch.inference_mode():
            for tile_index, (origin_x, origin_y) in enumerate(origins):
                image, padding = reader.read_rgb_tile(origin_x, origin_y, args.tile_size, pad_value=255)
                image_array = np.asarray(image, dtype=np.uint8)
                tissue_fraction = float(np.mean(np.any(image_array < 245, axis=2)))
                if tissue_fraction < args.min_tissue_fraction:
                    skipped_low_tissue += 1
                    tiles.append({"tile_index": tile_index, "origin_x": origin_x, "origin_y": origin_y, "tissue_fraction": tissue_fraction, "status": "SKIP_LOW_TISSUE", "padding": padding})
                    continue
                tensor = torch.from_numpy(image_array.copy()).permute(2, 0, 1).float() / 255.0
                pending.append({
                    "tile_index": tile_index,
                    "origin_x": int(origin_x),
                    "origin_y": int(origin_y),
                    "padding": padding,
                    "tissue_fraction": tissue_fraction,
                    "tensor": tensor,
                })
                if len(pending) >= max(1, args.batch_size):
                    process_batch(pending)
                if (tile_index + 1) % 100 == 0:
                    elapsed = time.monotonic() - started_at
                    print(json.dumps({"status": "PROGRESS", "wsi_id": args.wsi_id, "tile_index": tile_index, "candidate_tile_count": candidate_tile_count, "processed_tile_count": len(tiles), "detections": len(detections), "elapsed_seconds": round(elapsed, 1)}, ensure_ascii=False), flush=True)
            process_batch(pending)

    # Batch flushing can temporarily append processed records after later skipped
    # tiles; restore the original grid order in the persisted manifest.
    tiles.sort(key=lambda item: int(item["tile_index"]))

    global_detections, suppressed_count = deduplicate(detections, args.global_dedupe_iou)
    output = args.output or (args.deeptls_root / "reports/deeptls" / f"wsi_grid_inference_{args.wsi_id}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "PROVISIONAL_WSI_INFERENCE",
        "wsi_id": args.wsi_id,
        "source": str(source),
        "checkpoint": str(args.checkpoint),
        "checkpoint_input_size": input_size,
        "tile_size": args.tile_size,
        "stride": args.stride,
        "batch_size": max(1, args.batch_size),
        "independent_grid": True,
        "uses_annotation_coordinates": False,
        "tissue_aware_filter": {"min_tissue_fraction": args.min_tissue_fraction, "skipped_low_tissue": skipped_low_tissue},
        "global_dedupe": {"method": "descending-score global box IoU suppression", "iou_threshold": args.global_dedupe_iou, "suppressed_count": suppressed_count},
        "wsi_dimensions_level0": [width, height],
        "candidate_tile_count": candidate_tile_count,
        "processed_tile_count": sum(tile["status"] == "PROCESSED" for tile in tiles),
        "tile_record_count": len(tiles),
        "detection_count_before_global_dedupe": len(detections),
        "detection_count_after_global_dedupe": len(global_detections),
        "score_threshold": args.score_threshold,
        "global_instances": global_detections,
        "tiles": tiles,
        "limitations": [
            "Annotation completeness is not verified; WSI-level precision/recall/counting is provisional.",
            "Tissue filtering is a transparent near-white heuristic, not a pathologist-verified tissue mask.",
            "Global dedupe is conservative box-IoU suppression; dense adjacent TLS may require further validation.",
        ],
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(output), "candidate_tile_count": candidate_tile_count, "processed_tile_count": result["processed_tile_count"], "detections_before": len(detections), "detections_after": len(global_detections), "suppressed": suppressed_count}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
