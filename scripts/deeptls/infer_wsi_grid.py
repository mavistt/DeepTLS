#!/usr/bin/env python3
"""Independent fixed-grid WSI inference smoke/pilot for DeepTLS.

Grid origins depend only on WSI dimensions, tile size and stride.  They never
read annotation coordinates, so this path is suitable for actual inference;
annotation comparison remains a separate, completeness-gated evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--wsi-id", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=768)
    parser.add_argument("--max-tiles", type=int, default=16, help="0 means all independent-grid tiles")
    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    args.device = torch.device(args.device)
    manifest = read_csv(args.deeptls_root / "data/manifests/deeptls/deeptls_rgb_tile_complete_s1024_v2_manifest.csv")
    matches = [row for row in manifest if row.get("wsi_id") == args.wsi_id]
    if not matches:
        raise ValueError(f"WSI not present in manifest: {args.wsi_id}")
    wsi_row = matches[0]
    source = resolve_raw_wsi(args.old_root, wsi_row)

    model = build_maskrcnn(
        num_classes=2,
        variant="resnet50_fpn_v2",
        min_size=args.tile_size,
        max_size=args.tile_size,
        weights=None,
        rpn_pre_nms_top_n_train=50,
        rpn_post_nms_top_n_train=20,
        rpn_pre_nms_top_n_test=50,
        rpn_post_nms_top_n_test=20,
        box_detections_per_img=100,
    )[0]
    state = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state["model_state"])
    model.to(args.device).eval()

    tiles = []
    detections = []
    with AslideWSI(source, args.old_root) as reader:
        width, height = reader.dimensions
        origins = grid_origins(width, height, args.tile_size, args.stride)
        if args.max_tiles > 0:
            origins = origins[: args.max_tiles]
        with torch.no_grad():
            for tile_index, (origin_x, origin_y) in enumerate(origins):
                image, padding = reader.read_rgb_tile(origin_x, origin_y, args.tile_size, pad_value=255)
                tensor = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
                prediction = model([tensor.to(args.device)])[0]
                boxes = prediction["boxes"].detach().cpu().numpy()
                scores = prediction["scores"].detach().cpu().numpy()
                keep = scores >= args.score_threshold
                tile_detections = []
                for box, score in zip(boxes[keep], scores[keep]):
                    global_box = [float(box[0] + origin_x), float(box[1] + origin_y), float(box[2] + origin_x), float(box[3] + origin_y)]
                    tile_detections.append({"box_global_level0": global_box, "score": float(score)})
                    detections.append({"tile_index": tile_index, "origin_x": origin_x, "origin_y": origin_y, **tile_detections[-1]})
                tiles.append({"tile_index": tile_index, "origin_x": origin_x, "origin_y": origin_y, "padding": padding, "detections": tile_detections})

    output = args.output or (args.deeptls_root / "reports/deeptls" / f"stage1_grid_inference_{args.wsi_id}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "PASS_WITH_LIMITATION",
        "wsi_id": args.wsi_id,
        "source": str(source),
        "checkpoint": str(args.checkpoint),
        "tile_size": args.tile_size,
        "stride": args.stride,
        "independent_grid": True,
        "uses_annotation_coordinates": False,
        "wsi_dimensions_level0": [width, height],
        "candidate_tile_count": len(origins),
        "processed_tile_count": len(tiles),
        "detection_count_before_global_nms": len(detections),
        "score_threshold": args.score_threshold,
        "tiles": tiles,
        "limitations": [
            "This is an inference-path smoke/pilot output; global cross-tile NMS and tissue/negative filtering are not yet formalized.",
            "Annotation completeness is not verified, so no WSI recall/precision claim is made.",
        ],
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(output), "processed_tile_count": len(tiles), "detection_count": len(detections)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
