#!/usr/bin/env python3
"""Sweep post-RoI score thresholds on frozen V2 validation tiles.

Predictions are collected once with ``roi_heads.score_thresh=0`` and then
filtered in memory.  This isolates score calibration from retraining while
recording the fixed RPN/post-NMS capacity used by the checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from deeptls.dataset import DeepTLSTileDataset
from train_single_tls import average_precision, make_model, mask_iou, one_to_one_matches


def metric_at_threshold(items: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    per_instance: list[dict[str, Any]] = []
    pred_count = 0
    gt_count = 0
    ap_items: list[dict[str, Any]] = []
    for item in items:
        keep = item["scores"] >= threshold
        boxes = item["boxes"][keep]
        scores = item["scores"][keep]
        labels = item["labels"][keep]
        masks = item["masks"][keep]
        gt_boxes = item["gt_boxes"]
        gt_labels = item["gt_labels"]
        gt_masks = item["gt_masks"]
        matches = one_to_one_matches(gt_boxes, boxes, gt_labels, labels, False)
        gt_count += len(gt_boxes)
        pred_count += len(boxes)
        ap_items.append({"gt_boxes": gt_boxes, "pred_boxes": boxes, "pred_scores": scores})
        for gt_index in range(len(gt_boxes)):
            match = matches.get(gt_index)
            if match is None:
                box_iou_value, mask_iou_value, score = 0.0, 0.0, 0.0
                recovered_box = False
                recovered_mask = False
            else:
                pred_index, box_iou_value = match
                score = float(scores[pred_index])
                mask_iou_value = mask_iou(gt_masks[gt_index], masks[pred_index])
                recovered_box = box_iou_value >= 0.5
                recovered_mask = mask_iou_value >= 0.5
            per_instance.append({
                "source_class_id": int(item["source_class_ids"][gt_index]),
                "box_iou": float(box_iou_value),
                "mask_iou": float(mask_iou_value),
                "score": score,
                "recovered_box": recovered_box,
                "recovered_mask": recovered_mask,
            })
    box_tp = sum(row["recovered_box"] for row in per_instance)
    mask_tp = sum(row["recovered_mask"] for row in per_instance)
    recall = box_tp / gt_count if gt_count else 0.0
    precision = box_tp / pred_count if pred_count else 0.0
    by_source: dict[str, dict[str, float | int]] = {}
    for source_id in (0, 1):
        subset = [row for row in per_instance if row["source_class_id"] == source_id]
        by_source[str(source_id)] = {
            "gt_count": len(subset),
            "box_recall_iou_0_5": sum(row["recovered_box"] for row in subset) / len(subset) if subset else 0.0,
            "mask_recall_iou_0_5": sum(row["recovered_mask"] for row in subset) / len(subset) if subset else 0.0,
            "mean_matched_score": float(np.mean([row["score"] for row in subset if row["score"] > 0])) if any(row["score"] > 0 for row in subset) else 0.0,
        }
    count_errors = [int(np.sum(item["scores"] >= threshold)) - len(item["gt_boxes"]) for item in items]
    return {
        "score_threshold": threshold,
        "gt_count": gt_count,
        "prediction_count": pred_count,
        "box_recall_iou_0_5": recall,
        "mask_recall_iou_0_5": mask_tp / gt_count if gt_count else 0.0,
        "precision_iou_0_5": precision,
        "f1_iou_0_5": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "ap50": average_precision(ap_items, 0.5),
        "ap75": average_precision(ap_items, 0.75),
        "count_mae": float(np.mean(np.abs(np.asarray(count_errors, dtype=np.float64)))) if count_errors else 0.0,
        "count_bias": float(np.mean(np.asarray(count_errors, dtype=np.float64))) if count_errors else 0.0,
        "by_source_class": json.dumps(by_source, ensure_ascii=False, sort_keys=True),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--manifest-prefix", default="deeptls_rgb_tile_complete_s1024_v2")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    parser.add_argument("--checkpoint", action="append", nargs=2, metavar=("LABEL", "PATH"), required=True)
    parser.add_argument("--max-tiles", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    import torch

    args.deeptls_root = args.deeptls_root.resolve()
    args.old_root = args.old_root.resolve()
    args.cache_dir = (args.cache_dir or (args.deeptls_root / "data/cache/rgb_s1024_v2")).resolve()
    args.device = torch.device(args.device)
    data_root = args.deeptls_root / "data/manifests/deeptls"
    dataset = DeepTLSTileDataset(
        manifest_path=data_root / f"{args.manifest_prefix}_manifest.csv",
        target_map_path=data_root / f"{args.manifest_prefix}_target_map.csv",
        old_root=args.old_root,
        split="val",
        task_mode="single_tls",
        rgb_cache_dir=args.cache_dir,
    )
    if args.max_tiles is not None:
        dataset.rows = dataset.rows[: max(0, int(args.max_tiles))]
    missing = [row["tile_id"] for row in dataset.rows if not (args.cache_dir / f"{row['tile_id']}.png").exists()]
    if missing:
        raise RuntimeError(f"cache missing {len(missing)} validation tiles")

    output = args.output or (args.deeptls_root / "reports/deeptls/score_threshold_analysis.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    for label, checkpoint_path_text in args.checkpoint:
        checkpoint_path = Path(checkpoint_path_text)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        input_size = int(checkpoint.get("input_size", 512))
        model = make_model(None, input_size)
        model.load_state_dict(checkpoint["model_state"])
        model.to(args.device)
        model.eval()
        model.roi_heads.score_thresh = 0.0
        items: list[dict[str, Any]] = []
        started = time.perf_counter()
        with torch.no_grad():
            for index in range(len(dataset)):
                image, target, meta = dataset[index]
                prediction = model([image.to(args.device)])[0]
                items.append({
                    "boxes": prediction["boxes"].detach().cpu().numpy(),
                    "scores": prediction["scores"].detach().cpu().numpy(),
                    "labels": prediction["labels"].detach().cpu().numpy(),
                    "masks": (prediction["masks"].detach().cpu().numpy()[:, 0] >= 0.5) if "masks" in prediction else np.zeros((0, input_size, input_size), dtype=bool),
                    "gt_boxes": target["boxes"].numpy(),
                    "gt_labels": target["labels"].numpy(),
                    "gt_masks": target["masks"].numpy().astype(bool),
                    "source_class_ids": np.asarray(meta["source_class_ids"], dtype=np.int64) - 1,
                })
                if index == 0 or (index + 1) % 50 == 0:
                    print(json.dumps({"checkpoint": label, "evaluation_tile": index + 1, "tiles": len(dataset)}), flush=True)
        for threshold in sorted(set(args.thresholds)):
            metric = metric_at_threshold(items, float(threshold))
            all_rows.append({"checkpoint_label": label, "checkpoint": str(checkpoint_path), "input_size": input_size, "rpn_post_nms_top_n_test": 20, "elapsed_seconds": time.perf_counter() - started, **metric})
        del model
        if args.device.type == "cuda":
            torch.cuda.empty_cache()

    fields = list(all_rows[0]) if all_rows else []
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    print(json.dumps({"status": "PASS", "output": str(output), "rows": len(all_rows), "validation_tiles": len(dataset)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
