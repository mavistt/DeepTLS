#!/usr/bin/env python3
"""Compute a threshold sweep from independent WSI-grid predictions.

Each WSI contributes false positives to the denominator, while GT boxes come
from the XML-derived target map.  Results are explicitly provisional until XML
annotation completeness is verified by a domain expert.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from evaluate_wsi_grid_results import box_iou, read_csv


def match_count(gt_boxes: list[list[float]], detections: list[dict[str, Any]], threshold: float, iou_threshold: float) -> tuple[int, int]:
    candidates: list[tuple[float, int, int]] = []
    for pred_index, detection in enumerate(detections):
        if float(detection.get("score", 0.0)) < threshold:
            continue
        pred_box = [float(value) for value in detection["box_global_level0"]]
        for gt_index, gt_box in enumerate(gt_boxes):
            candidates.append((box_iou(pred_box, gt_box), pred_index, gt_index))
    used_pred: set[int] = set()
    used_gt: set[int] = set()
    for iou, pred_index, gt_index in sorted(candidates, reverse=True):
        if iou < iou_threshold or pred_index in used_pred or gt_index in used_gt:
            continue
        used_pred.add(pred_index)
        used_gt.add(gt_index)
    prediction_count = sum(float(item.get("score", 0.0)) >= threshold for item in detections)
    return len(used_gt), prediction_count - len(used_gt)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deeptls-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--prediction-dir", type=Path, default=None)
    parser.add_argument("--target-map", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--thresholds", default="0.01,0.02,0.05,0.1,0.2,0.3,0.5,0.7,0.9")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    args = parser.parse_args()
    root = args.deeptls_root.resolve()
    prediction_dir = args.prediction_dir or (root / "reports/deeptls/wsi_grid_predictions")
    prediction_paths = sorted(prediction_dir.glob("*.json"))
    if not prediction_paths:
        raise FileNotFoundError("No WSI-grid prediction JSON files were found")
    target_map = args.target_map or (root / "data/manifests/deeptls/deeptls_rgb_tile_complete_s1024_v2_target_map.csv")
    gt_by_wsi: dict[str, list[list[float]]] = defaultdict(list)
    seen_instances: set[tuple[str, str]] = set()
    for row in read_csv(target_map):
        instance_key = (row["wsi_id"], row.get("instance_id", ""))
        if instance_key in seen_instances:
            continue
        seen_instances.add(instance_key)
        gt_by_wsi[row["wsi_id"]].append([float(row[name]) for name in ("original_bbox_xmin", "original_bbox_ymin", "original_bbox_xmax", "original_bbox_ymax")])
    payloads = [(json.loads(path.read_text(encoding="utf-8")), path) for path in prediction_paths]
    thresholds = [float(value) for value in args.thresholds.split(",") if value.strip()]
    total_gt = sum(len(gt_by_wsi.get(str(payload["wsi_id"]), [])) for payload, _ in payloads)
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        total_tp = 0
        total_fp = 0
        for payload, _ in payloads:
            tp, fp = match_count(gt_by_wsi.get(str(payload["wsi_id"]), []), payload.get("global_instances", []), threshold, args.iou_threshold)
            total_tp += tp
            total_fp += fp
        wsi_count = len(payloads)
        rows.append({
            "status": "PROVISIONAL_BLOCKED_ANNOTATION_COMPLETENESS",
            "score_threshold": threshold,
            "iou_threshold": args.iou_threshold,
            "wsi_count": wsi_count,
            "gt_count_from_xml": total_gt,
            "true_positive": total_tp,
            "false_positive": total_fp,
            "false_negative": total_gt - total_tp,
            "sensitivity": total_tp / total_gt if total_gt else 0.0,
            "false_positives_per_wsi": total_fp / wsi_count if wsi_count else 0.0,
            "annotation_completeness": "UNVERIFIED",
        })
    output = args.output or (root / "reports/deeptls/froc_results.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"status": rows[0]["status"], "output": str(output), "wsi_count": len(payloads), "threshold_count": len(rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
