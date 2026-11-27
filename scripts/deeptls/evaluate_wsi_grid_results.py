#!/usr/bin/env python3
"""Evaluate independent WSI-grid detections against XML-derived boxes.

The comparison is deliberately labelled provisional: the current XML inventory
has not been verified to contain all negative/positive WSI annotations.  This
script still produces an auditable per-WSI accounting so that score thresholds,
deduplication, and count errors can be inspected before expert confirmation.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def box_iou(a: list[float], b: list[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_boxes(gt_boxes: list[list[float]], detections: list[dict[str, Any]], threshold: float) -> tuple[int, int, int, float]:
    used_gt: set[int] = set()
    pairs: list[tuple[float, int, int]] = []
    for pred_index, detection in enumerate(sorted(detections, key=lambda row: -float(row.get("score", 0.0)))):
        pred_box = [float(value) for value in detection["box_global_level0"]]
        for gt_index, gt_box in enumerate(gt_boxes):
            if gt_index in used_gt:
                continue
            pairs.append((box_iou(pred_box, gt_box), pred_index, gt_index))
    # Greedy maximum-IoU matching is deterministic and avoids score-order
    # dependence when two detections overlap the same annotation.
    matched: list[tuple[float, int, int]] = []
    used_pred: set[int] = set()
    for iou, pred_index, gt_index in sorted(pairs, reverse=True):
        if iou < threshold or pred_index in used_pred or gt_index in used_gt:
            continue
        used_pred.add(pred_index)
        used_gt.add(gt_index)
        matched.append((iou, pred_index, gt_index))
    tp = len(matched)
    fp = len(detections) - tp
    fn = len(gt_boxes) - tp
    mean_iou = sum(item[0] for item in matched) / tp if tp else 0.0
    return tp, fp, fn, mean_iou


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deeptls-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--target-map", type=Path, default=None)
    parser.add_argument("--prediction-dir", type=Path, default=None)
    parser.add_argument("--prediction", action="append", type=Path, default=[])
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.deeptls_root.resolve()
    target_map = args.target_map or (root / "data/manifests/deeptls/deeptls_rgb_tile_complete_s1024_v2_target_map.csv")
    prediction_dir = args.prediction_dir or (root / "reports/deeptls/wsi_grid_predictions")
    prediction_paths = list(args.prediction)
    if prediction_dir.exists():
        prediction_paths.extend(sorted(prediction_dir.glob("*.json")))
    prediction_paths = sorted({path.resolve() for path in prediction_paths if path.exists()})
    if not prediction_paths:
        raise FileNotFoundError("No WSI-grid prediction JSON files were found")

    gt_by_wsi: dict[str, list[list[float]]] = defaultdict(list)
    seen_instances: set[tuple[str, str]] = set()
    split_by_wsi: dict[str, str] = {}
    for row in read_csv(target_map):
        wsi_id = row["wsi_id"]
        instance_key = (wsi_id, row.get("instance_id", ""))
        if instance_key in seen_instances:
            continue
        seen_instances.add(instance_key)
        gt_by_wsi[wsi_id].append([float(row[name]) for name in ("original_bbox_xmin", "original_bbox_ymin", "original_bbox_xmax", "original_bbox_ymax")])
        split_by_wsi[wsi_id] = row.get("split_v2", "UNKNOWN")

    rows: list[dict[str, Any]] = []
    for path in prediction_paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        wsi_id = str(payload["wsi_id"])
        detections = list(payload.get("global_instances", []))
        gt_boxes = gt_by_wsi.get(wsi_id, [])
        tp, fp, fn, mean_iou = match_boxes(gt_boxes, detections, args.iou_threshold)
        gt_count = len(gt_boxes)
        pred_count = len(detections)
        rows.append({
            "status": "PROVISIONAL_BLOCKED_ANNOTATION_COMPLETENESS",
            "wsi_id": wsi_id,
            "split_v2": split_by_wsi.get(wsi_id, "UNKNOWN"),
            "prediction_file": str(path),
            "checkpoint": payload.get("checkpoint", ""),
            "tile_size": payload.get("tile_size", ""),
            "stride": payload.get("stride", ""),
            "score_threshold": payload.get("score_threshold", ""),
            "global_dedupe_iou": payload.get("global_dedupe", {}).get("iou_threshold", ""),
            "gt_count_from_xml": gt_count,
            "prediction_count": pred_count,
            "true_positive_iou_0_5": tp,
            "false_positive": fp,
            "false_negative": fn,
            "recall_iou_0_5": tp / gt_count if gt_count else 0.0,
            "precision_iou_0_5": tp / pred_count if pred_count else 0.0,
            "count_error": pred_count - gt_count,
            "mean_matched_iou": mean_iou,
            "annotation_completeness": "UNVERIFIED",
        })
    output = args.output or (root / "reports/deeptls/wsi_level_evaluation.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["status"]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"status": rows[0]["status"] if rows else "NO_ROWS", "output": str(output), "prediction_files": len(rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
