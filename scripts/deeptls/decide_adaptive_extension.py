#!/usr/bin/env python3
"""Decide whether a seed/candidate should extend from 10 to 15 or 20 epochs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    if args.log.exists():
        for line in args.log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("epoch_complete") and row.get("metrics"):
                rows.append({"epoch": int(row["epoch_complete"]), **row["metrics"]})
    current = max((row["epoch"] for row in rows), default=0)
    target = current
    reason = "not_enough_completed_validation_epochs"
    if current in (10, 15) and len(rows) >= 3:
        last = rows[-1]
        previous = rows[:-1]
        best_box = max(float(row.get("box_recall_iou_0_5", 0.0)) for row in previous)
        best_mask = max(float(row.get("mask_recall_iou_0_5", 0.0)) for row in previous)
        best_f1 = max(float(row.get("f1_iou_0_5", 0.0)) for row in previous)
        best_ap = max(float(row.get("ap50", 0.0)) for row in previous)
        improving = (
            float(last.get("box_recall_iou_0_5", 0.0)) >= best_box + 0.01
            or float(last.get("mask_recall_iou_0_5", 0.0)) >= best_mask + 0.01
            or float(last.get("f1_iou_0_5", 0.0)) >= best_f1 + 0.02
            or float(last.get("ap50", 0.0)) >= best_ap + 0.02
        )
        best_epoch = max(rows, key=lambda row: float(row.get("box_recall_iou_0_5", 0.0)))["epoch"]
        recent_best = best_epoch >= current - 1
        if improving or recent_best:
            target = 15 if current == 10 else 20
            reason = "validation_recall_or_secondary_metric_still_improving"
        else:
            reason = "validation_metrics_plateaued"
    result = {
        "current_epoch": current,
        "target_epoch": target,
        "extend": target > current,
        "reason": reason,
        "rule": "extend when final validation epoch improves Box/Mask Recall by >=0.01, F1/AP50 by >=0.02, or best Box Recall is in the last two epochs; cap at 20",
        "log": str(args.log),
    }
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
