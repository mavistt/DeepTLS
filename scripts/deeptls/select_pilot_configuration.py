#!/usr/bin/env python3
"""Select a recall-first candidate from completed Val pilot summaries.

This is a transparent pilot gate only.  It never reads Split V2 Test and does
not declare the final model; the selected configuration must still pass the
three-seed and final Train+Val gates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deeptls-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root = args.deeptls_root.resolve()
    report_root = root / "reports/deeptls"
    candidates: list[dict] = []
    patterns = [
        ("natural_baseline", "stage1_natural_epoch_baseline_s1024_i512_summary.json"),
        ("scale", "stage2_scale_s*_natural_pilot_summary.json"),
        ("sampling", "stage3_sampling_*_pilot_summary.json"),
        ("augmentation", "stage4_aug_*_pilot_summary.json"),
    ]
    for family, pattern in patterns:
        paths = [report_root / pattern] if "*" not in pattern else sorted(report_root.glob(pattern))
        for path in paths:
            payload = load(path)
            metrics = payload.get("final_epoch_metrics", {})
            if not payload or payload.get("status", "").startswith("FAIL") or not metrics:
                continue
            box = float(payload.get("best_box_recall_iou_0_5", metrics.get("box_recall_iou_0_5", 0.0)))
            mask = float(metrics.get("mask_recall_iou_0_5", 0.0))
            precision = float(metrics.get("precision_iou_0_5", 0.0))
            candidates.append({
                "family": family,
                "experiment_id": path.stem.replace("_summary", ""),
                "summary_path": str(path),
                "manifest_prefix": payload.get("manifest_prefix", "deeptls_rgb_tile_complete_s1024_v2"),
                "input_size": int(payload.get("input_size", 512)),
                "sampling": payload.get("sampling", "Natural"),
                "augmentation": payload.get("augmentation", "none"),
                "box_recall_iou_0_5": box,
                "mask_recall_iou_0_5": mask,
                "precision_iou_0_5": precision,
                "f1_iou_0_5": float(metrics.get("f1_iou_0_5", 0.0)),
                "count_mae": float(metrics.get("count_mae", 999.0)),
            })
    if not candidates:
        result = {"status": "NO_COMPLETED_PILOTS", "candidates": []}
    else:
        ranked = sorted(candidates, key=lambda row: (row["box_recall_iou_0_5"], row["mask_recall_iou_0_5"], row["precision_iou_0_5"], row["f1_iou_0_5"], -row["count_mae"]), reverse=True)
        result = {
            "status": "PILOT_SELECTION_ONLY",
            "selection_rule": "maximize Val Box Recall@0.5, then Mask Recall@0.5, Precision@0.5, F1; Test untouched",
            "selected": ranked[0],
            "ranked_candidates": ranked,
            "limitations": [
                "Pilot epoch counts may differ from final training and are not sufficient for final claims.",
                "Selection is based on annotation-bearing Val tiles; WSI completeness remains unverified.",
                "The selected configuration must be confirmed with at least three seeds before final Train+Val fitting.",
            ],
        }
    output = args.output or (report_root / "pilot_configuration_selection.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = report_root / "pilot_configuration_selection.md"
    lines = ["# Pilot Configuration Selection", "", f"- Status: **{result['status']}**", f"- Rule: {result.get('selection_rule', 'none')}", ""]
    for rank, row in enumerate(result.get("ranked_candidates", []), 1):
        lines.append(f"{rank}. `{row['experiment_id']}`: Box Recall `{row['box_recall_iou_0_5']:.4f}`; Mask Recall `{row['mask_recall_iou_0_5']:.4f}`; Precision `{row['precision_iou_0_5']:.4f}`")
    lines.extend(["", "This is a pilot gate, not a final model selection. Test remains frozen.", ""])
    md.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": result["status"], "selected": result.get("selected", {}), "candidate_count": len(candidates)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
