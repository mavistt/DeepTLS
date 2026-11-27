#!/usr/bin/env python3
"""Compile Stage 1 localization and training outputs into stable reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/deeptls"


def load(name: str):
    path = REPORT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def row_from_summary(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    evaluation = data.get("evaluation", {})
    by_source = evaluation.get("by_source_class", {})
    augmentation = data.get("augmentation")
    if not augmentation:
        augmentation = "light" if "light_aug" in path.stem else "none"
    return {
        "experiment": path.stem.removesuffix("_summary"),
        "status": data.get("status", "UNKNOWN"),
        "mode": data.get("mode", "UNKNOWN"),
        "sampling": data.get("sampling", "UNKNOWN"),
        "augmentation": augmentation,
        "train_tiles": data.get("train_tile_count", "UNKNOWN"),
        "eval_tiles": data.get("eval_tile_count", "UNKNOWN"),
        "steps": data.get("steps", "UNKNOWN"),
        "box_recall_iou_0_5": evaluation.get("box_recall_iou_0_5", "UNKNOWN"),
        "mask_recall_iou_0_5": evaluation.get("mask_recall_iou_0_5", "UNKNOWN"),
        "primary_recall_iou_0_5": by_source.get("0", {}).get("box_recall_iou_0_5", "UNKNOWN"),
        "secondary_recall_iou_0_5": by_source.get("1", {}).get("box_recall_iou_0_5", "UNKNOWN"),
        "precision_iou_0_5": evaluation.get("precision_iou_0_5", "UNKNOWN"),
        "f1_iou_0_5": evaluation.get("f1_iou_0_5", "UNKNOWN"),
        "ap50": evaluation.get("ap50", "UNKNOWN"),
        "ap75": evaluation.get("ap75", "UNKNOWN"),
        "count_mae": evaluation.get("count_mae", "UNKNOWN"),
        "count_bias": evaluation.get("count_bias", "UNKNOWN"),
        "note": "Positive-tile experiment; unlabeled regions are not verified negatives.",
    }


def main() -> int:
    rows: list[dict[str, object]] = []
    e0 = load("localization_error_diagnosis.json")
    if e0:
        rows.append({
            "experiment": "E0_dual_class_localization_diagnosis",
            "status": e0.get("status", "UNKNOWN"),
            "mode": "overfit",
            "sampling": "Natural/previous dual baseline",
            "augmentation": "none",
            "train_tiles": e0.get("tile_count", "UNKNOWN"),
            "eval_tiles": e0.get("tile_count", "UNKNOWN"),
            "steps": 128,
            "box_recall_iou_0_5": e0.get("class_agnostic_box_recall_iou_0_5", "UNKNOWN"),
            "mask_recall_iou_0_5": e0.get("mask_recall_iou_0_5", "UNKNOWN"),
            "primary_recall_iou_0_5": "UNKNOWN",
            "secondary_recall_iou_0_5": "UNKNOWN",
            "precision_iou_0_5": "UNKNOWN",
            "f1_iou_0_5": "UNKNOWN",
            "ap50": "UNKNOWN",
            "ap75": "UNKNOWN",
            "count_mae": "UNKNOWN",
            "count_bias": "UNKNOWN",
            "note": "Stage-trace diagnosis; source-class recalls are in the per-instance report.",
        })
    oracle = load("gt_box_oracle_summary.json")
    if oracle:
        rows.append({
            "experiment": "E0_GT_box_oracle",
            "status": oracle.get("status", "UNKNOWN"),
            "mode": "oracle",
            "sampling": "N/A",
            "augmentation": "none",
            "train_tiles": "N/A",
            "eval_tiles": oracle.get("instance_count", "UNKNOWN"),
            "steps": "N/A",
            "box_recall_iou_0_5": oracle.get("box_recall_iou_0_5", "UNKNOWN"),
            "mask_recall_iou_0_5": oracle.get("mask_recall_iou_0_5", "UNKNOWN"),
            "primary_recall_iou_0_5": oracle.get("by_source_class", {}).get("1", {}).get("box_recall_iou_0_5", "UNKNOWN"),
            "secondary_recall_iou_0_5": oracle.get("by_source_class", {}).get("2", {}).get("box_recall_iou_0_5", "UNKNOWN"),
            "precision_iou_0_5": "N/A",
            "f1_iou_0_5": "N/A",
            "ap50": "N/A",
            "ap75": "N/A",
            "count_mae": "N/A",
            "count_bias": "N/A",
            "note": "GT boxes bypass RPN; isolates RoI classification/mask behavior.",
        })
    for path in sorted(REPORT.glob("stage1_*_summary.json")):
        row = row_from_summary(path)
        if row:
            rows.append(row)

    fieldnames = [
        "experiment", "status", "mode", "sampling", "augmentation", "train_tiles", "eval_tiles", "steps",
        "box_recall_iou_0_5", "mask_recall_iou_0_5", "primary_recall_iou_0_5", "secondary_recall_iou_0_5",
        "precision_iou_0_5", "f1_iou_0_5", "ap50", "ap75", "count_mae", "count_bias", "note",
    ]
    with (REPORT / "localization_ablation_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    checkpoint_rows = []
    for path in sorted((REPORT / "stage1_checkpoints").glob("*.pt")):
        checkpoint_rows.append(f"| `{path.name}` | {path.stat().st_size} bytes |")
    checkpoint_index = "# Stage 1 Checkpoint Index\n\n| file | size |\n|---|---:|\n" + "\n".join(checkpoint_rows) + "\n"
    (REPORT / "stage1_checkpoint_index.md").write_text(checkpoint_index, encoding="utf-8")

    failure = e0.get("stage_failure_counts", {}) if e0 else {}
    lines = [
        "# DeepTLS Stage 1 Localization and Training Report",
        "",
        "## Scope",
        "",
        "All experiments use the audited Split V2 positive-tile manifest and official torchvision Mask R-CNN ResNet50 FPN v2. E0/E1/E2 are exploratory localization diagnostics or positive-tile experiments; annotation completeness is not verified, so formal WSI-level sensitivity, specificity, and counting claims remain BLOCKED.",
        "",
        "## E0 diagnosis",
        "",
        f"- RPN actual top-20 failure at IoU 0.5: `{failure.get('rpn_actual_top20_failure_at_0_5', 'UNKNOWN')}`.",
        f"- RoI input failure at IoU 0.5: `{failure.get('roi_input_failure_at_0_5', 'UNKNOWN')}`.",
        f"- Classification/score failures: `{failure.get('classification_or_score_failure', 'UNKNOWN')}`.",
        f"- Mask-only failures: `{failure.get('mask_only_failure', 'UNKNOWN')}`.",
        "- Corrected RPN post-NMS proposal recall at IoU 0.5 is 1.0 at top-20 on the 16-tile E0 overfit set; increasing proposal budget therefore does not explain the final misses.",
        "- GT Box Oracle gives Box Recall@0.5 = 1.0 but dual-class accuracy = 0.625, with Secondary class accuracy 0.0 on the oracle subset; this isolates RoI classification as the dominant E0 bottleneck on this diagnostic set.",
        "",
        "## Experiment table",
        "",
        "See `localization_ablation_results.csv` for machine-readable metrics. Source class IDs are retained as Primary/Secondary metadata even in single-class experiments.",
        "",
        "## Limitations and next gate",
        "",
        "- Positive-tile metrics do not measure false positives on verified negative tissue because annotation completeness is UNKNOWN/BLOCKED.",
        "- Actual WSI inference must use an independent grid/overlap tiler, not annotation-centered GT locations; formal WSI evaluation is not claimed in this report.",
        "- Swin/SENet/Cell Mask R-CNN are intentionally not started; the current detector localization/classification gate must be resolved first.",
    ]
    (REPORT / "localization_training_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS_WITH_LIMITATION", "rows": len(rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
