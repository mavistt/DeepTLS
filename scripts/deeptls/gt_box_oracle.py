#!/usr/bin/env python3
"""Test RoI Box/Mask heads with ground-truth boxes, bypassing the RPN."""

from __future__ import annotations

import csv
import json
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from deeptls.dataset import read_csv
from deeptls.models import build_maskrcnn
from diagnose_localization import load_selected_samples, move_target


def box_iou(a, b):
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def main() -> int:
    import torch
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights
    from torchvision.models.detection.roi_heads import maskrcnn_inference, paste_masks_in_image

    device = torch.device("cuda:0")
    root = ROOT
    old_root = Path("/data2/lyt/TLS_Detection_Starter")
    checkpoint_path = root / "reports/deeptls/stage1_checkpoints/e0_dual_baseline_s1024_i512.pt"
    if not checkpoint_path.exists():
        raise SystemExit(f"missing E0 checkpoint: {checkpoint_path}")
    samples, _, _ = load_selected_samples(
        SimpleNamespace(deeptls_root=root, old_root=old_root, device=device)
    )
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model, resolved_variant, constructor_name = build_maskrcnn(
        num_classes=3,
        variant="resnet50_fpn_v2",
        min_size=512,
        max_size=512,
        weights=weights,
        rpn_pre_nms_top_n_train=50,
        rpn_post_nms_top_n_train=20,
        rpn_pre_nms_top_n_test=50,
        rpn_post_nms_top_n_test=20,
        box_detections_per_img=10,
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu")["model_state"])
    model.to(device)
    model.eval()
    rows = []
    for image, target, meta in samples:
        with torch.no_grad():
            images, targets = model.transform([image.to(device)], [move_target(target, device)])
            features = model.backbone(images.tensors)
            if isinstance(features, torch.Tensor):
                from collections import OrderedDict
                features = OrderedDict([("0", features)])
            gt_boxes = [targets[0]["boxes"]]
            box_features = model.roi_heads.box_roi_pool(features, gt_boxes, images.image_sizes)
            box_features = model.roi_heads.box_head(box_features)
            class_logits, box_regression = model.roi_heads.box_predictor(box_features)
            probs = torch.softmax(class_logits, dim=1)
            decoded = model.roi_heads.box_coder.decode(box_regression, gt_boxes)
            decoded = decoded.reshape(len(gt_boxes[0]), 3, 4)
            mask_features = model.roi_heads.mask_roi_pool(features, gt_boxes, images.image_sizes)
            mask_features = model.roi_heads.mask_head(mask_features)
            mask_logits = model.roi_heads.mask_predictor(mask_features)
            oracle_mask_probs = maskrcnn_inference(mask_logits, [targets[0]["labels"]])[0]
            oracle_masks = paste_masks_in_image(
                oracle_mask_probs,
                gt_boxes[0],
                images.image_sizes[0],
            )[:, 0] >= 0.5
        for index in range(len(gt_boxes[0])):
            gt_box = gt_boxes[0][index].detach().cpu().numpy()
            true_label = int(targets[0]["labels"][index])
            prob = probs[index].detach().cpu().numpy()
            pred_label = int(prob.argmax())
            reg_box = decoded[index, true_label].detach().cpu().numpy()
            target_mask = targets[0]["masks"][index].detach().cpu().numpy().astype(bool)
            predicted_mask = oracle_masks[index].detach().cpu().numpy().astype(bool)
            inter = np.logical_and(target_mask, predicted_mask).sum()
            union = np.logical_or(target_mask, predicted_mask).sum()
            rows.append(
                {
                    "tile_id": meta["tile_id"],
                    "wsi_id": meta["wsi_id"],
                    "instance_id": meta["instance_ids"][index],
                    "source_class_id": true_label,
                    "oracle_pred_label": pred_label,
                    "oracle_pred_prob_background": float(prob[0]),
                    "oracle_pred_prob_primary": float(prob[1]),
                    "oracle_pred_prob_secondary": float(prob[2]),
                    "oracle_class_correct": pred_label == true_label,
                    "oracle_regressed_box_iou": box_iou(gt_box, reg_box),
                    "oracle_mask_iou": float(inter / union) if union else 0.0,
                }
            )
    report_root = root / "reports/deeptls"
    with (report_root / "gt_box_oracle_diagnostics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "status": "PASS_WITH_LIMITATION",
        "checkpoint": str(checkpoint_path),
        "instance_count": len(rows),
        "class_accuracy": sum(row["oracle_class_correct"] for row in rows) / len(rows),
        "box_recall_iou_0_5": sum(row["oracle_regressed_box_iou"] >= 0.5 for row in rows) / len(rows),
        "mask_recall_iou_0_5": sum(row["oracle_mask_iou"] >= 0.5 for row in rows) / len(rows),
        "by_source_class": {},
        "confusion_matrix": {
            f"gt_{gt}_pred_{pred}": sum(row["source_class_id"] == gt and row["oracle_pred_label"] == pred for row in rows)
            for gt in (1, 2) for pred in (0, 1, 2)
        },
        "limitations": [
            "Ground-truth boxes are used only for this oracle diagnostic, never for WSI inference.",
            "The checkpoint is a 16-tile overfit reconstruction, not a validation/test model.",
        ],
    }
    for class_id in (1, 2):
        subset = [row for row in rows if row["source_class_id"] == class_id]
        result["by_source_class"][str(class_id)] = {
            "count": len(subset),
            "class_accuracy": sum(row["oracle_class_correct"] for row in subset) / len(subset) if subset else 0.0,
            "box_recall_iou_0_5": sum(row["oracle_regressed_box_iou"] >= 0.5 for row in subset) / len(subset) if subset else 0.0,
            "mask_recall_iou_0_5": sum(row["oracle_mask_iou"] >= 0.5 for row in subset) / len(subset) if subset else 0.0,
        }
    (report_root / "gt_box_oracle_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
