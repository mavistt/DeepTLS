#!/usr/bin/env python3
"""Rebuild the prior dual-class baseline and trace torchvision 0.18 stages.

The script is deliberately tied to the previous multi-WSI overfit selection.
If no checkpoint exists, it trains exactly that 16-tile, 128-step diagnostic
baseline, saves it, and then performs eval-mode stage tracing.  It never uses
GT centers to choose inference tiles; GT is used only for diagnostic matching.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.dataset import DeepTLSTileDataset, read_csv
from deeptls.models import build_maskrcnn


def move_target(target: dict[str, Any], device):
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in target.items()}


def box_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.float64)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = area_a + area_b - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def one_to_one_matches(gt_boxes: np.ndarray, pred_boxes: np.ndarray, gt_labels: np.ndarray, pred_labels: np.ndarray, class_aware: bool):
    pairs: list[tuple[float, int, int]] = []
    for gt_index, gt_box in enumerate(gt_boxes):
        ious = box_iou_one_to_many(gt_box, pred_boxes)
        for pred_index, iou in enumerate(ious):
            if not class_aware or int(gt_labels[gt_index]) == int(pred_labels[pred_index]):
                pairs.append((float(iou), gt_index, pred_index))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches: dict[int, tuple[int, float]] = {}
    for iou, gt_index, pred_index in pairs:
        if gt_index in used_gt or pred_index in used_pred:
            continue
        used_gt.add(gt_index)
        used_pred.add(pred_index)
        matches[gt_index] = (pred_index, iou)
    return matches


def clip_boxes(boxes, image_shape):
    import torch
    from torchvision.ops.boxes import clip_boxes_to_image

    return clip_boxes_to_image(boxes, image_shape)


def max_iou_per_gt(gt_boxes: np.ndarray, candidate_boxes: np.ndarray) -> np.ndarray:
    if candidate_boxes.size == 0:
        return np.zeros((len(gt_boxes),), dtype=np.float64)
    return np.asarray([box_iou_one_to_many(box, candidate_boxes).max(initial=0.0) for box in gt_boxes])


def load_selected_samples(args, target_mode="dual"):
    data_root = args.deeptls_root / "data/manifests/deeptls"
    prefix = "deeptls_rgb_tile_complete_s1024_v2"
    manifest_path = data_root / f"{prefix}_manifest.csv"
    target_path = data_root / f"{prefix}_target_map.csv"
    report_path = args.deeptls_root / "reports/deeptls/phase5_overfit_mult_wsi_complete_s1024_i512_summary.json"
    selected_ids = None
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        selected_ids = {row["tile_id"] for row in previous["recovery"]["instances"]}
    dataset = DeepTLSTileDataset(
        manifest_path=manifest_path,
        target_map_path=target_path,
        old_root=args.old_root,
        split="train",
        task_mode=target_mode,
    )
    if selected_ids:
        dataset.rows = [row for row in dataset.rows if row["tile_id"] in selected_ids]
        dataset.rows.sort(key=lambda row: row["tile_id"])
    if not dataset.rows:
        raise RuntimeError("diagnostic selection is empty")
    samples = [dataset[index] for index in range(len(dataset))]
    return samples, manifest_path, target_path


def make_model(weights, input_size: int, num_classes: int = 3):
    return build_maskrcnn(
        num_classes=num_classes,
        variant="resnet50_fpn_v2",
        min_size=input_size,
        max_size=input_size,
        weights=weights,
        rpn_pre_nms_top_n_train=50,
        rpn_post_nms_top_n_train=20,
        rpn_pre_nms_top_n_test=50,
        rpn_post_nms_top_n_test=20,
        box_detections_per_img=10,
    )[0]


def train_or_load_baseline(args, samples, checkpoint_path: Path):
    import torch
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights

    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = make_model(weights, args.input_size, num_classes=3)
    model.to(args.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)
    if checkpoint_path.exists():
        payload = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(payload["model_state"])
        return model, payload, False
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model.train()
    curve: list[dict[str, float | int]] = []
    for step in range(args.steps):
        image, target, _ = samples[step % len(samples)]
        optimizer.zero_grad(set_to_none=True)
        losses = model([image.to(args.device)], [move_target(target, args.device)])
        total = sum(losses.values())
        if not torch.isfinite(total).item():
            raise RuntimeError(f"non-finite baseline loss at step {step}: {losses}")
        total.backward()
        optimizer.step()
        if args.device.type == "cuda":
            torch.cuda.synchronize(args.device)
        row = {"step": step + 1, "loss_total": float(total.detach().cpu())}
        row.update({key: float(value.detach().cpu()) for key, value in losses.items()})
        curve.append(row)
        if step == 0 or (step + 1) % 16 == 0:
            print(json.dumps({"baseline_step": step + 1, "loss_total": row["loss_total"]}), flush=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": args.steps,
        "seed": args.seed,
        "input_size": args.input_size,
        "num_classes": 3,
        "tile_ids": [meta["tile_id"] for _, _, meta in samples],
        "official_weights": weights.url,
        "curve": curve,
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint_path)
    return model, payload, True


class Trace:
    def __init__(self, model):
        self.model = model
        self.values: dict[str, Any] = {}
        self.handles = []
        self.original_filter = model.rpn.filter_proposals

        def filter_wrapper(proposals, objectness, image_shapes, num_anchors_per_level):
            self.values["raw_proposals"] = proposals.detach().clone()
            self.values["rpn_objectness"] = objectness.detach().clone()
            self.values["rpn_image_shapes"] = list(image_shapes)
            self.values["rpn_num_anchors_per_level"] = list(num_anchors_per_level)
            output = self.original_filter(proposals, objectness, image_shapes, num_anchors_per_level)
            self.values["rpn_filtered_boxes"] = [item.detach().clone() for item in output[0]]
            self.values["rpn_filtered_scores"] = [item.detach().clone() for item in output[1]]
            return output

        model.rpn.filter_proposals = filter_wrapper
        self.original_post = model.roi_heads.postprocess_detections

        def post_wrapper(class_logits, box_regression, proposals, image_shapes):
            self.values["roi_class_logits"] = class_logits.detach().clone()
            self.values["roi_box_regression"] = box_regression.detach().clone()
            self.values["roi_proposals"] = [item.detach().clone() for item in proposals]
            self.values["roi_image_shapes"] = list(image_shapes)
            output = self.original_post(class_logits, box_regression, proposals, image_shapes)
            self.values["roi_post_boxes"] = [item.detach().clone() for item in output[0]]
            self.values["roi_post_scores"] = [item.detach().clone() for item in output[1]]
            self.values["roi_post_labels"] = [item.detach().clone() for item in output[2]]
            return output

        model.roi_heads.postprocess_detections = post_wrapper
        self.handles.append(model.roi_heads.box_predictor.register_forward_hook(self._box_hook))
        self.handles.append(model.rpn.anchor_generator.register_forward_hook(self._anchor_hook))

    def _box_hook(self, module, inputs, output):
        self.values["box_predictor_input"] = inputs[0].detach().clone()

    def _anchor_hook(self, module, inputs, output):
        self.values["anchors"] = [item.detach().clone() for item in output]

    def close(self):
        for handle in self.handles:
            handle.remove()
        # Restore monkeypatched callables after every tile.  Without this,
        # the next Trace wraps the previous wrapper and recursion depth grows
        # linearly with the number of tiles.
        self.model.rpn.filter_proposals = self.original_filter
        self.model.roi_heads.postprocess_detections = self.original_post


def rpn_capacity_boxes(model, trace: Trace, capacity: int):
    rpn = model.rpn
    original_pre = dict(rpn._pre_nms_top_n)
    original_post = dict(rpn._post_nms_top_n)
    try:
        rpn._pre_nms_top_n["testing"] = capacity
        rpn._post_nms_top_n["testing"] = capacity
        boxes, scores = rpn.filter_proposals(
            trace.values["raw_proposals"],
            trace.values["rpn_objectness"],
            trace.values["rpn_image_shapes"],
            trace.values["rpn_num_anchors_per_level"],
        )
        return boxes[0].detach().cpu().numpy(), scores[0].detach().cpu().numpy()
    finally:
        rpn._pre_nms_top_n = original_pre
        rpn._post_nms_top_n = original_post


def raw_topk_boxes(trace: Trace, capacity: int):
    import torch
    from torchvision.ops.boxes import clip_boxes_to_image

    raw = trace.values["raw_proposals"][0]
    # torchvision 0.18 passes the concatenated RPN objectness as [A, 1]
    # while decoded proposals are [N, A, 4].  Flatten the former explicitly;
    # indexing [0] would inspect only one anchor and corrupt recall statistics.
    scores = torch.sigmoid(trace.values["rpn_objectness"]).reshape(-1)
    keep = torch.argsort(scores, descending=True)[:capacity]
    boxes = clip_boxes_to_image(raw[keep], trace.values["rpn_image_shapes"][0])
    return boxes.detach().cpu().numpy(), scores[keep].detach().cpu().numpy()


def postprocess_at(model, trace: Trace, score_threshold: float, detections_per_img: int):
    original_score = model.roi_heads.score_thresh
    original_limit = model.roi_heads.detections_per_img
    try:
        model.roi_heads.score_thresh = float(score_threshold)
        model.roi_heads.detections_per_img = int(detections_per_img)
        output = model.roi_heads.postprocess_detections(
            trace.values["roi_class_logits"],
            trace.values["roi_box_regression"],
            trace.values["roi_proposals"],
            trace.values["roi_image_shapes"],
        )
        detections = [{"boxes": output[0][0], "scores": output[1][0], "labels": output[2][0]}]
        original_size = [(1024, 1024)]
        detections = model.transform.postprocess(detections, trace.values["roi_image_shapes"], original_size)
        return {key: value.detach().cpu().numpy() for key, value in detections[0].items()}
    finally:
        model.roi_heads.score_thresh = original_score
        model.roi_heads.detections_per_img = original_limit


def render_tile(image, gt_boxes, gt_labels, prediction, output: Path, title: str):
    from PIL import Image, ImageDraw

    array = (image.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    canvas = Image.fromarray(array, mode="RGB")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, min(canvas.width, 1024), 24), fill=(0, 0, 0))
    draw.text((4, 5), title[:150], fill=(255, 255, 0))
    for index, box in enumerate(gt_boxes):
        draw.rectangle(tuple(float(value) for value in box), outline=(0, 255, 0), width=3)
        draw.text((float(box[0]) + 2, float(box[1]) + 2), f"GT{int(gt_labels[index])}", fill=(0, 255, 0))
    for index, box in enumerate(prediction.get("boxes", np.zeros((0, 4)))):
        label = int(prediction["labels"][index])
        score = float(prediction["scores"][index])
        draw.rectangle(tuple(float(value) for value in box), outline=(255, 80, 80), width=2)
        draw.text((float(box[0]) + 2, float(box[1]) + 16), f"P{label}:{score:.2f}", fill=(255, 120, 120))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", optimize=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--report-prefix", default="stage1_e0_dual")
    args = parser.parse_args()

    import torch
    from torchvision.ops.boxes import box_iou

    args.device = torch.device(args.device)
    if args.device.type == "cuda":
        torch.cuda.set_device(args.device)
        torch.cuda.empty_cache()
    samples, manifest_path, target_path = load_selected_samples(args)
    checkpoint_path = args.deeptls_root / "reports/deeptls/stage1_checkpoints/e0_dual_baseline_s1024_i512.pt"
    if args.force_retrain and checkpoint_path.exists():
        checkpoint_path.unlink()
    model, checkpoint, trained_now = train_or_load_baseline(args, samples, checkpoint_path)
    model.to(args.device)
    model.eval()

    all_rows: list[dict[str, Any]] = []
    rpn_summary: dict[str, Any] = {"raw_topk": {}, "post_nms_topk": {}, "instance_count": 0}
    threshold_rows: list[dict[str, Any]] = []
    visual_dir = args.deeptls_root / "reports/deeptls/stage1_e0_diagnostics"
    visual_dir.mkdir(parents=True, exist_ok=True)
    for image, target, meta in samples:
        trace = Trace(model)
        with torch.no_grad():
            prediction = model([image.to(args.device)])[0]
        values = trace.values
        trace.close()
        gt_boxes_original = target["boxes"].detach().cpu().numpy()
        gt_labels = target["labels"].detach().cpu().numpy()
        transformed_size = values["rpn_image_shapes"][0]
        scale_x = transformed_size[1] / image.shape[-1]
        scale_y = transformed_size[0] / image.shape[-2]
        gt_boxes_transformed = gt_boxes_original.copy()
        gt_boxes_transformed[:, [0, 2]] *= scale_x
        gt_boxes_transformed[:, [1, 3]] *= scale_y
        anchors = values["anchors"][0].detach().cpu().numpy()
        anchor_max = max_iou_per_gt(gt_boxes_transformed, anchors)
        raw_values: dict[int, np.ndarray] = {}
        post_values: dict[int, np.ndarray] = {}
        for capacity in (20, 100, 300, 1000):
            raw_boxes, raw_scores = raw_topk_boxes(trace, capacity)
            raw_values[capacity] = max_iou_per_gt(gt_boxes_transformed, raw_boxes)
            post_boxes, post_scores = rpn_capacity_boxes(model, trace, capacity)
            post_values[capacity] = max_iou_per_gt(gt_boxes_transformed, post_boxes)
            rpn_summary["raw_topk"].setdefault(str(capacity), []).extend(raw_values[capacity].tolist())
            rpn_summary["post_nms_topk"].setdefault(str(capacity), []).extend(post_values[capacity].tolist())

        roi_proposals = values["roi_proposals"][0].detach().cpu().numpy()
        roi_input_max = max_iou_per_gt(gt_boxes_transformed, roi_proposals)
        logits = values["roi_class_logits"]
        regression = values["roi_box_regression"]
        proposals_tensor = values["roi_proposals"]
        decoded = model.roi_heads.box_coder.decode(regression, proposals_tensor)
        decoded = decoded.reshape(decoded.shape[0], -1, 4)[:, 1:, :].detach().cpu().numpy()
        reg_max = []
        reg_choice = []
        for gt_box in gt_boxes_transformed:
            per_class = np.asarray([box_iou(torch.tensor(gt_box[None, :]), torch.tensor(decoded[:, class_id, :])).numpy().max(initial=0.0) for class_id in range(decoded.shape[1])])
            class_id = int(per_class.argmax())
            candidate_ious = box_iou(torch.tensor(gt_box[None, :]), torch.tensor(decoded[:, class_id, :])).numpy()[0]
            candidate = int(candidate_ious.argmax())
            reg_max.append(float(per_class.max()))
            reg_choice.append((candidate, class_id, float(candidate_ious[candidate])))
        reg_max = np.asarray(reg_max)
        probabilities = torch.softmax(logits, dim=1).detach().cpu().numpy()
        final_prediction = {key: value.detach().cpu().numpy() for key, value in prediction.items()}
        final_ag = one_to_one_matches(gt_boxes_original, final_prediction["boxes"], gt_labels, final_prediction["labels"], False)
        final_aw = one_to_one_matches(gt_boxes_original, final_prediction["boxes"], gt_labels, final_prediction["labels"], True)
        mask_array = (final_prediction.get("masks", np.zeros((0, 1, 1024, 1024)))[:, 0] >= 0.5)
        for gt_index, gt_box in enumerate(gt_boxes_original):
            ag = final_ag.get(gt_index)
            aw = final_aw.get(gt_index)
            ag_iou = ag[1] if ag else 0.0
            aw_iou = aw[1] if aw else 0.0
            aw_pred_index = aw[0] if aw else None
            mask_iou = 0.0
            if aw_pred_index is not None and aw_pred_index < len(mask_array):
                gt_mask = target["masks"][gt_index].detach().cpu().numpy().astype(bool)
                inter = np.logical_and(gt_mask, mask_array[aw_pred_index]).sum()
                union = np.logical_or(gt_mask, mask_array[aw_pred_index]).sum()
                mask_iou = float(inter / union) if union else 0.0
            reg_candidate, reg_class, reg_class_iou = reg_choice[gt_index]
            reg_prob = probabilities[reg_candidate] if reg_candidate < len(probabilities) else np.zeros((3,))
            visible_shortest = min(float(gt_box[2] - gt_box[0]), float(gt_box[3] - gt_box[1]))
            resized_shortest = visible_shortest * scale_x
            size_bin = "small" if resized_shortest < 64 else "medium" if resized_shortest < 128 else "large"
            row = {
                "tile_id": meta["tile_id"],
                "wsi_id": meta["wsi_id"],
                "instance_id": meta["instance_ids"][gt_index],
                "source_class_id": int(gt_labels[gt_index]),
                "visible_shortest_side_px": visible_shortest,
                "resized_shortest_side_px": resized_shortest,
                "size_bin": size_bin,
                "anchor_max_iou": float(anchor_max[gt_index]),
                "raw_rpn_max_iou_at20": float(raw_values[20][gt_index]),
                "raw_rpn_max_iou_at100": float(raw_values[100][gt_index]),
                "raw_rpn_max_iou_at300": float(raw_values[300][gt_index]),
                "raw_rpn_max_iou_at1000": float(raw_values[1000][gt_index]),
                "post_nms_rpn_max_iou_at20": float(post_values[20][gt_index]),
                "post_nms_rpn_max_iou_at100": float(post_values[100][gt_index]),
                "post_nms_rpn_max_iou_at300": float(post_values[300][gt_index]),
                "post_nms_rpn_max_iou_at1000": float(post_values[1000][gt_index]),
                "roi_input_max_iou": float(roi_input_max[gt_index]),
                "roi_regressed_max_iou": float(reg_max[gt_index]),
                "roi_regressed_best_class_id": int(reg_class + 1),
                "roi_regressed_class_prob_background": float(reg_prob[0]),
                "roi_regressed_class_prob_primary": float(reg_prob[1]),
                "roi_regressed_class_prob_secondary": float(reg_prob[2]),
                "final_box_iou_class_agnostic": float(ag_iou),
                "final_box_iou_class_aware": float(aw_iou),
                "final_pred_label_class_agnostic": int(final_prediction["labels"][ag[0]]) if ag else 0,
                "final_pred_score_class_agnostic": float(final_prediction["scores"][ag[0]]) if ag else 0.0,
                "final_pred_score_class_aware": float(final_prediction["scores"][aw[0]]) if aw else 0.0,
                "final_mask_iou_class_aware": float(mask_iou),
                "final_prediction_count": int(len(final_prediction["boxes"])),
                "rpn_actual_top20_failure_at_0_5": bool(post_values[20][gt_index] < 0.5),
                "rpn_capacity_failure_at_1000": bool(post_values[1000][gt_index] < 0.5),
                "roi_input_failure_at_0_5": bool(roi_input_max[gt_index] < 0.5),
                "roi_regression_failure_at_0_5": bool(roi_input_max[gt_index] >= 0.5 and reg_max[gt_index] < 0.5),
                "classification_or_score_failure": bool(reg_max[gt_index] >= 0.5 and aw_iou < 0.5),
                "mask_only_failure": bool(aw_iou >= 0.5 and mask_iou < 0.5),
            }
            all_rows.append(row)
        for threshold in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
            threshold_prediction = postprocess_at(model, trace, threshold, 10)
            ag = one_to_one_matches(gt_boxes_original, threshold_prediction["boxes"], gt_labels, threshold_prediction["labels"], False)
            aw = one_to_one_matches(gt_boxes_original, threshold_prediction["boxes"], gt_labels, threshold_prediction["labels"], True)
            threshold_rows.append({
                "tile_id": meta["tile_id"],
                "score_threshold": threshold,
                "prediction_count": int(len(threshold_prediction["boxes"])),
                "class_agnostic_recall_iou_0_3": sum(value[1] >= 0.3 for value in ag.values()) / len(gt_boxes_original),
                "class_agnostic_recall_iou_0_5": sum(value[1] >= 0.5 for value in ag.values()) / len(gt_boxes_original),
                "class_aware_recall_iou_0_5": sum(value[1] >= 0.5 for value in aw.values()) / len(gt_boxes_original),
                "class_aware_recall_iou_0_75": sum(value[1] >= 0.75 for value in aw.values()) / len(gt_boxes_original),
                "precision_iou_0_5": sum(value[1] >= 0.5 for value in ag.values()) / len(threshold_prediction["boxes"]) if len(threshold_prediction["boxes"]) else 0.0,
            })
        render_tile(image, gt_boxes_original, gt_labels, final_prediction, visual_dir / f"{meta['tile_id']}.png", meta["tile_id"])

    rpn_summary["instance_count"] = len(all_rows)
    for stage in ("raw_topk", "post_nms_topk"):
        for capacity, values in rpn_summary[stage].items():
            array = np.asarray(values, dtype=np.float64)
            rpn_summary[stage][capacity] = {
                "instance_count": int(len(array)),
                "recall_iou_0_3": float((array >= 0.3).mean()),
                "recall_iou_0_5": float((array >= 0.5).mean()),
                "recall_iou_0_75": float((array >= 0.75).mean()),
                "mean_max_iou": float(array.mean()) if len(array) else 0.0,
            }
    fieldnames = list(all_rows[0])
    report_root = args.deeptls_root / "reports/deeptls"
    with (report_root / "per_instance_diagnostics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    (report_root / "rpn_proposal_recall.json").write_text(json.dumps(rpn_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (report_root / "stage1_e0_score_threshold_sensitivity.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(threshold_rows[0]))
        writer.writeheader()
        writer.writerows(threshold_rows)
    aggregate = {
        "status": "PASS_WITH_LIMITATION",
        "checkpoint": str(checkpoint_path),
        "checkpoint_rebuilt_this_run": trained_now,
        "checkpoint_source": "NOT_FOUND at start; rebuilt from official COCO weights using prior 16-tile/128-step recipe" if trained_now else "existing local diagnostic checkpoint",
        "model": "torchvision Mask R-CNN ResNet50 FPN v2",
        "torchvision_version": __import__("torchvision").__version__,
        "input_size": args.input_size,
        "tile_count": len(samples),
        "instance_count": len(all_rows),
        "stage_failure_counts": {
            key: sum(bool(row[key]) for row in all_rows)
            for key in (
                "rpn_actual_top20_failure_at_0_5",
                "rpn_capacity_failure_at_1000",
                "roi_input_failure_at_0_5",
                "roi_regression_failure_at_0_5",
                "classification_or_score_failure",
                "mask_only_failure",
            )
        },
        "class_agnostic_box_recall_iou_0_5": sum(row["final_box_iou_class_agnostic"] >= 0.5 for row in all_rows) / len(all_rows),
        "class_aware_box_recall_iou_0_5": sum(row["final_box_iou_class_aware"] >= 0.5 for row in all_rows) / len(all_rows),
        "mask_recall_iou_0_5": sum(row["final_mask_iou_class_aware"] >= 0.5 for row in all_rows) / len(all_rows),
        "class_agnostic_box_recall_iou_0_3": sum(row["final_box_iou_class_agnostic"] >= 0.3 for row in all_rows) / len(all_rows),
        "class_agnostic_box_recall_iou_0_75": sum(row["final_box_iou_class_agnostic"] >= 0.75 for row in all_rows) / len(all_rows),
        "confusion_matrix": {
            f"gt_{gt}_pred_{pred}": sum(1 for row in all_rows if row["source_class_id"] == gt and row["final_pred_label_class_agnostic"] == pred)
            for gt in (1, 2) for pred in (0, 1, 2)
        },
        "size_bins": {
            size: {
                "count": sum(row["size_bin"] == size for row in all_rows),
                "box_recall_iou_0_5": sum(row["size_bin"] == size and row["final_box_iou_class_agnostic"] >= 0.5 for row in all_rows) / max(1, sum(row["size_bin"] == size for row in all_rows)),
            }
            for size in ("small", "medium", "large")
        },
        "visual_directory": str(visual_dir),
        "limitations": [
            "No pre-existing checkpoint was found; this checkpoint is a reproducible diagnostic reconstruction.",
            "The 16-tile set is a training overfit diagnostic, not validation/test performance.",
            "RPN/ROI stage associations are diagnostic IoU traces; final metrics use deterministic one-to-one matching.",
            "Formal WSI recall/counting remains limited by unverified annotation completeness.",
        ],
    }
    (report_root / "localization_error_diagnosis.json").write_text(json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Stage 1 E0 — TLS localization error diagnosis",
        "",
        f"Status: **{aggregate['status']}**",
        f"Checkpoint: `{checkpoint_path}`; rebuilt this run: `{trained_now}`.",
        f"Diagnostic set: `{len(samples)}` tiles / `{len(all_rows)}` GT instances; input `{args.input_size}`.",
        "",
        "## Directly observed final metrics",
        "",
        f"- Class-agnostic Box Recall@0.5: **{aggregate['class_agnostic_box_recall_iou_0_5']:.4f}**",
        f"- Class-aware Box Recall@0.5: **{aggregate['class_aware_box_recall_iou_0_5']:.4f}**",
        f"- Mask Recall@0.5: **{aggregate['mask_recall_iou_0_5']:.4f}**",
        f"- Box Recall@0.3 / @0.75: **{aggregate['class_agnostic_box_recall_iou_0_3']:.4f} / {aggregate['class_agnostic_box_recall_iou_0_75']:.4f}**",
        "",
        "## Stage failure flags (not mutually exclusive)",
        "",
        "```json",
        json.dumps(aggregate["stage_failure_counts"], ensure_ascii=False, indent=2),
        "```",
        "",
        "The stage flags are observations tied to thresholds and can co-occur; they are not a claim of a single causal root.",
        "RPN raw/post-NMS recall is in `rpn_proposal_recall.json`; per-instance traces are in `per_instance_diagnostics.csv`.",
        "",
        "## Artifacts",
        "",
        "- `per_instance_diagnostics.csv`",
        "- `rpn_proposal_recall.json`",
        "- `stage1_e0_score_threshold_sensitivity.csv`",
        f"- `{visual_dir}`",
        "",
        "No Swin/SENet/Cell branch was started.",
    ]
    (report_root / "localization_error_diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": aggregate["status"], "checkpoint": str(checkpoint_path), "instance_count": len(all_rows), "metrics": {key: aggregate[key] for key in ("class_agnostic_box_recall_iou_0_5", "class_aware_box_recall_iou_0_5", "mask_recall_iou_0_5")}, "stage_failure_counts": aggregate["stage_failure_counts"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
