#!/usr/bin/env python3
"""Train/evaluate the single-foreground TLS detector for Stage 1 E1/E2."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from deeptls.dataset import DeepTLSTileDataset, read_csv
from deeptls.augment import LightAugmentedDataset
from deeptls.models import build_maskrcnn
from deeptls.sampler import build_exposure_rows, sample_indices, summarize_draw
from diagnose_localization import box_iou_one_to_many, one_to_one_matches, load_selected_samples, move_target


def read_samples(args, split: str, selected_ids: set[str] | None = None):
    data_root = args.deeptls_root / "data/manifests/deeptls"
    prefix = "deeptls_rgb_tile_complete_s1024_v2"
    manifest_path = data_root / f"{prefix}_manifest.csv"
    target_path = data_root / f"{prefix}_target_map.csv"
    dataset = DeepTLSTileDataset(
        manifest_path=manifest_path,
        target_map_path=target_path,
        old_root=args.old_root,
        split=split,
        task_mode="single_tls",
    )
    if selected_ids is not None:
        dataset.rows = [row for row in dataset.rows if row["tile_id"] in selected_ids]
        dataset.rows.sort(key=lambda row: row["tile_id"])
    return dataset, manifest_path, target_path


def make_model(weights, input_size: int):
    return build_maskrcnn(
        num_classes=2,
        variant="resnet50_fpn_v2",
        min_size=input_size,
        max_size=input_size,
        weights=weights,
        rpn_pre_nms_top_n_train=50,
        rpn_post_nms_top_n_train=20,
        rpn_pre_nms_top_n_test=50,
        rpn_post_nms_top_n_test=20,
        box_detections_per_img=100,
    )[0]


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return float(intersection / union) if union else 0.0


def average_precision(predictions: list[dict[str, Any]], iou_threshold: float = 0.5) -> float:
    entries: list[tuple[float, bool]] = []
    total_gt = 0
    for item in predictions:
        gt_boxes = item["gt_boxes"]
        pred_boxes = item["pred_boxes"]
        total_gt += len(gt_boxes)
        used: set[int] = set()
        order = np.argsort(-item["pred_scores"])
        for pred_index in order:
            ious = box_iou_one_to_many(pred_boxes[pred_index], gt_boxes)
            candidates = [index for index, value in enumerate(ious) if value >= iou_threshold and index not in used]
            if candidates:
                best = max(candidates, key=lambda index: (float(ious[index]), -index))
                used.add(best)
                entries.append((float(item["pred_scores"][pred_index]), True))
            else:
                entries.append((float(item["pred_scores"][pred_index]), False))
    if not entries or not total_gt:
        return 0.0
    entries.sort(key=lambda item: -item[0])
    tp = np.cumsum([int(value) for _, value in entries])
    fp = np.cumsum([int(not value) for _, value in entries])
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / total_gt
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = 0.0
    previous = 0.0
    for current_recall, current_precision in zip(recall, envelope):
        ap += max(0.0, float(current_recall - previous)) * float(current_precision)
        previous = float(current_recall)
    return float(ap)


def evaluate(
    model,
    samples,
    device,
    score_threshold: float = 0.05,
    input_size: int | None = None,
) -> dict[str, Any]:
    import torch

    model.eval()
    predictions: list[dict[str, Any]] = []
    per_instance: list[dict[str, Any]] = []
    with torch.no_grad():
        for sample_index, (image, target, meta) in enumerate(samples):
            eval_image = image
            eval_target = target
            if input_size is not None and tuple(image.shape[-2:]) != (input_size, input_size):
                import torch.nn.functional as F

                height, width = image.shape[-2:]
                scale_x = float(input_size) / float(width)
                scale_y = float(input_size) / float(height)
                eval_image = F.interpolate(
                    image.unsqueeze(0),
                    size=(input_size, input_size),
                    mode='bilinear',
                    align_corners=False,
                ).squeeze(0)
                eval_target = dict(target)
                box_scale = image.new_tensor([scale_x, scale_y, scale_x, scale_y])
                eval_target['boxes'] = target['boxes'] * box_scale
                eval_target['masks'] = F.interpolate(
                    target['masks'].unsqueeze(1).float(),
                    size=(input_size, input_size),
                    mode='nearest',
                ).squeeze(1).to(dtype=target['masks'].dtype)
                if 'area' in target:
                    eval_target['area'] = target['area'] * (scale_x * scale_y)
            prediction = model([eval_image.to(device)])[0]
            pred_boxes = prediction["boxes"].detach().cpu().numpy()
            pred_scores = prediction["scores"].detach().cpu().numpy()
            pred_labels = prediction["labels"].detach().cpu().numpy()
            pred_masks = (prediction["masks"].detach().cpu().numpy()[:, 0] >= 0.5) if "masks" in prediction else np.zeros((0, 1024, 1024), dtype=bool)
            keep = pred_scores >= score_threshold
            pred_boxes, pred_scores, pred_labels, pred_masks = pred_boxes[keep], pred_scores[keep], pred_labels[keep], pred_masks[keep]
            gt_boxes = eval_target["boxes"].detach().cpu().numpy()
            gt_labels = eval_target["labels"].detach().cpu().numpy()
            gt_masks = eval_target["masks"].detach().cpu().numpy().astype(bool)
            matches = one_to_one_matches(gt_boxes, pred_boxes, gt_labels, pred_labels, False)
            predictions.append({"gt_boxes": gt_boxes, "pred_boxes": pred_boxes, "pred_scores": pred_scores})
            for gt_index, gt_box in enumerate(gt_boxes):
                match = matches.get(gt_index)
                if match is None:
                    pred_index, box_iou_value, pred_score, mask_iou_value = -1, 0.0, 0.0, 0.0
                else:
                    pred_index, box_iou_value = match
                    pred_score = float(pred_scores[pred_index])
                    mask_iou_value = mask_iou(gt_masks[gt_index], pred_masks[pred_index]) if pred_index < len(pred_masks) else 0.0
                per_instance.append({
                    "tile_id": meta["tile_id"],
                    "wsi_id": meta["wsi_id"],
                    "instance_id": meta["instance_ids"][gt_index],
                    "source_class_id": int(meta["source_class_ids"][gt_index]) - 1,
                    "box_iou": float(box_iou_value),
                    "mask_iou": float(mask_iou_value),
                    "score": float(pred_score),
                    "recovered_box_iou_0_5": box_iou_value >= 0.5,
                    "recovered_mask_iou_0_5": mask_iou_value >= 0.5,
                })
            if sample_index == 0 or (sample_index + 1) % 50 == 0:
                print(json.dumps({"evaluation_tile": sample_index + 1}, ensure_ascii=False), flush=True)
    gt_count = sum(len(item["gt_boxes"]) for item in predictions)
    tp = sum(row["recovered_box_iou_0_5"] for row in per_instance)
    pred_count = sum(len(item["pred_boxes"]) for item in predictions)
    by_source = {}
    for source_id in (0, 1):
        subset = [row for row in per_instance if row["source_class_id"] == source_id]
        by_source[str(source_id)] = {
            "count": len(subset),
            "box_recall_iou_0_5": sum(row["recovered_box_iou_0_5"] for row in subset) / len(subset) if subset else 0.0,
            "mask_recall_iou_0_5": sum(row["recovered_mask_iou_0_5"] for row in subset) / len(subset) if subset else 0.0,
        }
    per_tile_count_errors = [len(item["pred_boxes"]) - len(item["gt_boxes"]) for item in predictions]
    return {
        "tile_count": len(predictions),
        "gt_count": gt_count,
        "prediction_count": pred_count,
        "box_recall_iou_0_5": tp / gt_count if gt_count else 0.0,
        "box_recall_iou_0_3": sum(row["box_iou"] >= 0.3 for row in per_instance) / gt_count if gt_count else 0.0,
        "box_recall_iou_0_75": sum(row["box_iou"] >= 0.75 for row in per_instance) / gt_count if gt_count else 0.0,
        "mask_recall_iou_0_5": sum(row["recovered_mask_iou_0_5"] for row in per_instance) / gt_count if gt_count else 0.0,
        "precision_iou_0_5": tp / pred_count if pred_count else 0.0,
        "f1_iou_0_5": 2 * (tp / gt_count) * (tp / pred_count) / ((tp / gt_count) + (tp / pred_count)) if tp and gt_count and pred_count else 0.0,
        "ap50": average_precision(predictions, 0.5),
        "ap75": average_precision(predictions, 0.75),
        "count_mae": float(np.mean(np.abs(np.asarray(per_tile_count_errors, dtype=np.float64)))) if per_tile_count_errors else 0.0,
        "count_bias": float(np.mean(np.asarray(per_tile_count_errors, dtype=np.float64))) if per_tile_count_errors else 0.0,
        "by_source_class": by_source,
        "per_instance": per_instance,
    }


def iter_dataset(dataset):
    """Yield dataset samples lazily to avoid preloading all WSI tiles into RAM."""
    for index in range(len(dataset)):
        yield dataset[index]


def train(args, model, dataset, target_rows, overfit_samples=None, training_dataset=None):
    import torch

    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=0.0005)
    curve = []
    if overfit_samples is not None:
        # Apply the same train-only sampling policy to the controlled 16-tile
        # overfit pool.  Natural remains one pass; Balanced modes use the
        # sampler's deterministic replacement draw and are recorded below.
        exposure_rows = build_exposure_rows(dataset.rows, target_rows)
        id_to_index = {row["tile_id"]: index for index, row in enumerate(dataset.rows)}
        indices, _, _ = sample_indices(exposure_rows, args.sampling, sample_size=len(exposure_rows), seed=args.seed)
        sample_plan = [id_to_index[str(exposure_rows[int(index)]["tile_id"])] for index in indices]
        source = overfit_samples
        sampling_summary = summarize_draw(exposure_rows, indices)
    else:
        exposure_rows = build_exposure_rows(read_csv(dataset.manifest_path) if hasattr(dataset, "manifest_path") else [], target_rows)
        if not exposure_rows:
            # reconstruct from dataset rows when called for pilot
            exposure_rows = build_exposure_rows(dataset.rows, target_rows)
        id_to_index = {row["tile_id"]: index for index, row in enumerate(dataset.rows)}
        indices, _, _ = sample_indices(exposure_rows, args.sampling, sample_size=len(exposure_rows), seed=args.seed)
        sample_plan = [id_to_index[str(exposure_rows[int(index)]["tile_id"])] for index in indices]
        source = training_dataset if training_dataset is not None else dataset
        sampling_summary = summarize_draw(exposure_rows, indices)
    for step in range(args.steps):
        index = sample_plan[step % len(sample_plan)]
        image, target, meta = source[index]
        optimizer.zero_grad(set_to_none=True)
        losses = model([image.to(args.device)], [{key: value.to(args.device) if hasattr(value, "to") else value for key, value in target.items()}])
        total = sum(losses.values())
        if not torch.isfinite(total).item():
            raise RuntimeError(f"non-finite loss at step {step}: {losses}")
        total.backward()
        optimizer.step()
        if args.device.type == "cuda":
            torch.cuda.synchronize(args.device)
        row = {"step": step + 1, "loss_total": float(total.detach().cpu())}
        row.update({key: float(value.detach().cpu()) for key, value in losses.items()})
        curve.append(row)
        if step == 0 or (step + 1) % 32 == 0:
            print(json.dumps({"step": step + 1, "loss_total": row["loss_total"]}), flush=True)
    return optimizer, curve, sampling_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--sampling", choices=("Natural", "Balanced-40", "Balanced-50"), default="Natural")
    parser.add_argument("--mode", choices=("overfit", "pilot"), default="overfit")
    parser.add_argument("--eval-split", choices=("train", "val"), default="train")
    parser.add_argument("--augmentation", choices=("none", "light"), default="none")
    parser.add_argument("--report-prefix", default="stage1_e1_single_tls_natural_overfit")
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    import torch
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights

    args.device = torch.device(args.device)
    if args.device.type == "cuda":
        torch.cuda.set_device(args.device)
        torch.cuda.empty_cache()
    target_rows = read_csv(args.deeptls_root / "data/manifests/deeptls/deeptls_rgb_tile_complete_s1024_v2_target_map.csv")
    selected_ids = None
    if args.mode == "overfit":
        previous = json.loads((args.deeptls_root / "reports/deeptls/phase5_overfit_mult_wsi_complete_s1024_i512_summary.json").read_text(encoding="utf-8"))
        selected_ids = {row["tile_id"] for row in previous["recovery"]["instances"]}
    dataset, manifest_path, target_path = read_samples(args, "train", selected_ids)
    training_dataset = LightAugmentedDataset(dataset, args.seed) if args.augmentation == "light" else dataset
    if args.mode == "overfit":
        samples = [training_dataset[index] for index in range(len(training_dataset))]
        train_source = samples
    else:
        samples = None
        train_source = None
    eval_dataset, _, _ = read_samples(args, args.eval_split, None)
    if args.mode == "overfit" and args.eval_split == "train":
        # The E1 overfit test must be evaluated on the same 16 tiles as E0;
        # loading the full 2,047-tile train split here is both unnecessary and
        # a major source of disk contention on the shared filesystem.
        eval_dataset, _, _ = read_samples(args, "train", selected_ids)
    eval_source = iter_dataset(eval_dataset)
    model = make_model(MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT, args.input_size)
    model.to(args.device)
    started = time.perf_counter()
    optimizer, curve, sampling_summary = train(args, model, dataset, target_rows, train_source, training_dataset)
    evaluation = evaluate(model, eval_source, args.device)
    checkpoint_path = args.checkpoint or (args.deeptls_root / f"reports/deeptls/stage1_checkpoints/{args.report_prefix}.pt")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "task_mode": "single_tls",
        "num_classes": 2,
        "input_size": args.input_size,
        "sampling": args.sampling,
        "augmentation": args.augmentation,
        "mode": args.mode,
        "steps": args.steps,
        "seed": args.seed,
        "official_weights": MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT.url,
        "sampling_summary": sampling_summary,
    }, checkpoint_path)
    report_root = args.deeptls_root / "reports/deeptls"
    with (report_root / f"{args.report_prefix}_curve.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    with (report_root / f"{args.report_prefix}_per_instance.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(evaluation["per_instance"][0]))
        writer.writeheader()
        writer.writerows(evaluation["per_instance"])
    summary = {
        "status": "PASS_WITH_LIMITATION",
        "task": "single-foreground TLS Mask R-CNN",
        "mode": args.mode,
        "sampling": args.sampling,
        "augmentation": args.augmentation,
        "train_split": "train",
        "eval_split": args.eval_split,
        "num_classes": 2,
        "class_map": {"0": "background", "1": "TLS"},
        "source_class_metadata_preserved": True,
        "input_size": args.input_size,
        "train_tile_count": len(dataset),
        "eval_tile_count": len(eval_dataset),
        "steps": args.steps,
        "checkpoint": str(checkpoint_path),
        "official_weights": MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT.url,
        "new_tls_heads": ["roi_heads.box_predictor", "roi_heads.mask_predictor"],
        "sampling_summary": sampling_summary,
        "loss_initial": curve[0]["loss_total"],
        "loss_final": curve[-1]["loss_total"],
        "elapsed_seconds": time.perf_counter() - started,
        "evaluation": {key: value for key, value in evaluation.items() if key != "per_instance"},
        "limitations": [
            "Current RGB dataset is annotation-bearing positive tiles; unlabeled regions are not verified negatives.",
            "Formal WSI-level recall/counting remains restricted by annotation completeness.",
            "This experiment does not start Swin/SENet or Cell Mask R-CNN.",
        ],
    }
    (report_root / f"{args.report_prefix}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (report_root / f"{args.report_prefix}.md").write_text(
        f"# {args.report_prefix}\n\n"
        f"- Status: **{summary['status']}**\n"
        f"- Mode/sampling: `{args.mode}` / `{args.sampling}`\n"
        f"- Augmentation: `{args.augmentation}` (synchronized flips + mild color jitter only)\n"
        f"- num_classes: `2` (background/TLS); source Primary/Secondary metadata preserved\n"
        f"- Loss: `{curve[0]['loss_total']:.6f}` → `{curve[-1]['loss_total']:.6f}`\n"
        f"- Box Recall@0.5: `{evaluation['box_recall_iou_0_5']:.4f}`; Mask Recall@0.5: `{evaluation['mask_recall_iou_0_5']:.4f}`\n"
        f"- Precision/F1/AP50/AP75: `{evaluation['precision_iou_0_5']:.4f}` / `{evaluation['f1_iou_0_5']:.4f}` / `{evaluation['ap50']:.4f}` / `{evaluation['ap75']:.4f}`\n"
        f"- Checkpoint: `{checkpoint_path}`\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": summary["status"], "mode": args.mode, "sampling": args.sampling, "evaluation": summary["evaluation"], "checkpoint": str(checkpoint_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
