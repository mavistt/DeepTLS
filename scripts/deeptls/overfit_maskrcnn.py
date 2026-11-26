#!/usr/bin/env python3
"""Run a small positive-tile Mask R-CNN overfit sanity test.

This is the Phase 5 optimizer-step/data-loader gate, not a pilot or a paper
result. It deliberately uses only the frozen train split and a single WSI with
16 positive tiles by default. Pretrained weights are opt-in and always recorded.
"""

from __future__ import annotations

import argparse
import csv
import json
import hashlib
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deeptls.dataset import DeepTLSTileDataset, collate_tiles, read_csv
from deeptls.models import build_maskrcnn


def move_target(target: dict[str, Any], device):
    return {key: value.to(device) for key, value in target.items()}


def box_iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = [float(value) for value in box_a]
    bx1, by1, bx2, by2 = [float(value) for value in box_b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def mask_iou(mask_a, mask_b) -> float:
    import torch

    a = mask_a.to(dtype=torch.bool)
    b = mask_b.to(dtype=torch.bool)
    intersection = torch.logical_and(a, b).sum().item()
    union = torch.logical_or(a, b).sum().item()
    return float(intersection / union) if union else 0.0


def evaluate_recovery(model, samples, device, score_threshold: float) -> dict[str, Any]:
    import torch

    model.eval()
    rows: list[dict[str, Any]] = []
    if isinstance(samples, list):
        iterable = samples
    else:
        iterable = (samples[index] for index in range(len(samples)))
    with torch.no_grad():
        for image, target, meta in iterable:
            prediction = model([image.to(device)])[0]
            pred_boxes = prediction["boxes"].detach().cpu()
            pred_labels = prediction["labels"].detach().cpu()
            pred_scores = prediction["scores"].detach().cpu()
            pred_masks = prediction["masks"].detach().cpu()[:, 0] >= 0.5
            gt_boxes = target["boxes"].cpu()
            gt_labels = target["labels"].cpu()
            gt_masks = target["masks"].cpu().bool()
            for index in range(len(gt_boxes)):
                candidates = [
                    candidate
                    for candidate in range(len(pred_boxes))
                    if int(pred_labels[candidate]) == int(gt_labels[index])
                    and float(pred_scores[candidate]) >= score_threshold
                ]
                if candidates:
                    best = max(candidates, key=lambda candidate: mask_iou(pred_masks[candidate], gt_masks[index]))
                    best_mask_iou = mask_iou(pred_masks[best], gt_masks[index])
                    best_box_iou = box_iou(pred_boxes[best], gt_boxes[index])
                    best_score = float(pred_scores[best])
                else:
                    best_mask_iou = 0.0
                    best_box_iou = 0.0
                    best_score = 0.0
                rows.append(
                    {
                        "tile_id": meta["tile_id"],
                        "instance_id": meta["instance_ids"][index],
                        "class_id": int(gt_labels[index]),
                        "best_score": best_score,
                        "best_box_iou": best_box_iou,
                        "best_mask_iou": best_mask_iou,
                        "recovered_at_mask_iou_0.5": best_mask_iou >= 0.5,
                    }
                )
    recovered = sum(row["recovered_at_mask_iou_0.5"] for row in rows)
    recovery_by_class: dict[str, dict[str, int]] = {}
    for class_id in sorted({row["class_id"] for row in rows}):
        class_rows = [row for row in rows if row["class_id"] == class_id]
        recovery_by_class[str(class_id)] = {
            "instance_count": len(class_rows),
            "recovered_count": sum(row["recovered_at_mask_iou_0.5"] for row in class_rows),
        }
    return {
        "instances": rows,
        "instance_count": len(rows),
        "recovered_count": recovered,
        "recovery_rate_mask_iou_0.5": recovered / len(rows) if rows else 0.0,
        "recovery_by_class": recovery_by_class,
        "score_threshold": score_threshold,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--wsi-id", default=None)
    parser.add_argument("--tile-id", default=None)
    parser.add_argument("--num-tiles", type=int, default=16)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--min-size", type=int, default=128)
    parser.add_argument("--max-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--optimizer", default="sgd", choices=("sgd", "adam"))
    parser.add_argument("--report-prefix", default="phase5_overfit")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--input-prefix", default="deeptls_rgb_tile")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda:0"))
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()
    if args.num_tiles <= 0 or args.steps <= 0:
        raise SystemExit("num-tiles and steps must be positive")

    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data_root = args.deeptls_root / "data/manifests/deeptls"
    report_root = args.deeptls_root / "reports/deeptls"
    tile_manifest = data_root / f"{args.input_prefix}_manifest.csv"
    target_manifest = data_root / f"{args.input_prefix}_target_map.csv"
    manifest_rows = read_csv(tile_manifest)
    counts = Counter(row["wsi_id"] for row in manifest_rows if row.get("split_v2") == "train")
    if args.tile_id:
        matching_rows = [row for row in manifest_rows if row.get("tile_id") == args.tile_id]
        if not matching_rows:
            raise RuntimeError(f"tile_id not found: {args.tile_id}")
        selected_wsi = matching_rows[0]["wsi_id"]
        requested_tiles = 1
    elif args.wsi_id:
        selected_wsi = args.wsi_id
        requested_tiles = args.num_tiles
    else:
        candidates = sorted(
            ((count, wsi_id) for wsi_id, count in counts.items() if count >= args.num_tiles),
            key=lambda item: (-item[0], item[1]),
        )
        if not candidates:
            raise RuntimeError(f"no train WSI has {args.num_tiles} positive tiles")
        selected_wsi = candidates[0][1]
        requested_tiles = args.num_tiles

    dataset = DeepTLSTileDataset(
        manifest_path=tile_manifest,
        target_map_path=target_manifest,
        old_root=args.old_root,
        split="train",
        wsi_id=selected_wsi,
        tile_id=args.tile_id,
        max_tiles=requested_tiles,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_tiles)
    tile_size = int(dataset.rows[0]["tile_size_level0"])
    preload = tile_size <= 2048
    samples = []
    loaded_count = 0
    for images, targets, metadata in loader:
        loaded_count += len(images)
        if preload:
            samples.append((images[0], targets[0], metadata[0]))
    expected_count = min(requested_tiles, len(dataset))
    if loaded_count != expected_count:
        raise RuntimeError(f"DataLoader returned {loaded_count} samples for dataset length {len(dataset)}")
    if preload and len(samples) != expected_count:
        raise RuntimeError(f"preloaded {len(samples)} samples for expected count {expected_count}")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    weights = None
    weights_url = None
    newly_initialized_layers = ["roi_heads.box_predictor", "roi_heads.mask_predictor"]
    if args.pretrained:
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights

        weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        weights_url = weights.url
    model, resolved_variant, constructor_name = build_maskrcnn(
        num_classes=3,
        variant="resnet50_fpn_v2",
        min_size=args.min_size,
        max_size=args.max_size,
        weights=weights,
        rpn_pre_nms_top_n_train=50,
        rpn_post_nms_top_n_train=20,
        rpn_pre_nms_top_n_test=50,
        rpn_post_nms_top_n_test=20,
        box_detections_per_img=10,
    )
    model.to(device)
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=0.0005)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=0.0005)

    curve: list[dict[str, Any]] = []
    started = time.perf_counter()
    model.train()
    for step in range(args.steps):
        index = step % expected_count
        if preload:
            image, target, metadata = samples[index]
        else:
            image, target, metadata = dataset[index]
        image_device = image.to(device)
        target_device = move_target(target, device)
        optimizer.zero_grad(set_to_none=True)
        losses = model([image_device], [target_device])
        total_loss = sum(losses.values())
        if not torch.isfinite(total_loss).item():
            raise RuntimeError(f"non-finite loss at step {step}: {losses}")
        total_loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        row = {
            "step": step + 1,
            "tile_id": metadata["tile_id"],
            "loss_total": float(total_loss.detach().cpu()),
            **{key: float(value.detach().cpu()) for key, value in losses.items()},
        }
        curve.append(row)
        if (step + 1) % 8 == 0 or step == 0:
            print(json.dumps({"step": step + 1, "loss_total": row["loss_total"], "tile_id": row["tile_id"]}))

    recovery = evaluate_recovery(model, samples if preload else dataset, device, args.score_threshold)
    elapsed = time.perf_counter() - started
    initial_loss = curve[0]["loss_total"]
    final_window = curve[-min(8, len(curve)) :]
    final_mean_loss = sum(row["loss_total"] for row in final_window) / len(final_window)
    loss_drop_ratio = 1.0 - final_mean_loss / initial_loss if initial_loss else 0.0
    loss_pass = final_mean_loss < initial_loss and loss_drop_ratio >= 0.10
    recovery_pass = all(
        values["recovered_count"] > 0 for values in recovery["recovery_by_class"].values()
    )
    status = "PASS_WITH_LIMITATION" if loss_pass and recovery_pass else "FAIL_OVERFIT_SANITY"
    weights_path = None
    weights_sha256 = None
    if args.pretrained and weights_url:
        import torch.hub

        candidate = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights_url).name
        if candidate.exists():
            weights_path = str(candidate)
            digest = hashlib.sha256()
            with candidate.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            weights_sha256 = digest.hexdigest()
    result = {
        "status": status,
        "gate": "phase5_overfit_sanity",
        "split": "train_only",
        "wsi_id": selected_wsi,
        "tile_count": expected_count,
        "tile_ids": [meta["tile_id"] for _, _, meta in samples] if preload else [row["tile_id"] for row in dataset.rows],
        "input_prefix": args.input_prefix,
        "tile_size_level0": tile_size,
        "preloaded_in_memory": preload,
        "steps": args.steps,
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "torchvision_version": __import__("torchvision").__version__,
        "constructor": constructor_name,
        "resolved_variant": resolved_variant,
        "weights_downloaded": bool(weights_path),
        "weights_requested": bool(args.pretrained),
        "weights_url": weights_url,
        "weights_path": weights_path,
        "weights_sha256": weights_sha256,
        "newly_initialized_layers": newly_initialized_layers if args.pretrained else ["all_model_parameters"],
        "optimizer_step": True,
        "optimizer": args.optimizer,
        "learning_rate": args.learning_rate,
        "resize_min_size": args.min_size,
        "resize_max_size": args.max_size,
        "initial_loss": initial_loss,
        "final_window_mean_loss": final_mean_loss,
        "loss_drop_ratio": loss_drop_ratio,
        "loss_pass": loss_pass,
        "recovery": recovery,
        "recovery_pass": recovery_pass,
        "elapsed_seconds": elapsed,
        "cuda_peak_memory_mb": torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else None,
        "cell_mask_rcnn": "BLOCKED_NOT_FOUND_CELL_GT",
        "paper_matched_architecture": "NOT_ESTABLISHED",
        "notes": [
            "This is a train-only positive-tile overfit sanity test, not a pilot or generalization result.",
            "The current manifest does not contain a validated negative/unlabeled sampling universe.",
            (
                "Official COCO weights were loaded; TLS box/mask heads were newly initialized."
                if args.pretrained
                else "No pretrained weights were downloaded; model initialization is random."
            ),
            "The reported model is official torchvision Mask R-CNN, not a paper-matched DeepTLS implementation.",
        ],
    }
    report_root.mkdir(parents=True, exist_ok=True)
    curve_path = report_root / f"{args.report_prefix}_curve.csv"
    with curve_path.open("w", encoding="utf-8", newline="") as handle:
        fields = list(curve[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(curve)
    (report_root / f"{args.report_prefix}_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (report_root / f"{args.report_prefix}.md").write_text(
        "# DeepTLS Phase 5 — Overfit sanity\n\n"
        f"- Status: **{status}**\n"
        f"- Train-only WSI: `{selected_wsi}`; positive tiles: {expected_count}; tile size: {tile_size}; steps: {args.steps}\n"
        f"- Loss: `{initial_loss:.6f}` → `{final_mean_loss:.6f}`; drop ratio: `{loss_drop_ratio:.3f}`\n"
        f"- Mask-IoU≥0.5 recovery: {recovery['recovered_count']}/{recovery['instance_count']}; by class: {recovery['recovery_by_class']}\n"
        f"- Device: `{device}`; weights requested: **{args.pretrained}**; weights SHA256: `{weights_sha256}`\n\n"
        "This test validates the optimizer/data/model loop on a small train-only "
        "positive subset. It does not establish paper-matched architecture, "
        "pretraining, or test performance.\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if status != "FAIL_OVERFIT_SANITY" else 2


if __name__ == "__main__":
    raise SystemExit(main())
