#!/usr/bin/env python3
"""Overfit a small multi-WSI, multi-class train-only subset as a gate."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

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
    return intersection / union if union else 0.0


def mask_iou(mask_a, mask_b) -> float:
    import torch

    a = mask_a.to(dtype=torch.bool)
    b = mask_b.to(dtype=torch.bool)
    intersection = torch.logical_and(a, b).sum().item()
    union = torch.logical_or(a, b).sum().item()
    return float(intersection / union) if union else 0.0


def select_rows(dataset, target_rows: list[dict[str, str]], count: int, balanced_class_tiles: int = 0):
    by_tile: dict[str, set[str]] = defaultdict(set)
    for row in target_rows:
        by_tile[row["tile_id"]].add(row.get("class_id", ""))
    candidates = [row for row in dataset.rows if row["tile_id"] in by_tile]
    by_wsi: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in candidates:
        by_wsi[row["wsi_id"]].append(row)
    for rows in by_wsi.values():
        rows.sort(key=lambda row: row["tile_id"])
    if len(by_wsi) < 2:
        raise RuntimeError("multi-WSI gate requires at least two train WSIs")
    selected: list[dict[str, str]] = []
    selected_ids: set[str] = set()
    seen_classes: set[str] = set()
    if balanced_class_tiles:
        if balanced_class_tiles * 2 > count:
            raise RuntimeError("balanced-class-tiles * 2 cannot exceed num-tiles")
        for wanted in ("0", "1"):
            class_candidates = [
                row for row in candidates if wanted in by_tile[row["tile_id"]]
            ]
            class_by_wsi: dict[str, list[dict[str, str]]] = defaultdict(list)
            for row in class_candidates:
                class_by_wsi[row["wsi_id"]].append(row)
            class_wsi_ids = sorted(class_by_wsi)
            cursor = 0
            picked = 0
            while picked < balanced_class_tiles and class_wsi_ids:
                made_progress = False
                for _ in range(len(class_wsi_ids)):
                    wsi_id = class_wsi_ids[cursor % len(class_wsi_ids)]
                    cursor += 1
                    for row in class_by_wsi[wsi_id]:
                        if row["tile_id"] not in selected_ids:
                            selected.append(row)
                            selected_ids.add(row["tile_id"])
                            seen_classes.update(by_tile[row["tile_id"]])
                            picked += 1
                            made_progress = True
                            break
                    if picked >= balanced_class_tiles:
                        break
                if not made_progress:
                    break
            if picked < balanced_class_tiles:
                raise RuntimeError(f"could not select {balanced_class_tiles} tiles for class_id={wanted}")
    # Seed the subset with one tile from each class, preferring different WSIs.
    if not selected:
        for wanted in ("0", "1"):
            for row in candidates:
                if wanted in by_tile[row["tile_id"]] and row["tile_id"] not in selected_ids:
                    selected.append(row)
                    selected_ids.add(row["tile_id"])
                    seen_classes.update(by_tile[row["tile_id"]])
                    break
    if seen_classes != {"0", "1"}:
        raise RuntimeError(f"selected subset lacks both classes: {sorted(seen_classes)}")
    wsi_ids = sorted(by_wsi)
    cursor = 0
    while len(selected) < count:
        made_progress = False
        for _ in range(len(wsi_ids)):
            wsi_id = wsi_ids[cursor % len(wsi_ids)]
            cursor += 1
            rows = by_wsi[wsi_id]
            for row in rows:
                if row["tile_id"] not in selected_ids:
                    selected.append(row)
                    selected_ids.add(row["tile_id"])
                    made_progress = True
                    break
            if len(selected) >= count:
                break
        if not made_progress:
            break
    if len(selected) < count:
        raise RuntimeError(f"only {len(selected)} positive train tiles available for requested {count}")
    return selected[:count]


def evaluate(model, samples, device, score_threshold: float) -> dict[str, Any]:
    import torch

    rows: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for image, target, metadata in samples:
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
                    best_mask = mask_iou(pred_masks[best], gt_masks[index])
                    best_box = box_iou(pred_boxes[best], gt_boxes[index])
                    best_score = float(pred_scores[best])
                else:
                    best_mask = best_box = best_score = 0.0
                rows.append(
                    {
                        "tile_id": metadata["tile_id"],
                        "wsi_id": metadata["wsi_id"],
                        "instance_id": metadata["instance_ids"][index],
                        "class_id": int(gt_labels[index]),
                        "best_score": best_score,
                        "best_box_iou": best_box,
                        "best_mask_iou": best_mask,
                        "recovered": best_mask >= 0.5,
                    }
                )
    by_class = {}
    for class_id in sorted({row["class_id"] for row in rows}):
        subset = [row for row in rows if row["class_id"] == class_id]
        by_class[str(class_id)] = {
            "instance_count": len(subset),
            "recovered_count": sum(row["recovered"] for row in subset),
            "recovery_rate": sum(row["recovered"] for row in subset) / len(subset) if subset else 0.0,
        }
    recovered = sum(row["recovered"] for row in rows)
    return {
        "instance_count": len(rows),
        "recovered_count": recovered,
        "recovery_rate": recovered / len(rows) if rows else 0.0,
        "recovery_by_class": by_class,
        "instances": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--input-prefix", default="deeptls_rgb_tile_complete_s1024_v2")
    parser.add_argument("--num-tiles", type=int, default=16)
    parser.add_argument("--balanced-class-tiles", type=int, default=0)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--report-prefix", default="phase5_overfit_mult_wsi_complete")
    args = parser.parse_args()

    import numpy as np
    import torch

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data_root = args.deeptls_root / "data/manifests/deeptls"
    manifest_path = data_root / f"{args.input_prefix}_manifest.csv"
    target_path = data_root / f"{args.input_prefix}_target_map.csv"
    tile_manifest = read_csv(manifest_path)
    target_manifest = read_csv(target_path)
    dataset = DeepTLSTileDataset(
        manifest_path=manifest_path,
        target_map_path=target_path,
        old_root=args.old_root,
        split="train",
    )
    selected = select_rows(dataset, target_manifest, args.num_tiles, args.balanced_class_tiles)
    selected_ids = {row["tile_id"] for row in selected}
    dataset.rows = [row for row in dataset.rows if row["tile_id"] in selected_ids]
    dataset.rows.sort(key=lambda row: row["tile_id"])
    samples = [dataset[index] for index in range(len(dataset))]
    if len({item[2]["wsi_id"] for item in samples}) < 2:
        raise RuntimeError("selected samples are not multi-WSI")
    classes = {int(label) for _, target, _ in samples for label in target["labels"].tolist()}
    if classes != {1, 2}:
        raise RuntimeError(f"selected samples do not include both TLS classes: {classes}")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    weights = None
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights

    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model, resolved_variant, constructor_name = build_maskrcnn(
        num_classes=3,
        variant="resnet50_fpn_v2",
        min_size=args.input_size,
        max_size=args.input_size,
        weights=weights,
        rpn_pre_nms_top_n_train=50,
        rpn_post_nms_top_n_train=20,
        rpn_pre_nms_top_n_test=50,
        rpn_post_nms_top_n_test=20,
        box_detections_per_img=10,
    )
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=0.0005)
    curve: list[dict[str, float | int]] = []
    started = time.perf_counter()
    model.train()
    for step in range(args.steps):
        image, target, metadata = samples[step % len(samples)]
        optimizer.zero_grad(set_to_none=True)
        losses = model([image.to(device)], [move_target(target, device)])
        total = sum(losses.values())
        if not torch.isfinite(total).item():
            raise RuntimeError(f"non-finite loss at step {step}: {losses}")
        total.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        row = {
            "step": step + 1,
            "loss_total": float(total.detach().cpu()),
            **{key: float(value.detach().cpu()) for key, value in losses.items()},
        }
        curve.append(row)
        if step == 0 or (step + 1) % 16 == 0:
            print(json.dumps({"step": step + 1, "loss_total": row["loss_total"]}), flush=True)
    recovery = evaluate(model, samples, device, args.score_threshold)
    by_class_pass = all(value["recovery_rate"] >= 0.95 for value in recovery["recovery_by_class"].values())
    gate_status = "PASS" if by_class_pass and recovery["recovery_rate"] >= 0.95 else "FAIL"
    result = {
        "status": gate_status,
        "task": "multi-WSI multi-class overfit gate",
        "input_prefix": args.input_prefix,
        "split": "train",
        "num_tiles": len(samples),
        "balanced_class_tiles": args.balanced_class_tiles,
        "unique_wsi_count": len({item[2]["wsi_id"] for item in samples}),
        "wsi_ids": sorted({item[2]["wsi_id"] for item in samples}),
        "class_ids": sorted(classes),
        "steps": args.steps,
        "input_size": args.input_size,
        "device": str(device),
        "constructor": constructor_name,
        "resolved_variant": resolved_variant,
        "official_weights": weights.url,
        "new_tls_heads": ["roi_heads.box_predictor", "roi_heads.mask_predictor"],
        "elapsed_seconds": time.perf_counter() - started,
        "loss_initial": curve[0]["loss_total"],
        "loss_final": curve[-1]["loss_total"],
        "recovery": recovery,
        "gate_rule": "PASS requires >=0.95 mask-IoU>=0.5 recovery for every present TLS class and overall",
        "pilot_allowed": gate_status == "PASS",
        "notes": [
            "Train-only tiles from the complete v2 polygon-intersection target map.",
            "No augmentation and no checkpoint are used for this gate.",
            "A FAIL blocks Pilot/full training until the data/model issue is investigated.",
        ],
    }
    report_dir = args.deeptls_root / "reports/deeptls"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / f"{args.report_prefix}_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (report_dir / f"{args.report_prefix}_curve.csv").open("w", encoding="utf-8", newline="") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    (report_dir / f"{args.report_prefix}.md").write_text(
        "# DeepTLS multi-WSI overfit gate\n\n"
        f"- Status: **{gate_status}**\n"
        f"- Tiles: `{len(samples)}` from `{result['unique_wsi_count']}` WSIs; classes: `{sorted(classes)}`\n"
        f"- Loss: `{curve[0]['loss_total']:.6f}` → `{curve[-1]['loss_total']:.6f}`\n"
        f"- Recovery by class: `{recovery['recovery_by_class']}`\n"
        f"- Pilot allowed: **{result['pilot_allowed']}**\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": gate_status, "recovery": recovery["recovery_by_class"], "pilot_allowed": result["pilot_allowed"]}, ensure_ascii=False))
    return 0 if gate_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

