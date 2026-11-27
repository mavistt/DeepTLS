#!/usr/bin/env python3
"""Run a reproducible epoch-based Natural/weighted single-class TLS baseline.

The model is official torchvision Mask R-CNN ResNet50-FPN v2 with COCO
backbone weights and fresh two-class box/mask heads.  Each epoch consumes the
same number of tile draws as the audited train exposure pool, while the
sampling policy is recorded explicitly.  Validation remains on the original
unresampled V2 pool.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from deeptls.dataset import DeepTLSTileDataset, read_csv
from deeptls.augment import AugmentedDataset
from deeptls.models import build_maskrcnn
from deeptls.sampler import build_exposure_rows, sample_indices, summarize_draw
from train_single_tls import evaluate


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_model(weights: Any, input_size: int):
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


def load_dataset(args, split: str, manifest_prefix: str | None = None) -> DeepTLSTileDataset:
    data_root = args.deeptls_root / "data/manifests/deeptls"
    selected_prefix = manifest_prefix or args.manifest_prefix
    dataset = DeepTLSTileDataset(
        manifest_path=data_root / f"{selected_prefix}_manifest.csv",
        target_map_path=data_root / f"{selected_prefix}_target_map.csv",
        old_root=args.old_root,
        split=split,
        task_mode="single_tls",
        rgb_cache_dir=args.cache_dir,
    )
    if split == "train" and args.max_train_tiles is not None:
        dataset.rows = dataset.rows[: max(0, int(args.max_train_tiles))]
    if split == "val" and args.max_val_tiles is not None:
        dataset.rows = dataset.rows[: max(0, int(args.max_val_tiles))]
    if not dataset.rows:
        raise RuntimeError(f"no rows after limit for split={split}")
    missing = [row["tile_id"] for row in dataset.rows if not (args.cache_dir / f"{row['tile_id']}.png").exists()]
    if missing and args.require_cache:
        raise RuntimeError(f"cache missing {len(missing)} {split} tiles; run build_rgb_cache.py first")
    print(json.dumps({"split": split, "manifest_prefix": selected_prefix, "tile_count": len(dataset), "cache_missing": len(missing), "cache_dir": str(args.cache_dir)}), flush=True)
    return dataset


def move_optimizer_state(optimizer, device) -> None:
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if hasattr(value, "to"):
                state[key] = value.to(device)


def save_checkpoint(path: Path, *, model, optimizer, scheduler, epoch: int, args, metrics: dict[str, Any], sampling_summary: dict[str, Any]) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "task_mode": "single_tls",
            "num_classes": 2,
            "class_map": {"0": "background", "1": "TLS"},
            "input_size": args.input_size,
            "manifest_prefix": args.manifest_prefix,
            "sampling": args.sampling,
            "augmentation": args.augmentation,
            "seed": args.seed,
            "learning_rate": args.learning_rate,
            "official_weights": args.weights_url,
            "cache_dir": str(args.cache_dir),
            "epoch_metrics": metrics,
            "sampling_summary": sampling_summary,
        },
        path,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-root", type=Path, default=Path("/data2/lyt/TLS_Detection_Starter"))
    parser.add_argument("--deeptls-root", type=Path, default=ROOT)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--manifest-prefix", default="deeptls_rgb_tile_complete_s1024_v2")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--augmentation", choices=("none", "light", "flip_rotate", "flip_rotate_color"), default="none")
    parser.add_argument("--sampling", choices=("Natural", "Balanced-40", "Balanced-50", "WSI-balanced", "Size-aware", "Hard-example"), default="Natural")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--eval-score-threshold", type=float, default=0.05)
    parser.add_argument("--step-size", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--report-prefix", default="stage1_natural_epoch_baseline_s1024_i512")
    parser.add_argument("--eval-split", choices=("val", "none"), default="val", help="Use Val during training, or skip in the final Train+Val fit.")
    parser.add_argument("--eval-manifest-prefix", default=None, help="Optional manifest prefix for evaluation; defaults to --manifest-prefix.")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--hard-example-csv", type=Path, default=None)
    parser.add_argument("--max-train-tiles", type=int, default=None)
    parser.add_argument("--max-val-tiles", type=int, default=None)
    parser.add_argument("--allow-missing-cache", action="store_true")
    args = parser.parse_args()
    import torch
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights

    args.deeptls_root = args.deeptls_root.resolve()
    args.old_root = args.old_root.resolve()
    args.cache_dir = (args.cache_dir or (args.deeptls_root / "data/cache/rgb_s1024_v2")).resolve()
    args.device = torch.device(args.device)
    args.require_cache = not args.allow_missing_cache
    args.weights_url = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT.url
    if args.epochs <= 0:
        raise SystemExit("epochs must be positive")
    set_seed(args.seed)
    if args.device.type == "cuda":
        torch.cuda.set_device(args.device)
        torch.cuda.empty_cache()

    data_root = args.deeptls_root / "data/manifests/deeptls"
    target_rows = read_csv(data_root / f"{args.manifest_prefix}_target_map.csv")
    train_dataset = load_dataset(args, "train")
    val_dataset = None if args.eval_split == "none" else load_dataset(args, args.eval_split, args.eval_manifest_prefix)
    exposure_rows = build_exposure_rows(train_dataset.rows, target_rows, split="train")
    if not exposure_rows:
        raise RuntimeError("empty train exposure plan")
    if args.sampling == "Hard-example":
        if args.hard_example_csv is None:
            raise RuntimeError("Hard-example sampling requires --hard-example-csv from a Train-only diagnosis")
        hard_rows = read_csv(args.hard_example_csv)
        hard_misses: dict[str, int] = {}
        for row in hard_rows:
            tile_id = str(row.get("tile_id", ""))
            if not tile_id:
                continue
            try:
                missed = float(row.get("final_box_iou", row.get("box_iou", 0.0))) < 0.5
            except (TypeError, ValueError):
                missed = True
            if missed:
                hard_misses[tile_id] = hard_misses.get(tile_id, 0) + 1
        for row in exposure_rows:
            miss_count = hard_misses.get(str(row["tile_id"]), 0)
            row["hard_miss_count"] = miss_count
            row["hard_miss_fraction"] = min(2.0, float(miss_count) / max(1, len(row["instance_ids"])))
        print(json.dumps({"hard_example_tiles": sum(value > 0 for value in hard_misses.values()), "hard_example_missed_instances": sum(hard_misses.values()), "hard_example_csv": str(args.hard_example_csv)}), flush=True)
    id_to_index = {row["tile_id"]: index for index, row in enumerate(train_dataset.rows)}
    missing_ids = [str(row["tile_id"]) for row in exposure_rows if str(row["tile_id"]) not in id_to_index]
    if missing_ids:
        raise RuntimeError(f"exposure rows not represented by dataset: {missing_ids[:3]}")

    model = make_model(MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT, args.input_size)
    model.to(args.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    start_epoch = 1
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model_state"])
        if checkpoint.get("optimizer_state"):
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            move_optimizer_state(optimizer, args.device)
        if checkpoint.get("scheduler_state"):
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        print(json.dumps({"resumed_from": str(args.resume), "start_epoch": start_epoch}), flush=True)

    report_root = args.deeptls_root / "reports/deeptls"
    checkpoint_root = report_root / "stage1_checkpoints"
    epoch_metrics_path = report_root / f"{args.report_prefix}_epoch_metrics.csv"
    epoch_records: list[dict[str, Any]] = []
    started = time.perf_counter()
    best_recall = -1.0
    best_epoch = None
    training_source = train_dataset if args.augmentation == "none" else AugmentedDataset(train_dataset, args.augmentation, seed=args.seed)
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_started = time.perf_counter()
        indices, _, _ = sample_indices(exposure_rows, args.sampling, sample_size=len(exposure_rows), seed=args.seed + epoch - 1)
        sample_plan = [id_to_index[str(exposure_rows[int(index)]["tile_id"])] for index in indices]
        sampling_summary = summarize_draw(exposure_rows, indices)
        model.train()
        loss_rows: list[dict[str, float]] = []
        for step, index in enumerate(sample_plan, start=1):
            image, target, _ = training_source[index]
            target_on_device = {key: value.to(args.device) if hasattr(value, "to") else value for key, value in target.items()}
            optimizer.zero_grad(set_to_none=True)
            losses = model([image.to(args.device)], [target_on_device])
            total = sum(losses.values())
            if not torch.isfinite(total).item():
                raise RuntimeError(f"non-finite loss at epoch={epoch}, step={step}: {losses}")
            total.backward()
            optimizer.step()
            loss_rows.append({"loss_total": float(total.detach().cpu()), **{key: float(value.detach().cpu()) for key, value in losses.items()}})
            if step == 1 or step % 128 == 0 or step == len(sample_plan):
                print(json.dumps({"epoch": epoch, "step": step, "steps": len(sample_plan), "loss_total": loss_rows[-1]["loss_total"]}), flush=True)
        scheduler.step()
        loss_means = {key: float(np.mean([row[key] for row in loss_rows])) for key in loss_rows[0]}
        evaluation = evaluate(
            model,
            (val_dataset[index] for index in range(len(val_dataset))),
            args.device,
            args.eval_score_threshold,
            input_size=args.input_size,
        ) if val_dataset is not None else {}
        metrics = {
            "epoch": epoch,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "steps": len(sample_plan),
            **loss_means,
            **{key: value for key, value in evaluation.items() if key != "per_instance"},
            "elapsed_seconds": time.perf_counter() - epoch_started,
        }
        epoch_records.append(metrics)
        epoch_path = checkpoint_root / f"{args.report_prefix}_epoch{epoch:02d}.pt"
        save_checkpoint(epoch_path, model=model, optimizer=optimizer, scheduler=scheduler, epoch=epoch, args=args, metrics=metrics, sampling_summary=sampling_summary)
        save_checkpoint(checkpoint_root / f"{args.report_prefix}_latest.pt", model=model, optimizer=optimizer, scheduler=scheduler, epoch=epoch, args=args, metrics=metrics, sampling_summary=sampling_summary)
        current_recall = float(metrics.get("box_recall_iou_0_5", -1.0))
        if current_recall > best_recall:
            best_recall = current_recall
            best_epoch = epoch
            save_checkpoint(checkpoint_root / f"{args.report_prefix}_best.pt", model=model, optimizer=optimizer, scheduler=scheduler, epoch=epoch, args=args, metrics=metrics, sampling_summary=sampling_summary)
        print(json.dumps({"epoch_complete": epoch, "metrics": {key: metrics.get(key) for key in ("box_recall_iou_0_5", "mask_recall_iou_0_5", "precision_iou_0_5", "f1_iou_0_5", "ap50", "count_mae")}}, ensure_ascii=False), flush=True)

    fields = list(epoch_records[0]) if epoch_records else []
    with epoch_metrics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(epoch_records)
    final = epoch_records[-1]
    summary = {
        "status": "PASS_WITH_LIMITATION",
        "task": "official torchvision single-foreground TLS Mask R-CNN epoch baseline",
        "model": "Mask R-CNN ResNet50-FPN v2",
        "task_mode": "single_tls",
        "class_map": {"0": "background", "1": "TLS"},
        "source_class_metadata_preserved": True,
        "input_size": args.input_size,
        "manifest_prefix": args.manifest_prefix,
        "sampling": args.sampling,
        "augmentation": args.augmentation,
        "epochs": args.epochs,
        "start_epoch": start_epoch,
        "train_tile_count": len(train_dataset),
        "val_tile_count": len(val_dataset) if val_dataset is not None else 0,
        "train_exposure_tile_count": len(exposure_rows),
        "cache_dir": str(args.cache_dir),
        "cache_required": args.require_cache,
        "official_weights": args.weights_url,
        "best_epoch_by_box_recall": best_epoch,
        "best_box_recall_iou_0_5": best_recall,
        "final_epoch_metrics": final,
        "elapsed_seconds": time.perf_counter() - started,
        "epoch_metrics_csv": str(epoch_metrics_path),
        "limitations": [
            "Current audited manifest is annotation-bearing positive tiles; unlabeled regions are not verified negatives.",
            "Validation and test remain original V2 pools; no test tuning was performed.",
            "Formal WSI-level precision/counting remains restricted by annotation completeness.",
            "This experiment does not start Swin/SENet or Cell Mask R-CNN.",
        ],
    }
    summary_path = report_root / f"{args.report_prefix}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = [
        f"# {args.report_prefix}",
        "",
        f"- Status: **{summary['status']}**",
        f"- Model: `{summary['model']}`; task mode: `single_tls` (background/TLS)",
        f"- Sampling: `{args.sampling}`; augmentation: `{args.augmentation}`; epochs: `{args.epochs}`; input: `{args.input_size}`",
        f"- Train/Val tiles: `{len(train_dataset)}` / `{len(val_dataset) if val_dataset is not None else 0}`; train exposure rows: `{len(exposure_rows)}`",
        f"- Best epoch: `{best_epoch}`; best Box Recall@0.5: `{best_recall:.4f}`",
        f"- Final Box/Mask Recall@0.5: `{float(final.get('box_recall_iou_0_5', float('nan'))):.4f}` / `{float(final.get('mask_recall_iou_0_5', float('nan'))):.4f}`",
        f"- Final Precision/F1/AP50/AP75: `{float(final.get('precision_iou_0_5', float('nan'))):.4f}` / `{float(final.get('f1_iou_0_5', float('nan'))):.4f}` / `{float(final.get('ap50', float('nan'))):.4f}` / `{float(final.get('ap75', float('nan'))):.4f}`",
        f"- Cache: `{args.cache_dir}`; cache required: `{args.require_cache}`",
        f"- Epoch metrics: `{epoch_metrics_path}`",
        "",
        "## Limitations",
        "",
        *[f"- {item}" for item in summary["limitations"]],
    ]
    (report_root / f"{args.report_prefix}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"status": summary["status"], "best_epoch": best_epoch, "best_box_recall_iou_0_5": best_recall, "final": final, "summary": str(summary_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
