#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tlsdet.checkpoint import build_model, save_checkpoint
from tlsdet.config import load_config, resolve_project_path
from tlsdet.dataset import FeatureSlideDataset, missing_feature_files
from tlsdet.eval_utils import collect_predictions, score_collected
from tlsdet.model import make_grid_spec


def is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def setup_distributed() -> tuple[int, int, torch.device]:
    if not is_distributed():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, device
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    return rank, world, torch.device("cuda", local_rank)


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_logger(run_dir: Path, rank: int) -> logging.Logger:
    logger = logging.getLogger("tlsdet.train")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    if rank != 0:
        logger.addHandler(logging.NullHandler())
        return logger
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(run_dir / "logs" / "train.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def run_dir_from_args(args: argparse.Namespace) -> Path:
    if args.run_dir:
        return Path(args.run_dir)
    name = args.run_name or datetime.now().strftime("vfnet_fcos_%Y%m%d_%H%M%S")
    return ROOT / "outputs" / "runs" / name


def local_epoch_order(indices: list[int], epoch: int, seed: int, rank: int, world: int) -> list[int]:
    order = list(indices)
    random.Random(seed + epoch).shuffle(order)
    if world == 1:
        return order
    # Pad each shard to equal length so DDP performs the same number of all-reduces.
    per_rank = (len(order) + world - 1) // world
    order = order + order[: max(0, per_rank * world - len(order))]
    return order[rank::world]


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the shared VFNet-style + FCOS detector")
    ap.add_argument("--config", default=str(ROOT / "config/config.yaml"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--split-dir", default=None, help="Optional split directory override")
    ap.add_argument("--target-mode", choices=["boxes", "center"], default="boxes")
    ap.add_argument("--center-box-cells", type=float, default=1.0)
    ap.add_argument("--architecture", default=None)
    ap.add_argument("--nms-threshold", type=float, default=None)
    ap.add_argument("--eval-score-threshold", type=float, default=None,
                    help="Validation score threshold; tune after training if omitted.")
    ap.add_argument("--oversample-dense-factor", type=float, default=1.0,
                    help="Repeat high-density slides in the training order (>=1).")
    args = ap.parse_args()

    rank, world, device = setup_distributed()
    cfg = load_config(args.config)
    if args.architecture:
        cfg["model"]["architecture"] = args.architecture
        cfg["model"]["name"] = args.architecture
    if args.nms_threshold is not None:
        cfg["model"]["nms_threshold"] = float(args.nms_threshold)
    seed_all(int(cfg["project"]["seed"]) + rank)
    run_dir = run_dir_from_args(args)
    if rank == 0:
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        (run_dir / "predictions").mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        (run_dir / "runtime_args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")
    if world > 1:
        dist.barrier()
    logger = configure_logger(run_dir, rank)
    if rank == 0:
        logger.info("run_dir=%s", run_dir)
        logger.info("architecture=%s target_mode=%s center_box_cells=%.3f split_dir=%s world_size=%d device=%s",
                    cfg["model"].get("architecture", cfg["model"].get("name")), args.target_mode,
                    args.center_box_cells, args.split_dir or cfg["paths"]["split_dir"], world, device)
        logger.info("eval_score_threshold=%s", args.eval_score_threshold if args.eval_score_threshold is not None else cfg["evaluation"]["default_score_threshold"])
        logger.info("oversample_dense_factor=%.2f", args.oversample_dense_factor)

    split_dir = Path(args.split_dir).resolve() if args.split_dir else resolve_project_path(cfg, cfg["paths"]["split_dir"])
    out = resolve_project_path(cfg, cfg["paths"]["prepath_output_dir"])
    common = (cfg["_project_root"], out, cfg["prepath"]["features_subdir"], cfg["prepath"]["coords_subdir"])
    train_ds = FeatureSlideDataset(split_dir / "train.csv", *common, target_mode=args.target_mode,
                                   center_box_cells=args.center_box_cells)
    val_ds = FeatureSlideDataset(split_dir / "val.csv", *common, target_mode=args.target_mode,
                                 center_box_cells=args.center_box_cells)
    if args.max_train > 0:
        train_ds.records = train_ds.records[:args.max_train]
    if args.max_val > 0:
        val_ds.records = val_ds.records[:args.max_val]
    train_indices = list(range(len(train_ds)))
    if args.oversample_dense_factor > 1.0:
        dense = [i for i, rec in enumerate(train_ds.records) if rec.density_bin in {"16-30", "31+"}]
        extra = int(round((args.oversample_dense_factor - 1.0) * len(dense)))
        train_indices.extend(dense * max(0, extra // max(1, len(dense))))
        train_indices.extend(dense[: max(0, extra % max(1, len(dense)))])
    missing = missing_feature_files(train_ds) + missing_feature_files(val_ds)
    if missing:
        raise RuntimeError(f"feature extraction incomplete; first missing={missing[:3]}")

    input_dim = int(train_ds[0]["patch_data"].features.shape[1])
    model = build_model(cfg["model"], input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["lr"]), weight_decay=float(cfg["training"]["weight_decay"]))
    amp = bool(cfg["training"].get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start_epoch = 1
    best_score = -1e18
    if args.resume:
        payload = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"])
        if payload.get("optimizer"):
            optimizer.load_state_dict(payload["optimizer"])
        start_epoch = int(payload.get("epoch", 0)) + 1
        best_score = float(payload.get("best_metric", -1e18))
        if rank == 0:
            logger.info("resumed checkpoint=%s start_epoch=%d best_score=%.6f", args.resume, start_epoch, best_score)
    if world > 1:
        model = DDP(model, device_ids=[device.index], broadcast_buffers=False, find_unused_parameters=False)

    epochs = args.epochs if args.epochs > 0 else int(cfg["training"]["epochs"])
    history: list[dict] = []
    history_path = run_dir / "history.json"
    if rank == 0 and history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
    patience = int(cfg["training"].get("early_stopping_patience", 7))
    stale_epochs = 0

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        order = local_epoch_order(train_indices, epoch, int(cfg["project"]["seed"]), rank, world)
        running = 0.0
        bar = tqdm(order, desc=f"train {epoch} rank{rank}", disable=rank != 0)
        for idx in bar:
            sample = train_ds[idx]
            pd = sample["patch_data"]
            spec = make_grid_spec(pd.coords, pd.patch_size_level0, pd.level_dim)
            features = pd.features.to(device, non_blocking=True)
            coords = pd.coords.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                losses = model(features, coords, spec, sample["boxes"], sample["labels"], float(cfg["model"]["min_target_cells"]))
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                logger.warning("non-finite loss skipped slide=%s losses=%s", sample["record"].slide_id, {k: float(v.detach()) for k, v in losses.items()})
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["grad_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.detach())
            if rank == 0:
                bar.set_postfix(loss=f"{float(loss):.3f}")

        if world > 1:
            total = torch.tensor([running, float(len(order))], device=device)
            dist.all_reduce(total, op=dist.ReduceOp.SUM)
            train_loss = float((total[0] / total[1]).item())
        else:
            train_loss = running / max(1, len(order))

        if world > 1:
            dist.barrier()
        if rank == 0:
            eval_model = model.module if hasattr(model, "module") else model
            preds = collect_predictions(eval_model, val_ds, device, internal_threshold=float(cfg["model"]["score_threshold"]))
            eval_threshold = float(args.eval_score_threshold if args.eval_score_threshold is not None else cfg["evaluation"]["default_score_threshold"])
            metrics, _ = score_collected(preds, eval_threshold, float(cfg["evaluation"]["center_match_tolerance_cells"]))
            # The deployed task is slide-level Primary/Secondary counting.
            # Select checkpoints by count error first; center F1 is only a
            # small stabilizing secondary term.
            mean_count_mae = float(metrics.get("mean_count_mae", 1e6))
            center_f1 = float(metrics.get("center_f1", 0.0))
            selection = -mean_count_mae + 0.1 * center_f1
            row = {"epoch": epoch, "train_loss": train_loss, "val": metrics, "selection_score": selection}
            history.append(row)
            logger.info("epoch=%d train_loss=%.6f val=%s", epoch, train_loss, json.dumps(metrics, ensure_ascii=False))
            save_checkpoint(run_dir / "checkpoints" / "last.pt", eval_model, optimizer, epoch, cfg, input_dim, best_score, {"run_dir": str(run_dir)})
            if selection > best_score:
                best_score = selection
                stale_epochs = 0
                save_checkpoint(run_dir / "checkpoints" / "best.pt", eval_model, optimizer, epoch, cfg, input_dim, best_score, {"run_dir": str(run_dir)})
                logger.info("saved_best epoch=%d selection_score=%.6f", epoch, best_score)
            else:
                stale_epochs += 1
            history_path.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
            if patience > 0 and stale_epochs >= patience:
                logger.info("early_stopping epoch=%d patience=%d", epoch, patience)
                stop_flag = True
            else:
                stop_flag = False
        else:
            stop_flag = False
        if world > 1:
            stop_tensor = torch.tensor([int(stop_flag)], device=device)
            dist.broadcast(stop_tensor, src=0)
            stop_flag = bool(stop_tensor.item())
            dist.barrier()
        if stop_flag:
            break
    if rank == 0:
        logger.info("training_finished best=%s", run_dir / "checkpoints" / "best.pt")
    cleanup_distributed()


if __name__ == "__main__":
    main()
