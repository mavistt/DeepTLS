#!/usr/bin/env python
"""Train the TLS candidate-level gated-attention MIL classifier.

The detector is trained separately. XML boxes provide supervised candidate bags:
patch features whose centers fall inside each annotated box are pooled to predict
Primary (0) vs Secondary (1).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from tlsdet.config import load_config, resolve_project_path
from tlsdet.dataset import FeatureSlideDataset
from tlsdet.model import TLSCandidateMIL, make_grid_spec
from tlsdet.checkpoint import load_checkpoint


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _box_iou(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    if not len(boxes_a) or not len(boxes_b):
        return boxes_a.new_zeros((len(boxes_a), len(boxes_b)))
    lt = torch.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = torch.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = (rb - lt).clamp_min(0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]).clamp_min(0) * (boxes_a[:, 3] - boxes_a[:, 1]).clamp_min(0)
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]).clamp_min(0) * (boxes_b[:, 3] - boxes_b[:, 1]).clamp_min(0)
    return inter / (area_a[:, None] + area_b[None, :] - inter).clamp_min(1e-6)


def candidate_bags(sample: dict, detector=None, device: torch.device | None = None,
                  match_iou: float = 0.30, background_ratio: float = 2.0) -> tuple[list[torch.Tensor], torch.Tensor]:
    pd = sample['patch_data']
    centers = pd.centers
    if detector is not None:
        spec = make_grid_spec(pd.coords, pd.patch_size_level0, pd.level_dim)
        with torch.no_grad():
            pred = detector.predict(pd.features.to(device), pd.coords.to(device), spec, score_threshold=0.01)
        proposal_boxes = pred['boxes'].detach().cpu()
        proposal_scores = pred['scores'].detach().cpu()
        gt_boxes = sample['boxes'].float()
        gt_labels = sample['labels'].long()
        overlaps = _box_iou(proposal_boxes, gt_boxes)
        positives, negatives = [], []
        for i in range(len(proposal_boxes)):
            if len(gt_boxes):
                value, j = overlaps[i].max(dim=0)
                if float(value) >= match_iou:
                    positives.append((proposal_boxes[i], int(gt_labels[j]), float(proposal_scores[i])))
                    continue
            # Unmatched detector proposals are hard Background examples.
            negatives.append((proposal_boxes[i], 2, float(proposal_scores[i])))
        negatives.sort(key=lambda x: x[2], reverse=True)
        max_neg = int(max(1, round(max(1, len(positives)) * background_ratio)))
        pairs = positives + negatives[:max_neg]
        candidate_boxes = [x[0] for x in pairs]
        candidate_labels = [x[1] for x in pairs]
    else:
        candidate_boxes = list(sample['boxes'])
        candidate_labels = [int(x) for x in sample['labels']]
    bags: list[torch.Tensor] = []
    labels: list[int] = []
    for box, label in zip(candidate_boxes, candidate_labels):
        mask = (
            (centers[:, 0] >= box[0]) & (centers[:, 0] <= box[2])
            & (centers[:, 1] >= box[1]) & (centers[:, 1] <= box[3])
        )
        if bool(mask.any()):
            bags.append(pd.features[mask])
            labels.append(int(label))
    return bags, torch.tensor(labels, dtype=torch.long)


def forward_chunk(model: TLSCandidateMIL, bags: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    features = torch.cat(bags, dim=0).to(device, non_blocking=True)
    sizes = torch.tensor([len(bag) for bag in bags], dtype=torch.long, device=device)
    bag_ids = torch.repeat_interleave(torch.arange(len(bags), device=device), sizes)
    return model.forward_ragged(features, bag_ids, len(bags)).class_logits


@torch.no_grad()
def evaluate(model: TLSCandidateMIL, dataset: FeatureSlideDataset, device: torch.device,
             max_slides: int = 0, detector=None, match_iou: float = 0.30,
             background_ratio: float = 2.0) -> dict:
    model.eval()
    total = correct = 0
    num_classes = model.num_classes
    tp = [0] * num_classes
    fp = [0] * num_classes
    fn = [0] * num_classes
    slides = dataset.records if max_slides <= 0 else dataset.records[:max_slides]
    old = dataset.records
    dataset.records = slides
    try:
        for idx in range(len(dataset)):
            bags, labels = candidate_bags(dataset[idx], detector, device, match_iou, background_ratio)
            for start in range(0, len(bags), 64):
                chunk = bags[start:start + 64]
                target = labels[start:start + 64].to(device)
                pred = forward_chunk(model, chunk, device).argmax(dim=1)
                correct += int((pred == target).sum())
                total += len(target)
                for cls in range(num_classes):
                    tp[cls] += int(((pred == cls) & (target == cls)).sum())
                    fp[cls] += int(((pred == cls) & (target != cls)).sum())
                    fn[cls] += int(((pred != cls) & (target == cls)).sum())
    finally:
        dataset.records = old
    f1 = []
    for cls in range(num_classes):
        precision = tp[cls] / max(tp[cls] + fp[cls], 1)
        recall = tp[cls] / max(tp[cls] + fn[cls], 1)
        f1.append(2 * precision * recall / max(precision + recall, 1e-12))
    foreground_total = sum(tp[:2]) + sum(fn[:2])
    foreground_correct = sum(tp[:2])
    return {
        'candidate_count': total,
        'candidate_accuracy': correct / total if total else 0.0,
        'foreground_accuracy': foreground_correct / max(foreground_total, 1),
        'macro_f1': sum(f1) / len(f1),
        'class_f1': f1,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(ROOT / 'config/config.yaml'))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--max-train', type=int, default=0)
    ap.add_argument('--max-val', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--checkpoint-dir', default=None)
    ap.add_argument('--detector-checkpoint', default=None, help='Use detector proposals matched to XML boxes instead of oracle XML boxes')
    ap.add_argument('--match-iou', type=float, default=0.30)
    ap.add_argument('--background-ratio', type=float, default=2.0, help='Hard-negative candidates per matched positive')
    ap.add_argument('--run-dir', default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_all(int(cfg['project']['seed']))
    device = torch.device(args.device if args.device != 'cuda' or torch.cuda.is_available() else 'cpu')
    split_dir = resolve_project_path(cfg, cfg['paths']['split_dir'])
    out = resolve_project_path(cfg, cfg['paths']['prepath_output_dir'])
    common = (cfg['_project_root'], out, cfg['prepath']['features_subdir'], cfg['prepath']['coords_subdir'])
    train_ds = FeatureSlideDataset(split_dir / 'train.csv', *common)
    val_ds = FeatureSlideDataset(split_dir / 'val.csv', *common)
    if args.max_train > 0:
        train_ds.records = train_ds.records[:args.max_train]
    if args.max_val > 0:
        val_ds.records = val_ds.records[:args.max_val]

    input_dim = int(train_ds[0]['patch_data'].features.shape[1])
    mil_cfg = cfg.get('candidate_mil', {})
    model = TLSCandidateMIL(
        input_dim=input_dim,
        hidden_dim=int(mil_cfg.get('hidden_dim', 256)),
        attention_dim=int(mil_cfg.get('attention_dim', 128)),
        dropout=float(mil_cfg.get('dropout', 0.10)),
        num_classes=int(mil_cfg.get('num_classes', 3)),
    ).to(device)
    detector = None
    if args.detector_checkpoint:
        detector, _ = load_checkpoint(args.detector_checkpoint, device)
        detector.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=float(mil_cfg.get('lr', 1e-4)), weight_decay=float(mil_cfg.get('weight_decay', 1e-4)))
    bg_weight = float(mil_cfg.get('background_weight', 0.5))
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0, bg_weight], device=device) if model.num_classes == 3 else None)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (Path(args.run_dir) / 'checkpoints_mil' if args.run_dir else resolve_project_path(cfg, cfg['paths']['checkpoint_dir']) / 'candidate_mil')
    if not ckpt_dir.is_absolute():
        ckpt_dir = resolve_project_path(cfg, ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = (Path(args.run_dir) / 'logs' / 'mil_train.log') if args.run_dir else ckpt_dir / 'train.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(f'detector_checkpoint={args.detector_checkpoint or "oracle_boxes"}\nmatch_iou={args.match_iou}\nbackground_ratio={args.background_ratio}\nnum_classes={model.num_classes}\n', encoding='utf-8')
    best = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_ds)))
        random.Random(int(cfg['project']['seed']) + epoch).shuffle(order)
        losses = []
        for idx in tqdm(order, desc=f'mil train {epoch}'):
            bags, labels = candidate_bags(train_ds[idx], detector, device, args.match_iou, args.background_ratio)
            if not bags:
                continue
            opt.zero_grad(set_to_none=True)
            for start in range(0, len(bags), 64):
                chunk = bags[start:start + 64]
                target = labels[start:start + 64].to(device)
                logits = forward_chunk(model, chunk, device)
                loss = criterion(logits, target)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'non-finite MIL loss on slide {train_ds[idx]["record"].slide_id}')
                loss.backward()
                losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        val = evaluate(model, val_ds, device, args.max_val, detector, args.match_iou, args.background_ratio)
        row = {'epoch': epoch, 'train_loss': float(np.mean(losses)) if losses else None, 'val': val}
        history.append(row)
        with log_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(json.dumps(row, ensure_ascii=False), flush=True)
        payload = {
            'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch,
            'input_dim': input_dim, 'model_cfg': mil_cfg, 'history': history,
        }
        torch.save(payload, ckpt_dir / 'last.pt')
        if val['macro_f1'] > best:
            best = val['macro_f1']
            torch.save(payload, ckpt_dir / 'best.pt')
    (ckpt_dir / 'history.json').write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')
    print('MIL training finished:', ckpt_dir / 'best.pt')


if __name__ == '__main__':
    main()
