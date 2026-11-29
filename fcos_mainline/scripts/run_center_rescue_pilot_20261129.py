from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/data2/lyt/TLS_Detection_Starter')
MAINLINE = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-head-diagnosis-20261129/fcos_mainline'
E11 = ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/run_20ep/epoch_checkpoints/epoch_11.pt'
V2 = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120'
OUT_ROOT = ROOT / 'experiments/fcos_adapter_repair_v1/center_rescue_head_hard_positive_pilot_20261129'

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/scale_conditioned_candidate_20261120'))
sys.path.insert(0, str(MAINLINE / 'src'))
sys.path.insert(0, str(MAINLINE / 'work'))

from single_class_early_training import SingleClassTLSFCOS, build_dataset, merged_sample  # noqa: E402
from tlsdet.model import make_grid_spec  # noqa: E402
from center_rescue import CenterRescueHead, build_center_targets, center_losses  # noqa: E402


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []; seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen: fields.append(key); seen.add(key)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def load_base(device: torch.device):
    payload = torch.load(E11, map_location='cpu', weights_only=False)
    model = SingleClassTLSFCOS(int(payload.get('config', {}).get('input_dim', 1536))).to(device)
    missing, unexpected = model.load_state_dict(payload['model'], strict=False)
    if missing or unexpected: raise RuntimeError(f'E11 mismatch missing={missing} unexpected={unexpected}')
    return model, payload


def set_trainable(model, experiment: str):
    for p in model.parameters(): p.requires_grad_(False)
    model.center_head.requires_grad_(True)
    if experiment == 'B':
        for p in model.detector.backbone.parameters(): p.requires_grad_(True)
    elif experiment != 'A':
        raise ValueError(experiment)


def feature_forward(model, sample, device, grad: bool):
    pd = sample['patch_data']; spec = make_grid_spec(pd.coords, pd.patch_size_level0, pd.level_dim)
    features = pd.features.to(device); coords = pd.coords.to(device)
    image, valid = model._grid_image_and_valid(features, coords, spec)
    images, _ = model.detector.transform([image])
    if grad:
        fmap = list(model.detector.backbone(images.tensors).values())[0]
    else:
        with torch.no_grad(): fmap = list(model.detector.backbone(images.tensors).values())[0]
    return spec, valid.reshape(-1).bool(), fmap


def per_gt_hard_loss(outputs, targets):
    hm = outputs['heatmap'][0, 0].sigmoid().clamp(1e-4, 1 - 1e-4)
    off = outputs['offset'][0].permute(1, 2, 0)
    wh = outputs['wh'][0].permute(1, 2, 0)
    result = {}
    for gt_id, y, x in targets.per_gt_index:
        if not targets.per_gt_valid[gt_id]: continue
        hm_loss = float((-torch.log(hm[y, x]) * (1 - hm[y, x]).pow(2)).detach())
        off_loss = torch.abs(off[y, x] - targets.offset[:, y, x]).sum()
        wh_loss = torch.abs(wh[y, x] - targets.wh[:, y, x]).sum() * 0.1
        result[gt_id] = float((hm_loss + off_loss + wh_loss).detach())
    return result


def hard_weight_tensor(n: int, slide_id: str, hard_state: dict[tuple[str, int], float], device) -> torch.Tensor:
    vals = [hard_state.get((slide_id, i), 0.0) for i in range(n)]
    positive = [x for x in vals if x > 0]
    if not positive: return torch.ones(n, device=device)
    base = float(np.median(positive))
    weights = [min(2.0, max(1.0, 1.0 + 0.75 * (x / max(base, 1e-6) - 1.0))) if x > 0 else 1.0 for x in vals]
    return torch.as_tensor(weights, dtype=torch.float32, device=device)


def size_group(box, patch):
    scale = max(float(box[2] - box[0]), float(box[3] - box[1])) / max(float(patch), 1.0)
    return 'small_relative_to_patch' if scale <= 1.5 else ('medium_relative_to_patch' if scale <= 3.0 else 'large_relative_to_patch')


@torch.no_grad()
def decode_candidates(outputs, valid, stride, max_candidates=100, threshold=0.20, dedup_distance=1956.4):
    heat = outputs['heatmap'][0, 0].sigmoid(); offset = outputs['offset'][0].permute(1, 2, 0); wh = outputs['wh'][0].permute(1, 2, 0)
    pooled = torch.nn.functional.max_pool2d(heat[None, None], 3, stride=1, padding=1)[0, 0]
    keep = (heat >= threshold) & (heat == pooled) & valid.reshape(heat.shape)
    ys, xs = torch.where(keep)
    if len(xs) == 0: return []
    scores = heat[ys, xs]; order = torch.argsort(scores, descending=True)[:max_candidates]
    out = []
    for j in order.tolist():
        y, x = int(ys[j]), int(xs[j]); c = torch.stack((x + offset[y, x, 0], y + offset[y, x, 1])) * float(stride)
        wh_px = wh[y, x].clamp_min(0.5) * float(stride)
        box = torch.cat((c - wh_px / 2.0, c + wh_px / 2.0)).tolist()
        if any(math.dist(c.tolist(), q['center']) < dedup_distance for q in out): continue
        out.append({'center': c.tolist(), 'box': box, 'score': float(scores[j])})
    return out


def eval_val(model, dataset, device, threshold=0.20, dedup_distance=1956.4):
    rows = []; all_candidates = []
    for index in range(len(dataset)):
        sample = merged_sample(dataset[index]); rec = sample['record']; pd = sample['patch_data']
        spec, valid, fmap = feature_forward(model, sample, device, grad=False)
        outputs = model.center_head(fmap)
        candidates = decode_candidates(outputs, valid, pd.patch_size_level0, threshold=threshold, dedup_distance=dedup_distance)
        gt = sample['boxes'].numpy().tolist(); used = set(); tp = 0
        for cand in sorted(candidates, key=lambda x: x['score'], reverse=True):
            if not gt: continue
            distances = [math.dist(cand['center'], ((b[0]+b[2])/2, (b[1]+b[3])/2)) if i not in used else float('inf') for i,b in enumerate(gt)]
            j = int(np.argmin(distances)) if distances else -1
            if j >= 0 and distances[j] <= 2.0 * pd.patch_size_level0: used.add(j); tp += 1
        fp = max(0, len(candidates) - tp); fn = max(0, len(gt) - tp)
        rows.append({'slide_id': rec.slide_id, 'gt_count': len(gt), 'candidate_count': len(candidates), 'tp': tp, 'fp': fp, 'fn': fn,
                     'size_groups': json.dumps(collection_size_counts(gt, pd.patch_size_level0), ensure_ascii=False)})
        all_candidates.append({'slide_id': rec.slide_id, 'candidates': candidates, 'gt': gt, 'patch_size_level0': pd.patch_size_level0})
    tp = sum(r['tp'] for r in rows); fp = sum(r['fp'] for r in rows); fn = sum(r['fn'] for r in rows); n = len(rows)
    precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1); f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {'n_wsi': n, 'gt_count': tp + fn, 'candidate_count': sum(r['candidate_count'] for r in rows), 'tp': tp, 'fp': fp, 'fn': fn,
            'center_precision': precision, 'center_recall': recall, 'center_f1': f1, 'fp_per_wsi': fp / max(n, 1), 'candidate_per_wsi': sum(r['candidate_count'] for r in rows) / max(n, 1)}, rows, all_candidates


def collection_size_counts(boxes, patch):
    c = {'small_relative_to_patch': 0, 'medium_relative_to_patch': 0, 'large_relative_to_patch': 0}
    for b in boxes: c[size_group(b, patch)] += 1
    return c


def train_one(experiment: str, args):
    seed_all(args.seed); device = torch.device(args.device if args.device != 'cuda' or torch.cuda.is_available() else 'cpu')
    train_ds = build_dataset(V2 / 'manifests/train.csv', ROOT); val_ds = build_dataset(V2 / 'manifests/val.csv', ROOT)
    if args.max_train > 0: train_ds.records = train_ds.records[:args.max_train]
    if args.max_val > 0: val_ds.records = val_ds.records[:args.max_val]
    model, payload = load_base(device); model.center_head = CenterRescueHead(64, 64).to(device); set_trainable(model, experiment)
    out = OUT_ROOT / experiment; (out / 'checkpoints').mkdir(parents=True, exist_ok=True)
    groups = [{'params': model.center_head.parameters(), 'lr': args.lr}]
    if experiment == 'B': groups.append({'params': model.detector.backbone.parameters(), 'lr': args.lr * 0.1})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    history = []; hard_state: dict[tuple[str, int], float] = {}; best = -1e9; best_epoch = 0; stale = 0
    for epoch in range(0, args.epochs + 1):
        if epoch > 0:
            model.train(); new_hard = {}; running = {'heatmap': 0.0, 'offset': 0.0, 'wh': 0.0, 'total': 0.0}; steps = 0
            order = list(range(len(train_ds))); random.Random(args.seed + epoch).shuffle(order)
            for idx in order:
                sample = merged_sample(train_ds[idx]); rec = sample['record']; pd = sample['patch_data']
                optimizer.zero_grad(set_to_none=True)
                spec, valid, fmap = feature_forward(model, sample, device, grad=(experiment == 'B'))
                weights = hard_weight_tensor(len(sample['boxes']), rec.slide_id, hard_state, device)
                targets = build_center_targets(sample['boxes'].to(device), valid, pd.patch_size_level0, fmap.shape[-2], fmap.shape[-1], weights)
                outputs = model.center_head(fmap); losses = center_losses(outputs, targets, weights)
                losses['total'].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
                for k in running: running[k] += float(losses[k].detach())
                new_hard.update({(rec.slide_id, gt): value for gt, value in per_gt_hard_loss(outputs, targets).items()}); steps += 1
                del fmap, outputs, losses
                if device.type == 'cuda': torch.cuda.empty_cache()
            hard_state = new_hard
            train_metrics = {f'train_{k}': v / max(steps, 1) for k, v in running.items()}
        else:
            train_metrics = {'train_heatmap': None, 'train_offset': None, 'train_wh': None, 'train_total': None}
        val_metrics, val_rows, val_candidates = eval_val(model, val_ds, device, threshold=args.threshold, dedup_distance=args.dedup_distance)
        row = {'experiment': experiment, 'epoch': epoch, **train_metrics, **val_metrics}; history.append(row); write_csv(out / 'centernet_training_history.csv', history)
        score = float(val_metrics['center_recall']) - 0.002 * float(val_metrics['fp_per_wsi'])
        if epoch == 0 or score > best:
            best, best_epoch, stale = score, epoch, 0
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'experiment': experiment, 'score': score, 'hard_state': hard_state,
                        'e11_checkpoint': str(E11), 'model_config': {'input_channels': 64, 'hidden_channels': 64}}, out / 'checkpoints/best.pt')
        else:
            stale += 1
        torch.save({'model': model.state_dict(), 'epoch': epoch, 'experiment': experiment, 'score': score, 'hard_state': hard_state,
                    'e11_checkpoint': str(E11), 'model_config': {'input_channels': 64, 'hidden_channels': 64}}, out / 'checkpoints/last.pt')
        print(json.dumps({'experiment': experiment, 'epoch': epoch, 'val': val_metrics, 'best_epoch': best_epoch, 'stale': stale}), flush=True)
        if epoch > 0 and stale >= args.patience: break
    provenance = {'experiment': experiment, 'epochs_requested': args.epochs, 'best_epoch': best_epoch, 'checkpoint': str(E11), 'checkpoint_sha256': sha256(E11),
                  'train_wsi': len(train_ds), 'val_wsi': len(val_ds), 'threshold': args.threshold, 'dedup_distance_level0': args.dedup_distance,
                  'hard_positive': {'enabled': True, 'weight_min': 1.0, 'weight_max': 2.0, 'formula': 'clip(1 + 0.75*(previous_gt_loss/median_loss - 1), 1, 2); train-only previous-epoch loss'},
                  'frozen_scope': 'H-Optimus/Projection/Scatter frozen; original FCOS head frozen; FPN frozen in A and low-LR trainable in B; CenterRescueHead trainable',
                  'center_source': 'CenterNet Objects as Points (official xingyizhou/CenterNet gaussian radius, UMich Gaussian, modified focal loss), adapted to one FeatureGridFPN level',
                  'center_source_url': 'https://github.com/xingyizhou/CenterNet', 'runtime_torch': torch.__version__, 'runtime_torchvision': __import__('torchvision').__version__}
    (out / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--experiment', choices=['A', 'B'], required=True); ap.add_argument('--device', default='cuda:2')
    ap.add_argument('--epochs', type=int, default=12); ap.add_argument('--patience', type=int, default=3); ap.add_argument('--max-train', type=int, default=0); ap.add_argument('--max-val', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--weight-decay', type=float, default=1e-4); ap.add_argument('--threshold', type=float, default=0.20); ap.add_argument('--dedup-distance', type=float, default=1956.4); ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args(); train_one(args.experiment, args)


if __name__ == '__main__': main()
