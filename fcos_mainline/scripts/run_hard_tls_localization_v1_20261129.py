from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch


ROOT = Path('/data2/lyt/TLS_Detection_Starter')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/scale_conditioned_candidate_20261120'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_standard_control_v1/diagnostics_v2'))

from mapping_consolidation import boxes_level0_to_grid  # noqa: E402
from single_class_early_training import (  # noqa: E402
    SingleClassTLSFCOS,
    _sorted_predictions,
    build_dataset,
    center_match_one_class,
    collect_outputs,
    evaluate_outputs,
    jsonable_outputs,
    merged_sample,
    save_checkpoint,
)
from tlsdet.annotations import load_slide_annotations  # noqa: E402
from tlsdet.model import make_grid_spec  # noqa: E402


E11 = ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/run_20ep/epoch_checkpoints/epoch_11.pt'
ROOT_CAUSE = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-head-diagnosis-20261129/fcos_mainline/reports/diagnostics/fcos_head_diagnosis_20261129/per_gt_root_cause.csv'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def patch_size_level0(coords_path: Path) -> float:
    with h5py.File(coords_path, 'r') as h:
        ds = h['coords']
        patch = float(ds.attrs.get('patch_size', 256))
        downsample = float(np.asarray(ds.attrs.get('downsample', (1.0, 1.0))).reshape(-1)[0])
    return patch * downsample


def slide_hard_stats(dataset, root_cause_by_slide: dict[str, list[dict[str, str]]]) -> list[dict]:
    rows = []
    for rec in dataset.records:
        feature_path, coords_path = dataset.paths_for(rec)
        patch = patch_size_level0(coords_path)
        ann = load_slide_annotations(rec.annotation_dir)
        scales = []
        for box in ann.boxes.tolist():
            scales.append(max(box[2] - box[0], box[3] - box[1]) / max(patch, 1.0))
        medium_count = sum(1 for scale in scales if 1.5 < scale <= 3.0)
        diagnosed = root_cause_by_slide.get(rec.slide_id, [])
        low_iou_count = sum(1 for row in diagnosed if float(row.get('oracle_best_iou') or 'nan') < 0.5)
        diagnosed_medium_count = sum(1 for row in diagnosed if row.get('size_group') == 'medium_relative_to_patch')
        hard = int(medium_count > 0 or low_iou_count > 0 or diagnosed_medium_count > 0)
        rows.append({
            'slide_id': rec.slide_id,
            'n_gt': len(ann.boxes),
            'medium_gt_count': medium_count,
            'diagnosed_low_iou_count': low_iou_count,
            'diagnosed_medium_count': diagnosed_medium_count,
            'hard_wsi': hard,
            'sampling_weight': 2.0 if hard else 1.0,
            'weight_source': 'medium_from_train_annotations_or_train_diagnostic_cache' if hard else 'ordinary',
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    seen = set()
    for row in rows:
        for k in row:
            if k not in seen:
                fields.append(k)
                seen.add(k)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def group_filter(group: str, boxes: torch.Tensor, labels: torch.Tensor, patch: float) -> torch.Tensor:
    if group == 'all':
        return torch.ones(len(boxes), dtype=torch.bool)
    if group == 'primary':
        return labels == 0
    if group == 'secondary':
        return labels == 1
    if group in {'small', 'medium', 'large'}:
        scale = torch.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) / max(patch, 1.0)
        if group == 'small':
            return scale <= 1.5
        if group == 'medium':
            return (scale > 1.5) & (scale <= 3.0)
        return scale > 3.0
    raise ValueError(group)


def evaluate_breakdowns(outputs: list[dict], threshold: float = 0.40) -> dict:
    result = {}
    for group in ('all', 'small', 'medium', 'large', 'primary', 'secondary'):
        totals = {'gt': 0, 'center_tp': 0, 'center_fp': 0, 'center_fn': 0, 'iou_tp': 0, 'iou_fp': 0, 'iou_fn': 0, 'duplicates': 0, 'candidates': 0}
        n_wsi = 0
        for output in outputs:
            keep = output['scores'] >= threshold
            boxes = output['boxes'][keep]
            scores = output['scores'][keep]
            mask = group_filter(group, output['gt_boxes'], output['gt_labels'], float(output['patch_size_level0']))
            gt = output['gt_boxes'][mask]
            n_wsi += 1
            center_tp, center_fp, center_fn, duplicates = center_match_one_class(gt, boxes, scores, output['tolerance_px'])
            iou_tp, iou_fp, iou_fn, _ = _sorted_predictions(boxes, scores, gt, 0.50)
            totals['gt'] += len(gt)
            totals['center_tp'] += center_tp
            totals['center_fp'] += center_fp
            totals['center_fn'] += center_fn
            totals['iou_tp'] += iou_tp
            totals['iou_fp'] += iou_fp
            totals['iou_fn'] += iou_fn
            totals['duplicates'] += duplicates
            totals['candidates'] += len(boxes)
        result[group] = {
            'threshold': threshold,
            'n_wsi': n_wsi,
            'gt': totals['gt'],
            'center_recall': totals['center_tp'] / max(totals['gt'], 1),
            'iou50_recall': totals['iou_tp'] / max(totals['gt'], 1),
            'center_fp_per_wsi': totals['center_fp'] / max(n_wsi, 1),
            'candidates_per_wsi': totals['candidates'] / max(n_wsi, 1),
            'duplicates': totals['duplicates'],
        }
    return result


def validation_record(model, dataset, device, threshold: float) -> tuple[dict, list[dict]]:
    outputs = collect_outputs(model, dataset, device)
    metrics = evaluate_outputs(outputs)
    chosen = metrics['threshold_sweep'][str(threshold)]
    breakdowns = evaluate_breakdowns(outputs, threshold)
    summary = {
        'threshold': threshold,
        'ap_50': metrics['ap_50'],
        'ap_50_95': metrics['ap_50_95'],
        'center_recall': chosen['center_recall'],
        'iou50_recall': chosen['iou_recall'],
        'fp_per_wsi': chosen['fp_per_wsi'],
        'average_candidates_per_wsi': chosen['average_candidates_per_wsi'],
        'duplicate_candidates': chosen['duplicate_candidates'],
        'breakdowns': breakdowns,
        'note': 'fixed E11 post-processing evaluation; not raw oracle evaluation',
    }
    return summary, outputs


def selection_key(summary: dict) -> tuple[float, float, float, float]:
    b = summary['breakdowns']
    return (
        float(b['all']['center_recall']),
        float(b['medium']['center_recall']),
        float(b['all']['iou50_recall']),
        -float(summary['fp_per_wsi']),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--val-interval', type=int, default=2)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'checkpoints').mkdir(exist_ok=True)
    (run_dir / 'epoch_checkpoints').mkdir(exist_ok=True)
    (run_dir / 'logs').mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s', handlers=[logging.FileHandler(run_dir / 'logs/train.log'), logging.StreamHandler()])
    log = logging.getLogger('hard_tls_v1')
    seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    train_csv = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120/manifests/train.csv'
    val_csv = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120/manifests/val.csv'
    train_ds = build_dataset(train_csv, ROOT)
    val_ds = build_dataset(val_csv, ROOT)
    root_cause_by_slide: dict[str, list[dict[str, str]]] = {}
    if ROOT_CAUSE.is_file():
        with ROOT_CAUSE.open(newline='', encoding='utf-8-sig') as f:
            for row in csv.DictReader(f):
                if row.get('split') == 'train':
                    root_cause_by_slide.setdefault(row['slide_id'], []).append(row)
    hard_rows = slide_hard_stats(train_ds, root_cause_by_slide)
    write_csv(run_dir / 'hard_wsi_sampling.csv', hard_rows)
    weights = torch.tensor([float(row['sampling_weight']) for row in hard_rows], dtype=torch.float64)

    payload = torch.load(E11, map_location='cpu', weights_only=False)
    input_dim = int(payload['config'].get('input_dim', 1536))
    model = SingleClassTLSFCOS(input_dim).to(device)
    missing, unexpected = model.load_state_dict(payload['model'], strict=False)
    if missing or unexpected:
        raise RuntimeError(f'E11 load mismatch: missing={missing}, unexpected={unexpected}')

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.detector.head.regression_head.parameters():
        parameter.requires_grad = True
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any(not name.startswith('detector.head.regression_head.') for name, _ in trainable):
        raise RuntimeError('Unexpected trainable parameter scope')
    optimizer = torch.optim.AdamW([p for _, p in trainable], lr=args.lr, weight_decay=args.weight_decay)

    provenance = {
        'experiment': 'FCOS_Hard_TLS_Localization_V1',
        'checkpoint': str(E11),
        'checkpoint_epoch': payload.get('epoch'),
        'train_csv': str(train_csv), 'val_csv': str(val_csv),
        'train_wsi': len(train_ds), 'val_wsi': len(val_ds),
        'seed': args.seed, 'epochs': args.epochs, 'val_interval': args.val_interval,
        'optimizer': {'name': 'AdamW', 'lr': args.lr, 'weight_decay': args.weight_decay},
        'sampling': 'WSI weighted sampling with replacement; weight 2.0 if any medium GT or train diagnostic low-IoU GT, otherwise 1.0; fixed steps=len(train WSI)',
        'sampling_weight2_wsi': sum(row['hard_wsi'] for row in hard_rows),
        'sampling_weight1_wsi': sum(1 - row['hard_wsi'] for row in hard_rows),
        'feature_augmentation': 'none; skipped to avoid introducing coordinate errors in this single pilot',
        'frozen_scope': 'all parameters except detector.head.regression_head, which includes regression tower, bbox_reg, and shared bbox_ctrness',
        'trainable_parameters': [name for name, _ in trainable],
        'trainable_parameter_count': sum(p.numel() for _, p in trainable),
        'all_parameter_count': sum(p.numel() for p in model.parameters()),
        'postprocessing': {'threshold': 0.40, 'nms': 0.60, 'topk': 1000, 'detections_per_img': 100},
        'test_used': False,
        'source_checkpoint_sha256': sha256(E11),
        'root_cause_cache': str(ROOT_CAUSE),
    }
    (run_dir / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    (run_dir / 'run_status.json').write_text(json.dumps({'status': 'running', 'last_completed_epoch': 0, 'configured_epochs': args.epochs}, indent=2), encoding='utf-8')

    log.info('Loaded E11 epoch=%s; trainable=%d/%d parameters; hard_wsi=%d/%d; device=%s', payload.get('epoch'), provenance['trainable_parameter_count'], provenance['all_parameter_count'], provenance['sampling_weight2_wsi'], len(train_ds), device)
    model.eval()
    epoch0_summary, epoch0_outputs = validation_record(model, val_ds, device, 0.40)
    (run_dir / 'epoch0_evaluation_val.json').write_text(json.dumps(epoch0_summary, ensure_ascii=False, indent=2), encoding='utf-8')
    (run_dir / 'epoch0_predictions_val.json').write_text(json.dumps(jsonable_outputs(epoch0_outputs), ensure_ascii=False), encoding='utf-8')
    save_checkpoint(run_dir / 'checkpoints/epoch0.pt', model, optimizer, 0, provenance, args.seed, None, 'epoch0_baseline')
    save_checkpoint(run_dir / 'checkpoints/best.pt', model, optimizer, 0, provenance, args.seed, None, 'epoch0_best_baseline')
    (run_dir / 'best_evaluation_val.json').write_text(json.dumps(epoch0_summary, ensure_ascii=False, indent=2), encoding='utf-8')

    history = [{'epoch': 0, 'validation': epoch0_summary, 'selection_key': selection_key(epoch0_summary)}]
    best_key = selection_key(epoch0_summary)
    best_epoch = 0
    validation_since_improvement = 0
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        model.train()
        generator = torch.Generator(device='cpu').manual_seed(args.seed + epoch)
        order = torch.multinomial(weights / weights.sum(), len(train_ds), replacement=True, generator=generator).tolist()
        totals = {'classification': 0.0, 'bbox_regression': 0.0, 'bbox_ctrness': 0.0}
        train_total = 0.0
        grad_norms = []
        for index in order:
            sample = merged_sample(train_ds[index])
            patch_data = sample['patch_data']
            spec = make_grid_spec(patch_data.coords, patch_data.patch_size_level0, patch_data.level_dim)
            optimizer.zero_grad(set_to_none=True)
            losses = model(patch_data.features.to(device), patch_data.coords.to(device), spec, sample['boxes'], sample['labels'])
            total = sum(losses.values())
            if not torch.isfinite(total):
                raise RuntimeError(f'nonfinite loss epoch={epoch} slide={sample["record"].slide_id}: {losses}')
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 5.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f'nonfinite gradient epoch={epoch} slide={sample["record"].slide_id}')
            optimizer.step()
            train_total += float(total.detach())
            grad_norms.append(float(grad_norm.detach()))
            for name in totals:
                if name in losses:
                    totals[name] += float(losses[name].detach())
            del patch_data, losses, total
        row = {
            'epoch': epoch,
            'train_loss': train_total / max(len(order), 1),
            'train_components': {name: value / max(len(order), 1) for name, value in totals.items()},
            'grad_mean': float(np.mean(grad_norms)), 'grad_max': float(np.max(grad_norms)),
            'seconds': time.time() - started,
            'sampled_hard_wsi_fraction': float(np.mean([hard_rows[i]['hard_wsi'] for i in order])),
        }
        if epoch % args.val_interval == 0 or epoch == args.epochs:
            model.eval()
            val_summary, val_outputs = validation_record(model, val_ds, device, 0.40)
            row['validation'] = val_summary
            current_key = selection_key(val_summary)
            row['selection_key'] = current_key
            if current_key > best_key:
                best_key = current_key
                best_epoch = epoch
                validation_since_improvement = 0
                save_checkpoint(run_dir / 'checkpoints/best.pt', model, optimizer, epoch, provenance, args.seed, float(current_key[0]), 'best_so_far')
                (run_dir / 'best_evaluation_val.json').write_text(json.dumps(val_summary, ensure_ascii=False, indent=2), encoding='utf-8')
                (run_dir / 'best_predictions_val.json').write_text(json.dumps(jsonable_outputs(val_outputs), ensure_ascii=False), encoding='utf-8')
                log.info('new best epoch=%d key=%s', epoch, current_key)
            else:
                validation_since_improvement += 1
        history.append(row)
        save_checkpoint(run_dir / 'checkpoints/last.pt', model, optimizer, epoch, provenance, args.seed, float(best_key[0]), 'running')
        save_checkpoint(run_dir / 'epoch_checkpoints' / f'epoch_{epoch:02d}.pt', model, optimizer, epoch, provenance, args.seed, float(best_key[0]), 'epoch_snapshot')
        (run_dir / 'history.json').write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')
        (run_dir / 'run_status.json').write_text(json.dumps({'status': 'running', 'last_completed_epoch': epoch, 'configured_epochs': args.epochs, 'best_epoch': best_epoch, 'validation_since_improvement': validation_since_improvement}, indent=2), encoding='utf-8')
        log.info('epoch=%d | %s', epoch, json.dumps(row, ensure_ascii=False))
        if validation_since_improvement >= 3:
            log.info('early stopping after %d validation checks without improvement', validation_since_improvement)
            break

    (run_dir / 'run_status.json').write_text(json.dumps({'status': 'finished', 'exit_code': 0, 'last_completed_epoch': history[-1]['epoch'], 'configured_epochs': args.epochs, 'best_epoch': best_epoch, 'normal_finish_marker': 'FCOS_HARD_TLS_LOCALIZATION_V1_FINISHED'}, indent=2), encoding='utf-8')
    log.info('FCOS_HARD_TLS_LOCALIZATION_V1_FINISHED best_epoch=%d', best_epoch)


if __name__ == '__main__':
    main()
