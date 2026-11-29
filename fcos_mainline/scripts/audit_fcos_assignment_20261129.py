from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torchvision.models.detection._utils import BoxLinearCoder
from torchvision.ops import generalized_box_iou_loss, sigmoid_focal_loss

ROOT = Path('/data2/lyt/TLS_Detection_Starter')
MAINLINE = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-head-diagnosis-20261129/fcos_mainline'
E11 = ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/run_20ep/epoch_checkpoints/epoch_11.pt'
OUT_DEFAULT = MAINLINE / 'reports/experiments/Center_Rescue_Head_Hard_Positive_Pilot_20261129'

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/scale_conditioned_candidate_20261120'))

from single_class_early_training import SingleClassTLSFCOS, build_dataset, merged_sample  # noqa: E402
from tlsdet.model import make_grid_spec  # noqa: E402
from mapping_consolidation import boxes_level0_to_grid  # noqa: E402


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def assignment(boxes: torch.Tensor, anchors: torch.Tensor, n_per_level: list[int], radius: float):
    """Reproduce torchvision FCOS 0.18 matching and expose each gate."""
    if boxes.numel() == 0:
        empty = torch.full((len(anchors),), -1, dtype=torch.long, device=anchors.device)
        return empty, {}
    gt_centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    anchor_centers = (anchors[:, :2] + anchors[:, 2:]) / 2
    anchor_sizes = anchors[:, 2] - anchors[:, 0]
    center_gate = (anchor_centers[:, None, :] - gt_centers[None, :, :]).abs().amax(dim=2) < radius * anchor_sizes[:, None]
    x, y = anchor_centers.unsqueeze(dim=2).unbind(dim=1)
    x0, y0, x1, y1 = boxes.unsqueeze(dim=0).unbind(dim=2)
    distances = torch.stack([x - x0, y - y0, x1 - x, y1 - y], dim=2)
    inside_gate = distances.min(dim=2).values > 0
    lower = anchor_sizes * 4
    lower[:n_per_level[0]] = 0
    upper = anchor_sizes * 8
    upper[-n_per_level[-1]:] = float('inf')
    max_dist = distances.max(dim=2).values
    size_gate = (max_dist > lower[:, None]) & (max_dist < upper[:, None])
    candidate = center_gate & inside_gate & size_gate
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    resolved = candidate.to(torch.float32) * (1e8 - areas[None, :])
    values, matched = resolved.max(dim=1)
    matched[values < 1e-5] = -1
    return matched, {
        'center_gate': center_gate,
        'inside_gate': inside_gate,
        'size_gate': size_gate,
        'candidate': candidate,
        'conflict': candidate.sum(dim=1) > 1,
    }


def flatten_head(value: torch.Tensor, channels: int) -> torch.Tensor:
    if value.ndim == 4:
        return value[0].permute(1, 2, 0).reshape(-1, channels)
    if value.ndim == 3:
        return value[0].reshape(-1, channels)
    raise RuntimeError(f'unexpected head tensor shape {tuple(value.shape)}')


def forward_raw(model, sample, device):
    pd = sample['patch_data']
    spec = make_grid_spec(pd.coords, pd.patch_size_level0, pd.level_dim)
    features = pd.features.to(device)
    coords = pd.coords.to(device)
    image, valid = model._grid_image_and_valid(features, coords, spec)
    images, _ = model.detector.transform([image])
    feature_maps = model.detector.backbone(images.tensors)
    fmap_list = list(feature_maps.values())
    outputs = model.detector.head(fmap_list)
    anchors = model.detector.anchor_generator(images, fmap_list)[0]
    cls = flatten_head(outputs['cls_logits'], 1).reshape(-1)
    reg = flatten_head(outputs['bbox_regression'], 4)
    ctr = flatten_head(outputs['bbox_ctrness'], 1).reshape(-1)
    if len(anchors) != len(valid) or len(anchors) != len(cls):
        raise RuntimeError(f'shape mismatch anchors={len(anchors)} valid={len(valid)} cls={len(cls)}')
    return spec, valid.reshape(-1).bool(), anchors, cls, reg, ctr


def loss_rows(sample, spec, valid, anchors, cls, reg, ctr, matched, device):
    boxes = boxes_level0_to_grid(sample['boxes'].to(device), spec)
    if len(boxes) == 0:
        return []
    safe = matched.clamp_min(0)
    target_boxes = boxes[safe]
    pred_boxes = model_box_decode(reg, anchors)
    encoded = BoxLinearCoder().encode(anchors, target_boxes)
    lr = encoded[:, [0, 2]]
    tb = encoded[:, [1, 3]]
    ctr_target = torch.sqrt((lr.min(dim=-1).values / lr.max(dim=-1).values) * (tb.min(dim=-1).values / tb.max(dim=-1).values))
    cls_pos = sigmoid_focal_loss(cls, torch.ones_like(cls), reduction='none')
    reg_loss = generalized_box_iou_loss(pred_boxes, target_boxes, reduction='none')
    ctr_loss = torch.nn.functional.binary_cross_entropy_with_logits(ctr, ctr_target, reduction='none')
    rows = []
    for i in range(len(boxes)):
        mask = (matched == i) & valid
        n = int(mask.sum())
        if n:
            rows.append({'classification_positive_loss_sum': float(cls_pos[mask].sum().item()),
                         'classification_positive_loss_mean': float(cls_pos[mask].mean().item()),
                         'bbox_regression_loss_sum': float(reg_loss[mask].sum().item()),
                         'bbox_regression_loss_mean': float(reg_loss[mask].mean().item()),
                         'bbox_ctrness_loss_sum': float(ctr_loss[mask].sum().item()),
                         'bbox_ctrness_loss_mean': float(ctr_loss[mask].mean().item())})
        else:
            rows.append({'classification_positive_loss_sum': 0.0, 'classification_positive_loss_mean': 0.0,
                         'bbox_regression_loss_sum': 0.0, 'bbox_regression_loss_mean': 0.0,
                         'bbox_ctrness_loss_sum': 0.0, 'bbox_ctrness_loss_mean': 0.0})
    return rows


def model_box_decode(reg, anchors):
    # torchvision FCOS uses BoxLinearCoder with normalize_by_size=False.
    return BoxLinearCoder().decode(reg.unsqueeze(0), anchors.unsqueeze(0))[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:2')
    ap.add_argument('--max-train', type=int, default=0)
    ap.add_argument('--output-dir', default=str(OUT_DEFAULT))
    args = ap.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != 'cuda' or torch.cuda.is_available() else 'cpu')
    dataset = build_dataset(ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120/manifests/train.csv', ROOT)
    if args.max_train > 0:
        dataset.records = dataset.records[:args.max_train]
    payload = torch.load(E11, map_location='cpu', weights_only=False)
    model = SingleClassTLSFCOS(int(payload.get('config', {}).get('input_dim', 1536))).to(device)
    missing, unexpected = model.load_state_dict(payload['model'], strict=False)
    if missing or unexpected:
        raise RuntimeError(f'checkpoint mismatch missing={missing} unexpected={unexpected}')
    model.eval()
    gt_rows: list[dict] = []
    loss_rows_all: list[dict] = []
    aggregate = Counter()
    size_stats: defaultdict[str, Counter] = defaultdict(Counter)
    for index in range(len(dataset)):
        # Keep original Primary/Secondary labels for the audit. E11 merges
        # them only when constructing the single-class training target.
        sample = dataset[index]
        rec = sample['record']; pd = sample['patch_data']
        with torch.inference_mode():
            spec, valid, anchors, cls, reg, ctr = forward_raw(model, sample, device)
            boxes = boxes_level0_to_grid(sample['boxes'].to(device), spec)
            matched, gates = assignment(boxes, anchors, [len(anchors)], model.detector.center_sampling_radius)
            per_loss = loss_rows(sample, spec, valid, anchors, cls, reg, ctr, matched, device)
        centers = pd.coords.float() + pd.patch_size_level0 / 2.0
        for gt_id, (box, label) in enumerate(zip(sample['boxes'], sample['labels'])):
            b = boxes[gt_id]
            official = matched == gt_id
            candidate = gates['candidate'][:, gt_id]
            valid_positive = official & valid
            support_patches = ((centers[:, 0] > box[0]) & (centers[:, 0] < box[2]) & (centers[:, 1] > box[1]) & (centers[:, 1] < box[3])).sum()
            w, h = float(box[2] - box[0]), float(box[3] - box[1])
            scale = max(w, h)
            size = 'small_relative_to_patch' if scale <= 1.5 else ('medium_relative_to_patch' if scale <= 3.0 else 'large_relative_to_patch')
            row = {'slide_id': rec.slide_id, 'gt_id': gt_id, 'class_id': int(label), 'size_group': size,
                   'width_cells': w, 'height_cells': h, 'area_cells': w * h,
                   'patch_center_support_count': int(support_patches), 'valid_feature_cells_total': int(valid.sum()),
                   'official_positive_count': int(official.sum()), 'valid_feature_positive_count': int(valid_positive.sum()),
                   'empty_positive_count': int((official & ~valid).sum()), 'candidate_assignment_count': int(candidate.sum()),
                   'center_sampling_pass_count': int(gates['center_gate'][:, gt_id].sum()),
                   'inside_box_pass_count': int(gates['inside_gate'][:, gt_id].sum()),
                   'size_range_pass_count': int(gates['size_gate'][:, gt_id].sum()),
                   'conflict_candidate_cell_count': int((gates['conflict'] & candidate).sum()),
                   'assigned_level_count': 1 if official.any() else 0,
                   'assignment_status': 'valid_positive' if valid_positive.any() else ('empty_positive_only' if official.any() else ('no_official_positive' if not candidate.any() else 'candidate_lost_to_conflict'))}
            gt_rows.append(row)
            aggregate['gt_total'] += 1; aggregate['official_positive_total'] += int(official.sum()); aggregate['valid_positive_total'] += int(valid_positive.sum())
            aggregate['empty_positive_gt'] += int(not valid_positive.any() and official.any())
            aggregate['no_official_positive_gt'] += int(not official.any())
            size_stats[size]['n'] += 1; size_stats[size]['valid_positive_zero'] += int(not valid_positive.any())
            if gt_id < len(per_loss):
                loss_rows_all.append({'slide_id': rec.slide_id, 'gt_id': gt_id, 'class_id': int(label), 'size_group': size, **per_loss[gt_id], 'valid_positive_count': int(valid_positive.sum())})
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        if (index + 1) % 10 == 0:
            print(json.dumps({'processed': index + 1, 'total': len(dataset)}), flush=True)
    write_csv(out / 'per_gt_positive_support.csv', gt_rows)
    write_csv(out / 'loss_distribution.csv', loss_rows_all)
    summary = {'scope': 'train_split', 'n_wsi': len(dataset), 'n_gt': len(gt_rows), 'aggregate': dict(aggregate),
               'size_stats': {k: dict(v) for k, v in size_stats.items()}, 'checkpoint': str(E11),
               'checkpoint_epoch': int(payload.get('epoch', 11)), 'runtime_torch': torch.__version__,
               'runtime_torchvision': __import__('torchvision').__version__, 'assignment_radius': float(model.detector.center_sampling_radius),
               'assignment_implementation': 'SupportAwareMaskedFCOS.compute_loss / torchvision FCOS matching logic; train audit reimplemented gates exactly'}
    (out / 'assignment_audit_runtime.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    audit_rows = []
    for size, values in sorted(size_stats.items()):
        audit_rows.append({'scope': 'size', 'group': size, 'n_gt': values['n'], 'zero_valid_positive_gt': values['valid_positive_zero'],
                           'zero_valid_positive_rate': values['valid_positive_zero'] / max(values['n'], 1)})
    audit_rows.append({'scope': 'overall', 'group': 'all', 'n_gt': len(gt_rows), 'zero_valid_positive_gt': sum(int(r['valid_feature_positive_count'] == 0) for r in gt_rows),
                       'zero_valid_positive_rate': sum(int(r['valid_feature_positive_count'] == 0) for r in gt_rows) / max(len(gt_rows), 1),
                       'official_positive_total': sum(int(r['official_positive_count']) for r in gt_rows),
                       'valid_positive_total': sum(int(r['valid_feature_positive_count']) for r in gt_rows)})
    write_csv(out / 'positive_assignment_audit.csv', audit_rows)
    report = ['# FCOS Positive Assignment Audit', '', '- Scope: full Train Split V2; Validation GT was not used.', '- Model: historical E11 SingleClassTLSFCOS checkpoint; assignment gates reproduced from SupportAwareMaskedFCOS / torchvision FCOS.', f'- Runtime: torch {torch.__version__}, torchvision {__import__("torchvision").__version__}; checkpoint provenance records torch 2.3.0 / torchvision 0.18.0.', '', '## Summary', '', f'- Train WSI: {len(dataset)}', f'- Train GT: {len(gt_rows)}', f'- GT with zero valid official positives: {sum(int(r["valid_feature_positive_count"] == 0) for r in gt_rows)}', f'- GT with zero official positives: {sum(int(r["official_positive_count"] == 0) for r in gt_rows)}', f'- Official positives: {sum(int(r["official_positive_count"]) for r in gt_rows)}', f'- Valid positives after support mask: {sum(int(r["valid_feature_positive_count"]) for r in gt_rows)}', '', '## Interpretation rule', '', '- `no_official_positive` indicates a target-assignment issue under the historical FCOS gates.', '- `empty_positive_only` indicates official assignment exists but all assigned cells are unobserved Feature cells and are removed by the support-aware loss mask.', '- These are assignment/support diagnostics, not evidence that a different assigner will improve recall without a controlled experiment.', '']
    (out / 'assignment_audit_report.md').write_text('\n'.join(report), encoding='utf-8')
    print(json.dumps({'status': 'finished', 'output': str(out), 'n_gt': len(gt_rows), 'aggregate': dict(aggregate)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
