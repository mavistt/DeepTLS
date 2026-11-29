from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import batched_nms


ROOT = Path('/data2/lyt/TLS_Detection_Starter')
WORKTREE = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-head-diagnosis-20261129'
OUT = WORKTREE / 'fcos_mainline/reports/diagnostics/fcos_head_diagnosis_20261129'
CHECKPOINT = ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/run_20ep/epoch_checkpoints/epoch_11.pt'
TRAIN_MANIFEST = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120/manifests/train.csv'
VAL_MANIFEST = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120/manifests/val.csv'
FEATURE_ROOT = ROOT / 'outputs/prepath/full/features/pt_files/h-optimus-1'
COORD_ROOT = ROOT / 'outputs/prepath/full/coords/patches'
AUDIT_DIR = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120/single_class/run_40ep/candidate_capacity_audit_v5'
RAW_DIR = ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/raw_score_diag_e11'
SEED = 42
NMS_IOU = 0.60
EVAL_THRESHOLD = 0.20
HEAD_BUDGETS = (100, 200, 500, 1000)

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121'))
sys.path.insert(0, str(AUDIT_DIR))

import single_class_early_training as train_mod  # noqa: E402
import e36_candidate_capacity_audit as audit  # noqa: E402
from tlsdet.model import make_grid_spec  # noqa: E402
from mapping_consolidation import boxes_level0_to_grid  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key); fields.append(key)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def resolve_path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def choose_train_rows(rows: list[dict[str, str]], n: int = 10) -> list[dict[str, str]]:
    enriched = []
    for r in rows:
        total = int(r.get('n_total') or r.get('Total_TLS_Count') or 0)
        enriched.append((total, r))
    enriched.sort(key=lambda x: x[0])
    if not enriched:
        return []
    idxs = np.linspace(0, len(enriched) - 1, min(n, len(enriched))).round().astype(int)
    out = []; seen = set()
    for i in idxs:
        r = enriched[int(i)][1]
        if r['slide_id'] not in seen:
            seen.add(r['slide_id']); out.append(r)
    return out


def cls_name(class_id: int) -> str:
    return 'Primary' if int(class_id) == 0 else 'Secondary'


def size_group(box: list[float], patch: float) -> str:
    scale = max(box[2] - box[0], box[3] - box[1]) / max(patch, 1.0)
    if scale <= 1.5:
        return 'small_relative_to_patch'
    if scale <= 3.0:
        return 'medium_relative_to_patch'
    return 'large_relative_to_patch'


def density_groups(gt_counts: list[int]) -> tuple[float, float]:
    return tuple(float(x) for x in np.quantile(np.asarray(gt_counts, dtype=float), [1 / 3, 2 / 3]))


def density_group(n: int, cuts: tuple[float, float]) -> str:
    return 'low' if n <= cuts[0] else ('medium' if n <= cuts[1] else 'high')


def assignment_for_slide(raw: dict, boxes_level0: list[list[float]], valid_mask: torch.Tensor, stride: float, device: torch.device) -> tuple[torch.Tensor, list[dict]]:
    anchors = raw['anchors'][0][0]
    boxes = boxes_level0_to_grid(torch.tensor(boxes_level0, dtype=torch.float32, device=device), make_grid_spec(torch.tensor([[0, 0], [1, 1]]), stride, (int(raw['images'].image_sizes[0][1] * stride), int(raw['images'].image_sizes[0][0] * stride)))) if boxes_level0 else torch.zeros((0, 4), dtype=torch.float32, device=device)
    # The helper above only needs the actual stride and image size; construct
    # the same grid-coordinate boxes directly to avoid any coordinate ambiguity.
    if boxes_level0:
        boxes = torch.tensor(boxes_level0, dtype=torch.float32, device=device) / float(stride)
    if not len(boxes):
        return torch.full((len(anchors),), -1, dtype=torch.long, device=device), []
    gt_centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    anchor_centers = (anchors[:, :2] + anchors[:, 2:]) / 2
    anchor_sizes = anchors[:, 2] - anchors[:, 0]
    pairwise_match = (anchor_centers[:, None, :] - gt_centers[None, :, :]).abs().amax(dim=2) < anchor_sizes[:, None]
    x, y = anchor_centers.unsqueeze(dim=2).unbind(dim=1)
    x0, y0, x1, y1 = boxes.unsqueeze(dim=0).unbind(dim=2)
    pairwise_dist = torch.stack([x - x0, y - y0, x1 - x, y1 - y], dim=2)
    pairwise_match &= pairwise_dist.min(dim=2).values > 0
    max_dist = pairwise_dist.max(dim=2).values
    pairwise_match &= max_dist > 0
    gt_areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    pairwise_resolved = pairwise_match.to(torch.float32) * (1e8 - gt_areas[None, :])
    min_values, matched = pairwise_resolved.max(dim=1)
    matched[min_values < 1e-5] = -1
    valid = valid_mask.to(device=device, dtype=torch.bool).reshape(-1)
    stats = []
    for gt_id in range(len(boxes)):
        official = matched == gt_id
        stats.append({'official_positive_count': int(official.sum()),
                      'valid_positive_count': int((official & valid).sum()),
                      'empty_positive_count': int((official & ~valid).sum()),
                      'official_no_positive': int(not bool(official.any()))})
    return matched, stats


def centerness_targets(anchors: torch.Tensor, boxes: torch.Tensor, matched: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(len(anchors), dtype=torch.float32, device=anchors.device)
    pos = matched >= 0
    if not bool(pos.any()):
        return out
    gt = boxes[matched[pos]]
    ac = (anchors[pos, :2] + anchors[pos, 2:]) / 2
    lr = torch.stack([ac[:, 0] - gt[:, 0], gt[:, 2] - ac[:, 0]], dim=1)
    tb = torch.stack([ac[:, 1] - gt[:, 1], gt[:, 3] - ac[:, 1]], dim=1)
    out[pos] = torch.sqrt((lr.min(1).values / lr.max(1).values.clamp_min(1e-12)) * (tb.min(1).values / tb.max(1).values.clamp_min(1e-12)))
    return out


def score_vectors(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cls = raw['cls_probs']; ctr = raw['ctr_probs']
    return {'F0_joint': torch.sqrt(cls * ctr), 'F1_cls': cls, 'F2_cls075_ctr025': cls.pow(0.75) * ctr.pow(0.25)}


def postprocess(raw: dict, scores: torch.Tensor, internal: float, topk: int, nms_iou: float, cap: int) -> dict[str, object]:
    ids_by_level = []
    score_count = 0; topk_truncated = False
    for start, end in raw['level_bounds']:
        level_scores = scores[start:end]
        ids = torch.arange(start, end, device=scores.device)[level_scores > internal]
        score_count += int(len(ids))
        if len(ids) > topk:
            topk_truncated = True
            ids = ids[torch.topk(scores[ids], k=topk, largest=True, sorted=True).indices]
        ids_by_level.append(ids)
    topk_ids = torch.cat(ids_by_level) if ids_by_level else torch.zeros((0,), dtype=torch.long, device=scores.device)
    if len(topk_ids):
        labels = torch.zeros(len(topk_ids), dtype=torch.long, device=scores.device)
        keep = batched_nms(raw['boxes'][topk_ids], scores[topk_ids], labels, nms_iou)
        nms_ids = topk_ids[keep]
    else:
        nms_ids = topk_ids
    final_ids = nms_ids[:cap]
    return {'score_count': score_count, 'topk_ids': topk_ids, 'nms_ids': nms_ids, 'final_ids': final_ids,
            'topk_truncated': int(topk_truncated), 'cap_truncated': int(len(nms_ids) > cap)}


def prediction_rows(raw: dict, ids: torch.Tensor, scores: torch.Tensor) -> list[dict]:
    out = []
    for rank, idx in enumerate(ids.detach().cpu().tolist(), 1):
        box = raw['boxes'][idx].detach().cpu().tolist(); center = raw['centers'][idx].detach().cpu().tolist()
        out.append({'pred_id': rank - 1, 'raw_id': int(idx), 'box': box, 'center': center,
                    'score': float(scores[idx]), 'classification_prob': float(raw['cls_probs'][idx]),
                    'centerness_prob': float(raw['ctr_probs'][idx]), 'joint_score': float(raw['scores'][idx])})
    return out


def greedy_iou(gt: list[dict], preds: list[dict], threshold: float, iou_threshold: float) -> tuple[int, int, int, int]:
    selected = sorted([p for p in preds if p['score'] >= threshold], key=lambda p: -p['score'])
    used: set[int] = set(); tp = fp = dup = 0
    for p in selected:
        vals = [audit.bbox_iou(p['box'], g['bbox']) for g in gt]
        if not vals:
            fp += 1; continue
        avail = [(v, i) for i, v in enumerate(vals) if i not in used]
        best_avail = max(avail, default=(0.0, -1))
        if best_avail[0] >= iou_threshold:
            used.add(best_avail[1]); tp += 1
        else:
            dup += int(max(vals) >= iou_threshold); fp += 1
    return tp, fp, len(gt) - len(used), dup


def evaluate(gt: list[dict], preds: list[dict], threshold: float, patch: float) -> dict:
    poly = audit.polygon_match(gt, preds, threshold)
    selected = [p for p in preds if p['score'] >= threshold]
    p_tp = sum(poly['pred_status'].get(p['pred_id'], {}).get('status') == 'TP' for p in selected)
    p_fp = len(selected) - p_tp
    i50 = greedy_iou(gt, preds, threshold, 0.50); i75 = greedy_iou(gt, preds, threshold, 0.75)
    return {'gt_total': len(gt), 'candidate_count': len(selected),
            'polygon_tp': p_tp, 'polygon_fp': p_fp, 'polygon_fn': len(gt) - p_tp,
            'polygon_recall': p_tp / max(len(gt), 1),
            'iou50_tp': i50[0], 'iou50_fp': i50[1], 'iou50_fn': i50[2], 'iou50_recall': i50[0] / max(len(gt), 1),
            'iou75_tp': i75[0], 'iou75_fp': i75[1], 'iou75_fn': i75[2], 'iou75_recall': i75[0] / max(len(gt), 1),
            'duplicate_fp': i50[3], 'center_hit_recall': p_tp / max(len(gt), 1)}


def candidate_head_info(raw: dict, scores: dict[str, torch.Tensor], gt: dict, ids: np.ndarray, prefix: str) -> dict:
    if len(ids) == 0:
        return {f'{prefix}_{k}': None for k in ('candidate_id', 'cls_prob', 'ctr_prob', 'joint_score', 'score', 'iou', 'center_distance_px', 'center_hit', 'width_ratio', 'height_ratio', 'area_coverage')}
    idx = int(ids[np.argmax(scores[prefix.replace('best_', '')][ids].detach().cpu().numpy())]) if prefix.startswith('best_') else int(ids[0])
    box = raw['boxes'][idx].detach().cpu().tolist(); center = raw['centers'][idx].detach().cpu().tolist(); gtbox = gt['bbox']
    return {f'{prefix}_candidate_id': idx, f'{prefix}_cls_prob': float(raw['cls_probs'][idx]), f'{prefix}_ctr_prob': float(raw['ctr_probs'][idx]),
            f'{prefix}_joint_score': float(raw['scores'][idx]), f'{prefix}_score': float(scores[prefix.replace('best_', '')][idx]),
            f'{prefix}_iou': audit.bbox_iou(box, gtbox), f'{prefix}_center_distance_px': float(math.hypot(center[0] - gt['center'][0], center[1] - gt['center'][1])),
            f'{prefix}_center_hit': int(audit.point_in_polygon(tuple(center), gt['points'])),
            f'{prefix}_width_ratio': (box[2] - box[0]) / max(gtbox[2] - gtbox[0], 1e-6),
            f'{prefix}_height_ratio': (box[3] - box[1]) / max(gtbox[3] - gtbox[1], 1e-6),
            f'{prefix}_area_coverage': min(1.0, max(0.0, (min(box[2], gtbox[2]) - max(box[0], gtbox[0])) * (min(box[3], gtbox[3]) - max(box[1], gtbox[1])) / max((gtbox[2] - gtbox[0]) * (gtbox[3] - gtbox[1]), 1e-6)))}


def safe_background_ids(raw: dict, gt: list[dict], patch: float, valid: torch.Tensor, max_n: int = 5000) -> np.ndarray:
    centers = raw['centers'].detach().cpu().numpy(); valid_np = valid.detach().cpu().numpy().astype(bool)
    # A conservative expanded-bbox exclusion is sufficient for reliable
    # background sampling and avoids a Python loop over every grid anchor.
    safe = valid_np.copy()
    for g in gt:
        x0, y0, x1, y1 = g['bbox']
        near = ((centers[:, 0] >= x0 - patch) & (centers[:, 0] <= x1 + patch) &
                (centers[:, 1] >= y0 - patch) & (centers[:, 1] <= y1 + patch))
        safe &= ~near
    keep = np.flatnonzero(safe)
    if len(keep) > max_n:
        rng = np.random.default_rng(SEED + len(gt)); keep = rng.choice(keep, size=max_n, replace=False)
    return keep.astype(np.int64)


def corr(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return float(np.corrcoef(np.asarray(a), np.asarray(b))[0, 1])


def main() -> None:
    random.seed(SEED); np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    train_rows = read_rows(TRAIN_MANIFEST); val_rows = read_rows(VAL_MANIFEST)
    selected_train = choose_train_rows(train_rows, 10)
    run_rows = [('train', r) for r in selected_train] + [('val', r) for r in val_rows]
    val_gt_counts = [int(r.get('n_total') or 0) for r in val_rows]; density_cut = density_groups(val_gt_counts)
    ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = train_mod.SingleClassTLSFCOS(input_dim=int(ckpt['config'].get('input_dim', 1536))).to(device)
    model.load_state_dict(ckpt['model']); model.eval()
    per_gt: list[dict] = []; reg_rows: list[dict] = []; candidate_rows: list[dict] = []
    cls_samples: dict[str, list[float]] = defaultdict(list); cls_labels: dict[str, list[int]] = defaultdict(list)
    ctr_pred_all: dict[str, list[float]] = defaultdict(list); ctr_target_all: dict[str, list[float]] = defaultdict(list)
    ctr_high_cls_low: Counter[str] = Counter(); slide_summaries: list[dict] = []
    ablation_rows: list[dict] = []; post_rows: list[dict] = []
    post_configs = [
        ('F0_joint_thr020_topk1000_nms060_cap100', 'F0_joint', 0.20, 1000, 0.60, 100),
        ('F1_cls_thr020_topk1000_nms060_cap100', 'F1_cls', 0.20, 1000, 0.60, 100),
        ('F2_weighted_thr020_topk1000_nms060_cap100', 'F2_cls075_ctr025', 0.20, 1000, 0.60, 100),
        ('F0_joint_thr010_topk1000_nms060_cap100', 'F0_joint', 0.10, 1000, 0.60, 100),
        ('F1_cls_thr010_topk1000_nms060_cap100', 'F1_cls', 0.10, 1000, 0.60, 100),
        ('F2_weighted_thr010_topk1000_nms060_cap100', 'F2_cls075_ctr025', 0.10, 1000, 0.60, 100),
        ('F0_joint_thr020_topk1000_nms060_cap200', 'F0_joint', 0.20, 1000, 0.60, 200),
        ('F1_cls_thr020_topk1000_nms060_cap200', 'F1_cls', 0.20, 1000, 0.60, 200),
        ('F2_weighted_thr020_topk1000_nms060_cap200', 'F2_cls075_ctr025', 0.20, 1000, 0.60, 200),
        ('F0_joint_thr020_topk3000_nms060_cap100', 'F0_joint', 0.20, 3000, 0.60, 100),
    ]
    started = time.time()
    for index, (split, row) in enumerate(run_rows):
        slide_id = row['slide_id']; ann_path = resolve_path(row['annotation_dir'])
        ds = train_mod.build_dataset(VAL_MANIFEST if split == 'val' else TRAIN_MANIFEST, ROOT)
        sample = next(ds[i] for i, rec in enumerate(ds.records) if rec.slide_id == slide_id)
        rec = sample['record']; pd = sample['patch_data']; gt = [dict(x) for x in audit.parse_polygons(ann_path)]
        for g in gt:
            g['size_group'] = size_group(g['bbox'], float(pd.patch_size_level0)); g['class_name_short'] = cls_name(g['class_id'])
        spec = make_grid_spec(pd.coords, pd.patch_size_level0, pd.level_dim)
        image, valid = model._grid_image_and_valid(pd.features.to(device), pd.coords.to(device), spec)
        raw = audit.get_heads(model, image)
        raw_pack, _ = audit.decode_raw_and_variants(raw, float(spec.stride), [{'name': 'formal', 'internal_score_threshold': 0.0, 'topk': 1000, 'cap': 100}])
        scores = score_vectors(raw_pack)
        matched, assign = assignment_for_slide(raw, [g['bbox'] for g in gt], valid, float(pd.patch_size_level0), device)
        anchors = raw['anchors'][0][0]; ctr_targets = centerness_targets(anchors, torch.tensor([g['bbox'] for g in gt], dtype=torch.float32, device=device) / float(pd.patch_size_level0), matched)
        cls_logits = raw['outputs']['cls_logits'][0][0].reshape(-1)
        ctr_logits = raw['outputs']['bbox_ctrness'][0][0].reshape(-1)
        cls_probs = torch.sigmoid(cls_logits); ctr_probs = torch.sigmoid(ctr_logits)
        valid_np = valid.detach().cpu().numpy().astype(bool)
        pos_mask = (matched >= 0) & valid
        pos_ids = torch.nonzero(pos_mask, as_tuple=False).reshape(-1).detach().cpu().numpy()
        bg_ids = safe_background_ids(raw_pack, gt, float(pd.patch_size_level0), valid)
        cls_samples[split].extend(cls_probs[bg_ids].detach().cpu().tolist()); cls_labels[split].extend([0] * len(bg_ids))
        cls_samples[split].extend(cls_probs[pos_ids].detach().cpu().tolist()); cls_labels[split].extend([1] * len(pos_ids))
        ctr_pred_all[split].extend(ctr_probs[pos_ids].detach().cpu().tolist()); ctr_target_all[split].extend(ctr_targets[pos_ids].detach().cpu().tolist())
        ctr_high_cls_low[split] += int(((cls_probs[pos_mask] > 0.5) & (ctr_probs[pos_mask] < 0.2)).sum().item())
        slide_summaries.append({'split': split, 'slide_id': slide_id, 'gt_total': len(gt), 'grid_height': spec.height, 'grid_width': spec.width,
                                'valid_feature_cells': int(valid.sum()), 'raw_candidate_count': int(raw_pack['raw_count']),
                                'safe_background_sample_count': len(bg_ids), 'official_positive_count': int((matched >= 0).sum()),
                                'valid_positive_count': int(pos_mask.sum()), 'ctr_positive_mae': float(torch.abs(ctr_probs[pos_mask] - ctr_targets[pos_mask]).mean()) if bool(pos_mask.any()) else None})
        centers_np = raw_pack['centers'].detach().cpu().numpy()
        for gid, g in enumerate(gt):
            raw_ids = np.flatnonzero(audit.points_in_polygon_mask(centers_np, g['points']))
            off_ids = np.flatnonzero((matched.detach().cpu().numpy() == gid) & valid_np)
            row_out = {'split': split, 'slide_id': slide_id, 'gt_id': gid, 'gt_class': g['class_name_short'],
                       'size_group': g['size_group'], 'density_group': density_group(len(gt), density_cut) if split == 'val' else 'representative_train',
                       'gt_area': g['area'], 'gt_width': g['bbox'][2] - g['bbox'][0], 'gt_height': g['bbox'][3] - g['bbox'][1],
                       'patch_size_level0': float(pd.patch_size_level0), 'raw_inside_count': int(len(raw_ids)),
                       **assign[gid], 'valid_feature_support': int(assign[gid]['valid_positive_count'] > 0),
                       'centerness_target_mean': float(ctr_targets[off_ids].mean()) if len(off_ids) else None,
                       'centerness_pred_mean': float(ctr_probs[off_ids].mean()) if len(off_ids) else None,
                       'centerness_mae': float(torch.abs(ctr_probs[off_ids] - ctr_targets[off_ids]).mean()) if len(off_ids) else None,
                       'official_cls_prob_mean': float(cls_probs[off_ids].mean()) if len(off_ids) else None,
                       'official_cls_prob_max': float(cls_probs[off_ids].max()) if len(off_ids) else None}
            for sname, sval in scores.items():
                best = raw_ids[np.argmax(sval[raw_ids].detach().cpu().numpy())] if len(raw_ids) else None
                if best is None:
                    row_out[f'{sname}_best_raw_id'] = None; row_out[f'{sname}_best_score'] = None; row_out[f'{sname}_best_cls_prob'] = None; row_out[f'{sname}_best_ctr_prob'] = None; row_out[f'{sname}_best_iou'] = None; row_out[f'{sname}_best_center_hit'] = None; row_out[f'{sname}_best_center_distance_px'] = None
                else:
                    box = raw_pack['boxes'][best].detach().cpu().tolist(); center = raw_pack['centers'][best].detach().cpu().tolist()
                    row_out.update({f'{sname}_best_raw_id': int(best), f'{sname}_best_score': float(sval[best]), f'{sname}_best_cls_prob': float(raw_pack['cls_probs'][best]), f'{sname}_best_ctr_prob': float(raw_pack['ctr_probs'][best]), f'{sname}_best_iou': audit.bbox_iou(box, g['bbox']), f'{sname}_best_center_hit': int(audit.point_in_polygon(tuple(center), g['points'])), f'{sname}_best_center_distance_px': float(math.hypot(center[0] - g['center'][0], center[1] - g['center'][1])), f'{sname}_best_width_ratio': (box[2] - box[0]) / max(g['bbox'][2] - g['bbox'][0], 1e-6), f'{sname}_best_height_ratio': (box[3] - box[1]) / max(g['bbox'][3] - g['bbox'][1], 1e-6)})
            best_iou = max((audit.bbox_iou(raw_pack['boxes'][i].detach().cpu().tolist(), g['bbox']) for i in raw_ids), default=0.0)
            best_iou_id = max(raw_ids.tolist(), key=lambda i: audit.bbox_iou(raw_pack['boxes'][i].detach().cpu().tolist(), g['bbox']), default=None)
            if best_iou_id is None:
                error_type = 'no_raw_candidate_inside_polygon'
            else:
                b = raw_pack['boxes'][best_iou_id].detach().cpu().tolist(); center = raw_pack['centers'][best_iou_id].detach().cpu().tolist()
                wr = (b[2] - b[0]) / max(g['bbox'][2] - g['bbox'][0], 1e-6); hr = (b[3] - b[1]) / max(g['bbox'][3] - g['bbox'][1], 1e-6)
                dist = math.hypot(center[0] - g['center'][0], center[1] - g['center'][1])
                if best_iou >= 0.5 and wr > 1.5 and hr > 1.5: error_type = 'box_too_large'
                elif best_iou >= 0.5 and wr < 0.67 and hr < 0.67: error_type = 'box_too_small'
                elif best_iou < 0.5 and dist > 2.0 * float(pd.patch_size_level0): error_type = 'center_offset'
                elif best_iou < 0.5: error_type = 'low_iou_or_shape'
                else: error_type = 'good_raw_localization'
            reg_rows.append({'split': split, 'slide_id': slide_id, 'gt_id': gid, 'gt_class': g['class_name_short'], 'size_group': g['size_group'], 'best_raw_iou': best_iou, 'best_iou50': int(best_iou >= 0.5), 'best_iou75': int(best_iou >= 0.75), 'error_type': error_type, 'raw_inside_count': len(raw_ids), 'official_valid_positive_count': len(off_ids)})
            per_gt.append(row_out)
        # NMS-free ranking ablation on Validation only.
        if split == 'val':
            for sname, sval in scores.items():
                order = torch.argsort(sval, descending=True)
                for budget in HEAD_BUDGETS:
                    ids = order[:budget]; preds = prediction_rows(raw_pack, ids, sval); metrics = evaluate(gt, preds, -1.0, float(pd.patch_size_level0))
                    small_gt = [g for g in gt if g['size_group'] == 'small_relative_to_patch']; small_preds = preds
                    sm = evaluate(small_gt, small_preds, -1.0, float(pd.patch_size_level0)) if small_gt else {'polygon_recall': None, 'iou50_recall': None}
                    ablation_rows.append({'slide_id': slide_id, 'score_variant': sname, 'budget': budget, 'nms_applied': 0, **metrics, 'small_gt_total': len(small_gt), 'small_polygon_recall': sm['polygon_recall'], 'small_iou50_recall': sm['iou50_recall']})
        for config_name, sname, threshold, topk, nms_iou, cap in post_configs:
            if split != 'val':
                continue
            data = postprocess(raw_pack, scores[sname], 0.0, topk, nms_iou, cap)
            preds = prediction_rows(raw_pack, data['final_ids'], scores[sname]); metrics = evaluate(gt, preds, threshold, float(pd.patch_size_level0))
            post_rows.append({'slide_id': slide_id, 'config': config_name, 'score_variant': sname, 'threshold': threshold, 'topk': topk, 'nms_iou': nms_iou, 'cap': cap, 'topk_truncated': data['topk_truncated'], 'cap_truncated': data['cap_truncated'], 'nms_count': len(data['nms_ids']), **metrics})
        if index % 5 == 0:
            print(f'progress {index + 1}/{len(run_rows)} split={split} slide={slide_id} elapsed={time.time() - started:.1f}s', flush=True)
        del raw, raw_pack, image
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    write_rows(OUT / 'per_gt_head_diagnosis.csv', per_gt)
    write_rows(OUT / 'regression_error_analysis.csv', reg_rows)
    write_rows(OUT / 'centerness_ablation.csv', ablation_rows)
    write_rows(OUT / 'postprocessing_comparison.csv', post_rows)
    write_rows(OUT / 'per_slide_head_summary.csv', slide_summaries)
    # Candidate-level head records are compact: one row per GT-local best raw
    # candidate for each score variant, preserving a shared raw candidate ID.
    candidate_rows = []
    for r in per_gt:
        for sname in ('F0_joint', 'F1_cls', 'F2_cls075_ctr025'):
            candidate_rows.append({'split': r['split'], 'slide_id': r['slide_id'], 'gt_id': r['gt_id'], 'score_variant': sname, 'raw_candidate_id': r[f'{sname}_best_raw_id'], 'classification_prob': r[f'{sname}_best_cls_prob'], 'centerness_prob': r[f'{sname}_best_ctr_prob'], 'joint_score': r[f'{sname}_best_score'], 'box_iou': r[f'{sname}_best_iou'], 'center_hit': r[f'{sname}_best_center_hit'], 'center_distance_px': r[f'{sname}_best_center_distance_px']})
    write_rows(OUT / 'per_candidate_head_diagnosis.csv', candidate_rows)
    # Aggregate head diagnostics and classification metrics.
    from sklearn.metrics import average_precision_score, roc_auc_score
    head_rows = []
    for split in ('train', 'val'):
        y = np.asarray(cls_labels[split]); x = np.asarray(cls_samples[split])
        if len(np.unique(y)) > 1:
            order = np.argsort(-x); fp = np.cumsum(1 - y[order]); tp = np.cumsum(y[order]);
            recall05 = float(tp[np.flatnonzero(fp <= 0.05 * max((y == 0).sum(), 1))[-1]] / max((y == 1).sum(), 1)) if np.any(fp <= 0.05 * max((y == 0).sum(), 1)) else 0.0
            recall10 = float(tp[np.flatnonzero(fp <= 0.10 * max((y == 0).sum(), 1))[-1]] / max((y == 1).sum(), 1)) if np.any(fp <= 0.10 * max((y == 0).sum(), 1)) else 0.0
            head_rows.append({'head': 'classification', 'split': split, 'n': len(y), 'positive_n': int(y.sum()), 'negative_n': int((y == 0).sum()), 'auroc': float(roc_auc_score(y, x)), 'auprc': float(average_precision_score(y, x)), 'recall_at_fpr_005': recall05, 'recall_at_fpr_010': recall10, 'ctr_high_cls_low_count': ctr_high_cls_low[split]})
        head_rows.append({'head': 'centerness', 'split': split, 'n_positive': len(ctr_pred_all[split]), 'pred_target_mae': float(np.mean(np.abs(np.asarray(ctr_pred_all[split]) - np.asarray(ctr_target_all[split])))) if ctr_pred_all[split] else None, 'pred_target_corr': corr(ctr_pred_all[split], ctr_target_all[split])})
    # Aggregate ablation and postprocessing tables.
    ablation_summary = []
    for (sname, budget), rows in defaultdict(list).items():
        pass
    for key in sorted({(r['score_variant'], r['budget']) for r in ablation_rows}):
        rows = [r for r in ablation_rows if (r['score_variant'], r['budget']) == key]
        ablation_summary.append({'score_variant': key[0], 'budget': key[1], 'n_wsi': len(rows), 'gt_total': sum(r['gt_total'] for r in rows), 'polygon_recall': sum(r['polygon_tp'] for r in rows) / max(sum(r['gt_total'] for r in rows), 1), 'iou50_recall': sum(r['iou50_tp'] for r in rows) / max(sum(r['gt_total'] for r in rows), 1), 'iou75_recall': sum(r['iou75_tp'] for r in rows) / max(sum(r['gt_total'] for r in rows), 1), 'mean_candidates_per_wsi': float(np.mean([r['candidate_count'] for r in rows]))})
    write_rows(OUT / 'centerness_ablation_summary.csv', ablation_summary)
    post_summary = []
    for config in sorted({r['config'] for r in post_rows}):
        rows = [r for r in post_rows if r['config'] == config]; gt_total = sum(r['gt_total'] for r in rows)
        post_summary.append({'config': config, 'score_variant': rows[0]['score_variant'], 'threshold': rows[0]['threshold'], 'topk': rows[0]['topk'], 'nms_iou': rows[0]['nms_iou'], 'cap': rows[0]['cap'], 'n_wsi': len(rows), 'gt_total': gt_total, 'polygon_recall': sum(r['polygon_tp'] for r in rows) / max(gt_total, 1), 'iou50_recall': sum(r['iou50_tp'] for r in rows) / max(gt_total, 1), 'iou75_recall': sum(r['iou75_tp'] for r in rows) / max(gt_total, 1), 'mean_candidates_per_wsi': float(np.mean([r['candidate_count'] for r in rows])), 'fp_per_wsi': sum(r['polygon_fp'] for r in rows) / max(len(rows), 1), 'duplicate_fp_total': sum(r['duplicate_fp'] for r in rows), 'slides_topk_truncated': sum(r['topk_truncated'] for r in rows), 'slides_cap_truncated': sum(r['cap_truncated'] for r in rows)})
    write_rows(OUT / 'postprocessing_summary.csv', post_summary)
    best = max([r for r in post_summary if r['mean_candidates_per_wsi'] <= 100] or post_summary, key=lambda r: (r['polygon_recall'], r['iou50_recall'], -r['fp_per_wsi']))
    provenance = {'task': 'Frozen E11 FCOS Head Diagnosis and High-Recall Optimization', 'checkpoint': str(CHECKPOINT), 'checkpoint_sha256': sha256(CHECKPOINT), 'checkpoint_epoch': ckpt.get('epoch'), 'device': str(device), 'torch': str(torch.__version__), 'split': 'Split V2; representative Train 10 WSI and full Val 57 WSI; Test unused', 'train_slides': [r['slide_id'] for r in selected_train], 'val_wsi': len(val_rows), 'raw_forward_count': len(run_rows), 'post_configs': post_configs, 'head_budgets': list(HEAD_BUDGETS), 'nms_iou_baseline': NMS_IOU, 'external_eval_threshold': EVAL_THRESHOLD, 'best_low_budget_config': best['config'], 'training_started': False, 'feature_extraction_started': False, 'abmil_modified': False}
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    lines = ['# FCOS Head Diagnosis & High-Recall Optimization', '', '## Scope', '', '- Frozen Single FCOS E11; no FCOS training, no Feature extraction, no Test use, and no ABMIL modification.', f'- One shared Forward per WSI: representative Train={len(selected_train)} WSI and full Validation={len(val_rows)} WSI.', '', '## Head diagnosis', '']
    for r in head_rows:
        lines.append(f"- {r['head']} / {r['split']}: {json.dumps(r, ensure_ascii=False)}")
    lines += ['', '## Interpretation', '', '- Classification, Regression and Centerness are measured from the same raw decoded candidates; raw local presence is not treated as successful detection.', '- `centerness_ablation_summary.csv` is NMS-free ranking evidence at fixed candidate budgets.', '- `postprocessing_summary.csv` compares only a small targeted set of score/threshold/cap/top-k configurations; it is not a Cartesian sweep.', '', '## Selected low-cost configuration', '', f"- Best configuration under the <=100 mean candidate/WSI guardrail: `{best['config']}`.", f"- Polygon Recall={best['polygon_recall']:.4f}, IoU50 Recall={best['iou50_recall']:.4f}, IoU75 Recall={best['iou75_recall']:.4f}, candidates/WSI={best['mean_candidates_per_wsi']:.2f}, FP/WSI={best['fp_per_wsi']:.2f}.", '', '## Recommendation', '', '- Do not retrain FCOS yet if a ranking/post-processing configuration improves recall at a controlled candidate budget.', '- If all score variants remain weak before NMS, the next intervention should be one targeted FCOS pilot selected from the dominant head failure; do not launch multiple configurations.', '- Keep 20x Feature, Projection and Scatter Mean frozen unless the head diagnosis shows a specific spatial-support failure.', '', '## Files', '']
    for name in ('head_diagnosis_report.md', 'final_recommendation.md'):
        text = '\n'.join(lines) + '\n'
        if name == 'final_recommendation.md':
            text = '\n'.join(['# Final Recommendation', '', f"The best tested low-cost configuration is `{best['config']}`.", '', f"It achieved Polygon Recall {best['polygon_recall']:.4f}, IoU50 Recall {best['iou50_recall']:.4f}, with {best['mean_candidates_per_wsi']:.2f} candidates/WSI and {best['fp_per_wsi']:.2f} Polygon FP/WSI.", '', 'No FCOS training was started. Preserve the frozen E11 checkpoint and use this offline result to decide whether a single targeted pilot is justified.', '', 'See `head_diagnosis_report.md`, `per_gt_head_diagnosis.csv`, `centerness_ablation_summary.csv` and `postprocessing_summary.csv`.']) + '\n'
        (OUT / name).write_text(text, encoding='utf-8')
    print(json.dumps({'status': 'completed', 'out': str(OUT), 'forward_wsi': len(run_rows), 'gt_rows': len(per_gt), 'post_rows': len(post_rows), 'best_config': best['config']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
