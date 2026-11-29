from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import median

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import nms


ROOT = Path('/data2/lyt/TLS_Detection_Starter')
MAINLINE = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-head-diagnosis-20261129/fcos_mainline'
E11 = ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/run_20ep/epoch_checkpoints/epoch_11.pt'
EPOCH6 = ROOT / 'experiments/fcos_adapter_repair_v1/FCOS_Hard_TLS_Localization_V1_20261129/checkpoints/last.pt'
ABMIL = ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/abmil_optimization_20261128_v3/stage2_bag_augmentation/checkpoints/best.pt'
V2 = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120'
TRAIN_CSV = V2 / 'manifests/train.csv'
VAL_CSV = V2 / 'manifests/val.csv'
OUT_DEFAULT = ROOT / 'experiments/fcos_adapter_repair_v1/center_based_candidate_pilot_20261129'
REPORT_DEFAULT = MAINLINE / 'reports/experiments/Center_Based_Candidate_Pilot_20261129'

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/scale_conditioned_candidate_20261120'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/scripts'))

from single_class_early_training import SingleClassTLSFCOS, build_dataset, merged_sample  # noqa: E402
from tlsdet.feature_io import load_patch_data  # noqa: E402
from tlsdet.model import TLSCandidateMIL, make_grid_spec  # noqa: E402
from build_mil_dataset_e11 import NEIGHBOR_EXPANSION, FALLBACK_PATCHES  # noqa: E402


THRESHOLDS = (0.05, 0.10, 0.20, 0.30, 0.40)
MAX_CANDIDATES = 100
NMS_IOU = 0.60
TOPK = 1000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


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
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def parse_polygons(annotation_dir: Path) -> list[dict]:
    out: list[dict] = []
    for name, class_id in (('Primary TLS', 1), ('Secondary TLS', 2)):
        path = annotation_dir / f'{name}.xml'
        if not path.is_file():
            continue
        for bnd in ET.parse(path).findall('.//bndbox'):
            points = []
            for point in bnd.findall('./point'):
                try:
                    x = float(point.findtext('x'))
                    y = float(point.findtext('y'))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(x) and math.isfinite(y):
                    points.append((x, y))
            if len(points) < 3:
                continue
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            box = [min(xs), min(ys), max(xs), max(ys)]
            out.append({
                'gt_id': len(out),
                'class_id': class_id,
                'points': points,
                'box': box,
                'center': [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0],
                'area': max(0.0, (box[2] - box[0]) * (box[3] - box[1])),
            })
    return out


def patch_size_level0(coords_path: Path) -> float:
    with h5py.File(coords_path, 'r') as h:
        ds = h['coords']
        patch = float(ds.attrs.get('patch_size', 256))
        downsample = float(np.asarray(ds.attrs.get('downsample', (1.0, 1.0))).reshape(-1)[0])
    return patch * downsample


def train_geometry_stats() -> dict:
    from tlsdet.dataset import read_manifest
    records = read_manifest(TRAIN_CSV, ROOT)
    dims: list[float] = []
    patches: list[float] = []
    neighbor_distances: list[float] = []
    for rec in records:
        coords_path = ROOT / 'outputs/prepath/full/coords/patches' / f'{rec.slide_id}.h5'
        patch = patch_size_level0(coords_path)
        patches.append(patch)
        gt = parse_polygons(rec.annotation_dir)
        centers = []
        for g in gt:
            dims.append(max(g['box'][2] - g['box'][0], g['box'][3] - g['box'][1]))
            centers.append(g['center'])
        for i, center in enumerate(centers):
            if len(centers) > 1:
                dist = min(math.dist(center, other) for j, other in enumerate(centers) if j != i)
                neighbor_distances.append(dist)
    representative_dim = float(median(dims)) if dims else 1024.0
    representative_patch = float(median(patches)) if patches else 1024.0
    roi_side = max(representative_dim, representative_patch)
    dedup_distance = max(0.75 * representative_dim, 0.75 * representative_patch)
    return {
        'n_train_wsi': len(records),
        'n_train_gt': len(dims),
        'tls_max_dim_median_level0': representative_dim,
        'tls_max_dim_p75_level0': float(np.percentile(dims, 75)) if dims else 1024.0,
        'patch_size_median_level0': representative_patch,
        'patch_sizes_level0': sorted(set(patches)),
        'nearest_gt_center_median_level0': float(median(neighbor_distances)) if neighbor_distances else None,
        'center_roi_side_level0': roi_side,
        'center_roi_half_size_level0': roi_side / 2.0,
        'center_peak_dedup_distance_level0': dedup_distance,
        'formula': 'ROI side=max(train median TLS max dimension, median patch size); dedup distance=max(0.75*median TLS max dimension, 0.75*median patch size)',
        'mpp_available': False,
        'scale_note': 'Level-0 coordinates and per-WSI patch_size_level0 are retained; no MPP field was available in the reused coordinate metadata.',
    }


def load_fcos(checkpoint: Path, device: torch.device) -> tuple[SingleClassTLSFCOS, dict]:
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = SingleClassTLSFCOS(int(payload.get('config', {}).get('input_dim', 1536))).to(device)
    missing, unexpected = model.load_state_dict(payload['model'], strict=False)
    if missing or unexpected:
        raise RuntimeError(f'{checkpoint}: state mismatch missing={missing} unexpected={unexpected}')
    model.eval()
    return model, payload


@torch.inference_mode()
def raw_forward(model: SingleClassTLSFCOS, sample: dict, device: torch.device) -> dict:
    patch_data = sample['patch_data']
    spec = make_grid_spec(patch_data.coords, patch_data.patch_size_level0, patch_data.level_dim)
    features = patch_data.features.to(device)
    coords = patch_data.coords.to(device)
    image, valid = model._grid_image_and_valid(features, coords, spec)
    images, _ = model.detector.transform([image])
    feature_maps = model.detector.backbone(images.tensors)
    feature_maps_list = list(feature_maps.values())
    head_outputs = model.detector.head(feature_maps_list)
    anchors = model.detector.anchor_generator(images, feature_maps_list)[0]
    def flatten_head(value: torch.Tensor, channels: int) -> torch.Tensor:
        if value.ndim == 4:
            return value[0].permute(1, 2, 0).reshape(-1, channels)
        if value.ndim == 3:
            return value[0].reshape(-1, channels)
        raise RuntimeError(f'unexpected FCOS head tensor shape: {tuple(value.shape)}')
    cls = flatten_head(head_outputs['cls_logits'], 1).reshape(-1)
    ctr = flatten_head(head_outputs['bbox_ctrness'], 1).reshape(-1)
    reg = flatten_head(head_outputs['bbox_regression'], 4)
    if len(anchors) != len(cls) or valid.numel() != len(cls):
        raise RuntimeError(f'raw shape mismatch anchors={len(anchors)} cls={len(cls)} valid={valid.numel()}')
    cls_prob = cls.sigmoid().float()
    ctr_prob = ctr.sigmoid().float()
    joint = torch.sqrt((cls_prob * ctr_prob).clamp_min(0.0)).float()
    boxes = model.detector.head.box_coder.decode(reg, anchors).float() * float(spec.stride)
    max_x = float(spec.width * spec.stride)
    max_y = float(spec.height * spec.stride)
    boxes[:, 0::2].clamp_(0.0, max_x)
    boxes[:, 1::2].clamp_(0.0, max_y)
    centers = ((anchors[:, :2] + anchors[:, 2:]) / 2.0 * float(spec.stride)).float()
    height, width = int(spec.height), int(spec.width)
    flat = torch.arange(height * width, device=device)
    return {
        'boxes': boxes.cpu(),
        'centers': centers.cpu(),
        'cls_prob': cls_prob.cpu(),
        'ctr_prob': ctr_prob.cpu(),
        'joint': joint.cpu(),
        'valid': valid.cpu(),
        'grid_y': (flat // width).cpu(),
        'grid_x': (flat % width).cpu(),
        'grid_height': height,
        'grid_width': width,
        'stride_level0': float(spec.stride),
        'patch_size_level0': float(patch_data.patch_size_level0),
        'feature_rows': int(len(patch_data.coords)),
    }


def save_raw_npz(path: Path, raw: dict) -> None:
    np.savez_compressed(
        path,
        boxes=raw['boxes'].numpy().astype(np.float32),
        centers=raw['centers'].numpy().astype(np.float32),
        cls_prob=raw['cls_prob'].numpy().astype(np.float32),
        ctr_prob=raw['ctr_prob'].numpy().astype(np.float32),
        joint=raw['joint'].numpy().astype(np.float32),
        valid=raw['valid'].numpy().astype(np.uint8),
        grid_y=raw['grid_y'].numpy().astype(np.int32),
        grid_x=raw['grid_x'].numpy().astype(np.int32),
    )


def iou_one(box: list[float] | np.ndarray, gt: list[float] | np.ndarray) -> float:
    x0 = max(float(box[0]), float(gt[0])); y0 = max(float(box[1]), float(gt[1]))
    x1 = min(float(box[2]), float(gt[2])); y1 = min(float(box[3]), float(gt[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    aa = max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))
    bb = max(0.0, float(gt[2]) - float(gt[0])) * max(0.0, float(gt[3]) - float(gt[1]))
    return inter / max(aa + bb - inter, 1e-12)


def rect_intersection_ratio(box: list[float], gt: list[float]) -> float:
    x0 = max(box[0], gt[0]); y0 = max(box[1], gt[1])
    x1 = min(box[2], gt[2]); y1 = min(box[3], gt[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = max(0.0, gt[2] - gt[0]) * max(0.0, gt[3] - gt[1])
    return inter / max(area, 1e-12)


def candidate_center(candidate: dict) -> list[float]:
    return [float(x) for x in candidate['center']]


def make_ab_candidates(raw: dict, threshold: float) -> list[dict]:
    keep = raw['joint'] >= threshold
    ids = torch.where(keep)[0]
    if len(ids) > TOPK:
        order = torch.argsort(raw['joint'][ids], descending=True)[:TOPK]
        ids = ids[order]
    if len(ids):
        selected = nms(raw['boxes'][ids], raw['joint'][ids], NMS_IOU)
        ids = ids[selected[:MAX_CANDIDATES]]
    rows = []
    for rank, idx in enumerate(ids.tolist(), 1):
        box = raw['boxes'][idx].tolist()
        rows.append({
            'candidate_id': int(rank - 1), 'raw_id': int(idx),
            'score': float(raw['joint'][idx]), 'cls_prob': float(raw['cls_prob'][idx]),
            'ctr_prob': float(raw['ctr_prob'][idx]), 'center': [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0],
            'roi_box': box, 'source': 'regression_box', 'threshold': float(threshold),
        })
    return rows


def make_center_candidates(raw: dict, threshold: float, dedup_distance: float, roi_half: float) -> list[dict]:
    h, w = raw['grid_height'], raw['grid_width']
    score_map = torch.full((h * w,), -1.0, dtype=torch.float32)
    score_map[raw['valid']] = raw['joint'][raw['valid']]
    score_map = score_map.reshape(1, 1, h, w)
    local_max = score_map >= F.max_pool2d(score_map, kernel_size=3, stride=1, padding=1)
    mask = raw['valid'].reshape(h, w) & (raw['joint'].reshape(h, w) >= threshold) & local_max[0, 0]
    ids = torch.where(mask.reshape(-1))[0]
    order = sorted(ids.tolist(), key=lambda idx: (-float(raw['joint'][idx]), int(idx)))
    selected: list[int] = []
    for idx in order:
        center = raw['centers'][idx]
        if all(float(torch.linalg.vector_norm(center - raw['centers'][j])) >= dedup_distance for j in selected):
            selected.append(int(idx))
        if len(selected) >= MAX_CANDIDATES:
            break
    rows = []
    for rank, idx in enumerate(selected, 1):
        center = raw['centers'][idx].tolist()
        box = [center[0] - roi_half, center[1] - roi_half, center[0] + roi_half, center[1] + roi_half]
        rows.append({
            'candidate_id': int(rank - 1), 'raw_id': int(idx),
            'score': float(raw['joint'][idx]), 'cls_prob': float(raw['cls_prob'][idx]),
            'ctr_prob': float(raw['ctr_prob'][idx]), 'center': center,
            'roi_box': box, 'source': 'center_response_roi', 'threshold': float(threshold),
        })
    return rows


def match_candidates(gt: list[dict], candidates: list[dict], tolerance: float, iou_threshold: float = 0.50) -> tuple[dict, dict]:
    ordered = sorted(candidates, key=lambda x: (-float(x['score']), int(x['candidate_id'])))
    used: set[int] = set()
    tp = fp = duplicates = 0
    matched: dict[int, dict] = {}
    for cand in ordered:
        c = candidate_center(cand)
        distances = [math.dist(c, g['center']) for g in gt]
        available = [(d, i) for i, d in enumerate(distances) if i not in used]
        if available:
            d, best = min(available)
        else:
            d, best = (float('inf'), -1)
        if best >= 0 and d <= tolerance:
            used.add(best); tp += 1
            matched[best] = {'candidate': cand, 'distance': d, 'iou': iou_one(cand['roi_box'], gt[best]['box'])}
        else:
            if distances and min(distances) <= tolerance:
                duplicates += 1
            fp += 1
    by_gt = {i: matched.get(i) for i in range(len(gt))}
    iou_used: set[int] = set()
    iou_tp = iou_fp = iou_dup = 0
    for cand in ordered:
        vals = [(iou_one(cand['roi_box'], g['box']), i) for i, g in enumerate(gt) if i not in iou_used]
        best_iou, best_i = max(vals, default=(0.0, -1))
        if best_i >= 0 and best_iou >= iou_threshold:
            iou_used.add(best_i); iou_tp += 1
        else:
            all_iou = max((iou_one(cand['roi_box'], g['box']) for g in gt), default=0.0)
            if all_iou >= iou_threshold:
                iou_dup += 1
            iou_fp += 1
    return {
        'tp': tp, 'fp': fp, 'fn': len(gt) - tp, 'duplicates': duplicates,
        'iou_tp': iou_tp, 'iou_fp': iou_fp, 'iou_fn': len(gt) - iou_tp, 'iou_duplicates': iou_dup,
        'matched': by_gt,
    }, {'matched_gt_ids': sorted(used)}


def raw_oracle_rows(raw: dict, gt: list[dict], patch_size: float, model_name: str, slide_id: str, support_counts: list[int]) -> list[dict]:
    boxes = raw['boxes'].numpy(); centers = raw['centers'].numpy()
    rows = []
    for g, support in zip(gt, support_counts):
        distances = np.sqrt(((centers - np.asarray(g['center'])) ** 2).sum(axis=1))
        ious = np.asarray([iou_one(box, g['box']) for box in boxes])
        rows.append({
            'model': model_name, 'slide_id': slide_id, 'gt_id': g['gt_id'], 'gt_class': g['class_id'],
            'size_group': size_group(g, patch_size), 'patch_size_level0': patch_size,
            'patch_center_support_count': support, 'reliable_support': int(support > 0),
            'raw_cells': len(boxes), 'raw_valid_cells': int(raw['valid'].sum()),
            'oracle_center_hit': int(float(distances.min(initial=float('inf'))) <= 2.0 * patch_size),
            'oracle_iou50': int(float(ious.max(initial=0.0)) >= 0.50),
            'oracle_iou75': int(float(ious.max(initial=0.0)) >= 0.75),
            'best_center_distance_px': float(distances.min(initial=float('inf'))),
            'best_iou': float(ious.max(initial=0.0)),
            'best_raw_id_by_iou': int(ious.argmax()) if len(ious) else -1,
        })
    return rows


def size_group(gt: dict, patch: float) -> str:
    scale = max(gt['box'][2] - gt['box'][0], gt['box'][3] - gt['box'][1]) / max(patch, 1.0)
    if scale <= 1.5:
        return 'small'
    if scale <= 3.0:
        return 'medium'
    return 'large'


def support_count(coords: torch.Tensor, patch: float, box: list[float]) -> int:
    centers = coords.to(torch.float32) + float(patch) / 2.0
    mask = (centers[:, 0] >= box[0]) & (centers[:, 0] <= box[2]) & (centers[:, 1] >= box[1]) & (centers[:, 1] <= box[3])
    return int(mask.sum())


def group_metrics(slide_results: list[dict], method: str, threshold: float) -> list[dict]:
    groups = ['all', 'small', 'medium', 'large', 'primary', 'secondary']
    rows = []
    for group in groups:
        gt_total = tp = fp = fn = dup = iou50 = iou75 = cand_total = merge = roi_full = target_patch = 0
        wsi = 0
        per_wsi_counts = []
        for slide in slide_results:
            candidates = slide['candidates'][method][str(threshold)]
            gt = [g for g in slide['gt'] if group == 'all' or (group == 'primary' and g['class_id'] == 1) or (group == 'secondary' and g['class_id'] == 2) or (group in {'small', 'medium', 'large'} and size_group(g, slide['patch_size']) == group)]
            result, _ = match_candidates(gt, candidates, slide['tolerance'])
            gt_total += len(gt); tp += result['tp']; fp += result['fp']; fn += result['fn']; dup += result['duplicates']; cand_total += len(candidates); wsi += 1
            iou50 += result['iou_tp']
            for i, g in enumerate(gt):
                m = result['matched'].get(i)
                if m:
                    if m['iou'] >= 0.50: roi_full += int(m['iou'] >= 0.50)
                    target_patch += int(slide['patch_center_counts'][g['gt_id']] > 0)
            for cand in candidates:
                in_roi = sum(1 for g in slide['gt'] if rect_intersection_ratio(cand['roi_box'], g['box']) > 0.0)
                merge += int(in_roi > 1)
        precision = tp / max(tp + fp, 1); recall = tp / max(gt_total, 1); f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        rows.append({
            'method': method, 'threshold': threshold, 'group': group, 'gt': gt_total, 'center_tp': tp, 'center_fp': fp, 'center_fn': fn,
            'center_recall': recall, 'precision': precision, 'f1': f1, 'fp_per_wsi': fp / max(wsi, 1),
            'candidate_per_wsi': cand_total / max(wsi, 1), 'duplicate_candidates': dup,
            'merge_candidate_count': merge, 'iou50_tp': iou50,
        })
    return rows


def per_gt_rows(slide_results: list[dict], threshold: float) -> list[dict]:
    rows = []
    for slide in slide_results:
        for method in ('A_E11_FCOS', 'B_Epoch6_FCOS', 'C_E11_Center'):
            candidates = slide['candidates'][method][str(threshold)]
            result, _ = match_candidates(slide['gt'], candidates, slide['tolerance'])
            for g in slide['gt']:
                m = result['matched'].get(g['gt_id'])
                nearby = [c for c in candidates if math.dist(candidate_center(c), g['center']) <= slide['tolerance']]
                best = min(nearby, key=lambda c: math.dist(candidate_center(c), g['center'])) if nearby else None
                best_score = max((float(c['score']) for c in nearby), default=0.0)
                merge_count = max((sum(rect_intersection_ratio(c['roi_box'], other['box']) > 0.0 for other in slide['gt']) for c in nearby), default=0)
                rows.append({
                    'slide_id': slide['slide_id'], 'gt_id': g['gt_id'], 'gt_class': g['class_id'], 'size_group': size_group(g, slide['patch_size']),
                    'method': method, 'threshold': threshold, 'patch_size_level0': slide['patch_size'],
                    'center_hit': int(m is not None), 'iou50_hit': int(m is not None and m['iou'] >= 0.50),
                    'best_nearby_score': best_score, 'best_center_distance_px': float(math.dist(candidate_center(best), g['center'])) if best else None,
                    'roi_gt_coverage': float(m['iou']) if m else 0.0,
                    'target_patch_count': int(slide['patch_center_counts'][g['gt_id']]),
                    'nearby_candidate_count': len(nearby), 'nearby_merge_max': merge_count,
                    'candidate_raw_id': int(best['raw_id']) if best else None,
                })
    return rows


def aggregate_raw(raw_rows: list[dict]) -> list[dict]:
    rows = []
    for model in ('E11', 'Epoch6'):
        subset = [r for r in raw_rows if r['model'] == model]
        for group in ('all', 'small', 'medium', 'large', 'primary', 'secondary', 'reliable_support'):
            vals = [r for r in subset if group == 'all' or (group in {'primary', 'secondary'} and r['gt_class'] == (1 if group == 'primary' else 2)) or (group in {'small', 'medium', 'large'} and r['size_group'] == group) or (group == 'reliable_support' and r['reliable_support'])]
            rows.append({
                'model': model, 'group': group, 'gt': len(vals),
                'raw_oracle_center_hit_recall': sum(r['oracle_center_hit'] for r in vals) / max(len(vals), 1),
                'raw_oracle_iou50_recall': sum(r['oracle_iou50'] for r in vals) / max(len(vals), 1),
                'raw_oracle_iou75_recall': sum(r['oracle_iou75'] for r in vals) / max(len(vals), 1),
                'mean_best_iou': sum(r['best_iou'] for r in vals) / max(len(vals), 1),
                'mean_best_center_distance_px': sum(r['best_center_distance_px'] for r in vals) / max(len(vals), 1),
            })
    return rows


def candidate_summary(rows: list[dict], method: str, threshold: float) -> dict:
    subset = [r for r in rows if r['method'] == method and float(r['threshold']) == float(threshold) and r['group'] == 'all']
    return subset[0] if subset else {}


def bag_indices(coords: torch.Tensor, patch_size: float, box: list[float]) -> tuple[list[int], bool]:
    centers = coords.to(torch.float32) + float(patch_size) / 2.0
    w = max(float(box[2] - box[0]), float(patch_size)); h = max(float(box[3] - box[1]), float(patch_size))
    expanded = [box[0] - NEIGHBOR_EXPANSION * w, box[1] - NEIGHBOR_EXPANSION * h, box[2] + NEIGHBOR_EXPANSION * w, box[3] + NEIGHBOR_EXPANSION * h]
    mask = (centers[:, 0] >= expanded[0]) & (centers[:, 0] <= expanded[2]) & (centers[:, 1] >= expanded[1]) & (centers[:, 1] <= expanded[3])
    ids = torch.where(mask)[0]
    fallback = False
    if len(ids) == 0:
        c = torch.tensor([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2,], dtype=torch.float32)
        ids = torch.argsort(((centers - c) ** 2).sum(dim=1))[:min(FALLBACK_PATCHES, len(centers))]
        fallback = True
    return ids.tolist(), fallback


@torch.inference_mode()
def run_abmil(slide_results: list[dict], dataset, device: torch.device, out_dir: Path) -> list[dict]:
    model = TLSCandidateMIL(input_dim=1536, hidden_dim=256, attention_dim=128, num_classes=3, dropout=0.10).to(device)
    payload = torch.load(ABMIL, map_location=device, weights_only=False)
    model.load_state_dict(payload['model'], strict=True)
    model.eval()
    bag_rows = []
    for i, slide in enumerate(slide_results):
        sample = dataset[i]
        pdata = sample['patch_data']
        features = pdata.features.float().contiguous()
        coords = pdata.coords
        for method in ('A_E11_FCOS', 'B_Epoch6_FCOS', 'C_E11_Center'):
            candidates = slide['candidates'][method][str(0.20)]
            bags = []
            for cand in candidates:
                ids, fallback = bag_indices(coords, slide['patch_size'], cand['roi_box'])
                bags.append(features[torch.tensor(ids, dtype=torch.long)].contiguous())
                bag_rows.append({'slide_id': slide['slide_id'], 'method': method, 'candidate_id': cand['candidate_id'], 'bag_size': len(ids), 'fallback_bag': int(fallback)})
            if bags:
                sizes = torch.tensor([len(b) for b in bags], dtype=torch.long, device=device)
                all_features = torch.cat(bags, 0).to(device)
                bag_ids = torch.repeat_interleave(torch.arange(len(bags), device=device), sizes)
                logits = model.forward_ragged(all_features, bag_ids, len(bags)).class_logits
                probs = logits.softmax(dim=1).cpu()
                for cand, prob in zip(candidates, probs):
                    cand['abmil_probs'] = [float(x) for x in prob]
                    cand['fg_score'] = float(prob[1:].max())
                    cand['predicted_class'] = int(prob[1:].argmax().item() + 1)
                    cand['legacy_joint_score'] = math.sqrt(max(float(cand['score']) * float(cand['fg_score']), 0.0))
            for cand in candidates:
                cand.setdefault('abmil_probs', [1.0, 0.0, 0.0])
                cand.setdefault('fg_score', 0.0)
                cand.setdefault('predicted_class', 0)
                cand.setdefault('legacy_joint_score', 0.0)
        if (i + 1) % 5 == 0:
            print(f'ABMIL {i + 1}/{len(slide_results)}', flush=True)
    write_csv(out_dir / 'abmil_bag_statistics.csv', bag_rows)
    return slide_results


def class_match(gt: list[dict], predictions: list[dict], tolerance: float) -> dict:
    used: set[int] = set(); tp = fp = 0; per = {1: [0, 0, 0], 2: [0, 0, 0]}
    ordered = sorted(predictions, key=lambda x: (-float(x['fusion_score']), int(x['candidate_id'])))
    for p in ordered:
        same = [(math.dist(candidate_center(p), g['center']), i) for i, g in enumerate(gt) if i not in used and g['class_id'] == int(p['predicted_class'])]
        if same and min(same)[0] <= tolerance:
            _, idx = min(same); used.add(idx); tp += 1; per[int(p['predicted_class'])][0] += 1
        else:
            fp += 1
            if int(p['predicted_class']) in per: per[int(p['predicted_class'])][1] += 1
    for i, g in enumerate(gt):
        if i not in used and g['class_id'] in per: per[g['class_id']][2] += 1
    return {'tp': tp, 'fp': fp, 'fn': len(gt) - len(used), 'per': per}


def abmil_system_rows(slide_results: list[dict]) -> list[dict]:
    rows = []
    schemes = [('abmil_fg', 0.30), ('abmil_fg', 0.50), ('abmil_fg', 0.70), ('legacy_joint', 0.20), ('legacy_joint', 0.30), ('legacy_joint', 0.40)]
    for method in ('A_E11_FCOS', 'B_Epoch6_FCOS', 'C_E11_Center'):
        for scheme, threshold in schemes:
            total = {'tp': 0, 'fp': 0, 'fn': 0}; per = {1: [0, 0, 0], 2: [0, 0, 0]}; count_errors = {1: [], 2: [], 'total': []}; predicted = 0; candidates = 0; wsi = 0
            candidate_truth = []
            for slide in slide_results:
                all_cands = slide['candidates'][method][str(0.20)]
                for cand in all_cands:
                    if scheme == 'abmil_fg':
                        cand['fusion_score'] = float(cand['fg_score'])
                    else:
                        cand['fusion_score'] = float(cand['legacy_joint_score'])
                selected = [c for c in all_cands if float(c['fusion_score']) >= threshold and int(c['predicted_class']) in (1, 2)]
                candidates += len(all_cands); predicted += len(selected); wsi += 1
                m = class_match(slide['gt'], selected, slide['tolerance'])
                total['tp'] += m['tp']; total['fp'] += m['fp']; total['fn'] += m['fn']
                for cid in (1, 2):
                    for j in range(3): per[cid][j] += m['per'][cid][j]
                gt_counts = {1: sum(g['class_id'] == 1 for g in slide['gt']), 2: sum(g['class_id'] == 2 for g in slide['gt'])}
                pred_counts = {1: sum(int(c['predicted_class']) == 1 for c in selected), 2: sum(int(c['predicted_class']) == 2 for c in selected)}
                count_errors[1].append(abs(pred_counts[1] - gt_counts[1])); count_errors[2].append(abs(pred_counts[2] - gt_counts[2])); count_errors['total'].append(abs(len(selected) - len(slide['gt'])))
                for cand in all_cands:
                    # Strict candidate-level label: polygon envelope containment is used; near-boundary candidates are excluded.
                    center = candidate_center(cand)
                    inside = [g for g in slide['gt'] if g['box'][0] <= center[0] <= g['box'][2] and g['box'][1] <= center[1] <= g['box'][3]]
                    if inside:
                        candidate_truth.append((1, float(cand['fg_score'])))
                    elif all(math.dist(center, g['center']) > slide['patch_size'] for g in slide['gt']):
                        candidate_truth.append((0, float(cand['fg_score'])))
            precision = total['tp'] / max(total['tp'] + total['fp'], 1); recall = total['tp'] / max(total['tp'] + total['fn'], 1); f1 = 2 * precision * recall / max(precision + recall, 1e-12)
            p1, r1, f1c = prf(*per[1]); p2, r2, f2c = prf(*per[2])
            rows.append({'scope': 'system', 'method': method, 'scheme': scheme, 'threshold': threshold, 'n_wsi': wsi, 'candidate_per_wsi': candidates / max(wsi, 1), 'predicted_per_wsi': predicted / max(wsi, 1), 'tp': total['tp'], 'fp': total['fp'], 'fn': total['fn'], 'precision': precision, 'recall': recall, 'f1': f1, 'primary_precision': p1, 'primary_recall': r1, 'primary_f1': f1c, 'secondary_precision': p2, 'secondary_recall': r2, 'secondary_f1': f2c, 'primary_count_mae': float(np.mean(count_errors[1])), 'secondary_count_mae': float(np.mean(count_errors[2])), 'total_count_mae': float(np.mean(count_errors['total'])), 'fp_per_wsi': total['fp'] / max(wsi, 1), 'abmil_checkpoint': str(ABMIL)})
            if candidate_truth:
                y = np.asarray([x[0] for x in candidate_truth]); s = np.asarray([x[1] for x in candidate_truth]); pred = (s >= threshold).astype(int)
                tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
                p, r, f = prf(tp, fp, fn)
                rows.append({'scope': 'candidate_classification_strict', 'method': method, 'scheme': scheme, 'threshold': threshold, 'n_eval': len(y), 'tls_precision': p, 'tls_recall': r, 'tls_f1': f, 'tls_positive': int(y.sum()), 'tls_predicted': int(pred.sum()), 'abmil_checkpoint': str(ABMIL)})
    return rows


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); f = 2 * p * r / max(p + r, 1e-12)
    return p, r, f


def make_visualizations(slide_results: list[dict], per_gt: list[dict], out_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cases = []
    for row in per_gt:
        if row['method'] != 'C_E11_Center' or row['threshold'] != 0.20:
            continue
        key = (row['slide_id'], row['gt_id'])
        rows = {(r['method']): r for r in per_gt if (r['slide_id'], r['gt_id']) == key and r['threshold'] == 0.20}
        if rows.get('C_E11_Center', {}).get('center_hit') and not rows.get('A_E11_FCOS', {}).get('center_hit'):
            cases.append(('center_success', key)); break
    for slide in slide_results:
        if not any(x[1][0] == slide['slide_id'] for x in cases):
            if all(not x['center_hit'] for x in [r for r in per_gt if r['slide_id'] == slide['slide_id'] and r['threshold'] == 0.20 and r['method'] in ('A_E11_FCOS', 'B_Epoch6_FCOS', 'C_E11_Center')][:3]):
                if slide['gt']:
                    cases.append(('both_miss', (slide['slide_id'], slide['gt'][0]['gt_id'])))
                    break
    for slide in slide_results:
        if any(sum(rect_intersection_ratio(c['roi_box'], g['box']) > 0.0 for g in slide['gt']) > 1 for c in slide['candidates']['C_E11_Center']['0.2']):
            cases.append(('center_merge', (slide['slide_id'], slide['gt'][0]['gt_id'] if slide['gt'] else 0))); break
    made = []
    slide_map = {s['slide_id']: s for s in slide_results}
    for label, (slide_id, gt_id) in cases[:3]:
        slide = slide_map[slide_id]
        gt = next((g for g in slide['gt'] if g['gt_id'] == gt_id), slide['gt'][0])
        cx, cy = gt['center']; half = max(slide['patch_size'] * 5.0, 1.5 * max(gt['box'][2] - gt['box'][0], gt['box'][3] - gt['box'][1]))
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
        colors = {'A_E11_FCOS': 'tab:blue', 'B_Epoch6_FCOS': 'tab:orange', 'C_E11_Center': 'tab:green'}
        for ax, method in zip(axes, ('A_E11_FCOS', 'B_Epoch6_FCOS', 'C_E11_Center')):
            ax.set_title(method)
            for g in slide['gt']:
                x0, y0, x1, y1 = g['box']; ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor='red' if g['gt_id'] == gt['gt_id'] else 'gray', linewidth=2 if g['gt_id'] == gt['gt_id'] else 0.8))
                ax.text((x0 + x1) / 2, (y0 + y1) / 2, str(g['gt_id']), color='red' if g['gt_id'] == gt['gt_id'] else 'gray', fontsize=7)
            for cand in slide['candidates'][method]['0.2']:
                b = cand['roi_box']; ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=colors[method], alpha=0.45, linewidth=0.8)); ax.scatter([cand['center'][0]], [cand['center'][1]], s=8, c=colors[method])
            ax.set_xlim(cx - half, cx + half); ax.set_ylim(cy + half, cy - half); ax.set_aspect('equal'); ax.set_xlabel('Level-0 x'); ax.set_ylabel('Level-0 y'); ax.grid(alpha=0.2)
        fig.suptitle(f'{label}: {slide_id}, GT {gt_id}'); fig.tight_layout()
        path = out_dir / f'{label}_{re.sub(r"[^A-Za-z0-9_-]+", "_", slide_id)}_gt{gt_id}.png'; fig.savefig(path); plt.close(fig); made.append(path.name)
    return made


def report_text(provenance: dict, raw_summary: list[dict], cand_rows: list[dict], system_rows: list[dict], visualizations: list[str]) -> str:
    def pick(method, group='all'):
        vals = [r for r in cand_rows if r['method'] == method and r['group'] == group and float(r['threshold']) == 0.20]
        return vals[0] if vals else {}
    lines = [
        '# Center-based Candidate Generation Pilot — Summary', '',
        '## Decision', '',
        '- Compared exactly three validation candidate generators: A=original E11 FCOS regression boxes, B=Epoch 6 FCOS regression boxes, C=E11 classification/centerness response-map centers with fixed spatial deduplication and fixed-size physical Level-0 ROI.',
        '- No model was trained, no Feature was re-extracted, ABMIL remained frozen, and Test was not used.',
        '- Candidate recall is reported separately from frozen ABMIL system metrics; Center-based Oracle/Center Hit is not treated as deployment recall.', '',
        '## Fixed center configuration', '',
        f"- Joint response: `sqrt(P_cls * P_ctr)`; response threshold for the primary comparison: `0.20`.",
        f"- ROI side: `{provenance['geometry']['center_roi_side_level0']:.1f}` Level-0 units; dedup distance: `{provenance['geometry']['center_peak_dedup_distance_level0']:.1f}` Level-0 units.",
        '- Local maxima use a 3×3 grid neighborhood; ties are deterministically resolved by score then flat cell index; candidates are capped at 100.',
        '- The ROI scale was determined from Train annotations only. MPP was unavailable, so Level-0 coordinates and per-WSI patch-size metadata were used.', '',
        '## Candidate comparison at threshold 0.20', '',
        '| Method | Center Recall | Precision | F1 | FP/WSI | Candidate/WSI | Duplicate | Merge ROI |', '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for method in ('A_E11_FCOS', 'B_Epoch6_FCOS', 'C_E11_Center'):
        r = pick(method)
        lines.append(f"| {method} | {r.get('center_recall', 0):.4f} | {r.get('precision', 0):.4f} | {r.get('f1', 0):.4f} | {r.get('fp_per_wsi', 0):.2f} | {r.get('candidate_per_wsi', 0):.2f} | {r.get('duplicate_candidates', 0)} | {r.get('merge_candidate_count', 0)} |")
    lines += ['', '## Medium TLS', '', '| Method | Center Recall | IoU50 TP | FP/WSI |', '|---|---:|---:|---:|']
    for method in ('A_E11_FCOS', 'B_Epoch6_FCOS', 'C_E11_Center'):
        r = pick(method, 'medium')
        lines.append(f"| {method} | {r.get('center_recall', 0):.4f} | {r.get('iou50_tp', 0)} | {r.get('fp_per_wsi', 0):.2f} |")
    lines += ['', '## Raw oracle comparison', '', 'The raw oracle uses all decoded grid cells before score threshold, Top-k, NMS, and detection cap. It is diagnostic only.']
    for model in ('E11', 'Epoch6'):
        r = next((x for x in raw_summary if x['model'] == model and x['group'] == 'all'), {})
        lines.append(f"- {model}: Center Hit `{r.get('raw_oracle_center_hit_recall', 0):.4f}`, IoU50 `{r.get('raw_oracle_iou50_recall', 0):.4f}`, IoU75 `{r.get('raw_oracle_iou75_recall', 0):.4f}`.")
    lines += ['', '## Frozen ABMIL', '', '- Stage 2 Gated ABMIL was loaded from the historical best checkpoint and evaluated once on the A/B/C candidate Bags. The CSV contains both fixed foreground-score and legacy FCOS×MIL joint-score diagnostic points.', '']
    for method in ('A_E11_FCOS', 'B_Epoch6_FCOS', 'C_E11_Center'):
        r = next((x for x in system_rows if x.get('scope') == 'system' and x['method'] == method and x['scheme'] == 'abmil_fg' and float(x['threshold']) == 0.50), {})
        lines.append(f"- {method} at frozen ABMIL foreground threshold 0.50: overall Precision `{r.get('precision', 0):.4f}`, Recall `{r.get('recall', 0):.4f}`, F1 `{r.get('f1', 0):.4f}`, Total Count MAE `{r.get('total_count_mae', 0):.4f}`.")
    lines += ['', '## Interpretation', '',
              '- A Center-based improvement is meaningful only if it survives the candidate budget, duplicate/merge audit, and frozen ABMIL evaluation.',
              '- If C improves Center Recall but increases FP/WSI, duplicate candidates, merge ROIs, or Count MAE, it is a diagnostic signal rather than a direct replacement for Regression.',
              '- The next experiment should follow the observed bottleneck in the tables; this pilot does not launch it automatically.', '',
              '## Visualizations', '']
    lines.extend(f'- `{name}`' for name in visualizations)
    return '\n'.join(lines) + '\n'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out-dir', default=str(OUT_DEFAULT))
    ap.add_argument('--report-dir', default=str(REPORT_DEFAULT))
    ap.add_argument('--max-wsi', type=int, default=0, help='debug limit; 0 means all Validation WSI')
    args = ap.parse_args()
    out_dir = Path(args.out_dir); report_dir = Path(args.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True); (out_dir / 'raw_cache').mkdir(exist_ok=True); (out_dir / 'visualizations').mkdir(exist_ok=True); report_dir.mkdir(parents=True, exist_ok=True)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    geometry = train_geometry_stats()
    val_ds = build_dataset(VAL_CSV, ROOT)
    models = [('E11', E11), ('Epoch6', EPOCH6)]
    loaded = {}
    provenance_models = {}
    for name, path in models:
        model, payload = load_fcos(path, device)
        loaded[name] = model
        provenance_models[name] = {'checkpoint': str(path), 'sha256': sha256(path), 'epoch': payload.get('epoch'), 'config': payload.get('config', {})}
    raw_rows: list[dict] = []; slide_results: list[dict] = []
    n_wsi = len(val_ds) if args.max_wsi <= 0 else min(args.max_wsi, len(val_ds))
    for idx in range(n_wsi):
        sample = merged_sample(val_ds[idx])
        rec = sample['record']; patch = float(sample['patch_data'].patch_size_level0); gt = parse_polygons(rec.annotation_dir)
        coords = sample['patch_data'].coords
        support_counts = [support_count(coords, patch, g['box']) for g in gt]
        slide = {'slide_id': rec.slide_id, 'density_bin': rec.density_bin, 'annotation_regime': rec.annotation_regime, 'patch_size': patch, 'tolerance': 2.0 * patch, 'gt': gt, 'patch_center_counts': {g['gt_id']: c for g, c in zip(gt, support_counts)}, 'candidates': {}}
        raws = {}
        for model_name, _ in models:
            raw = raw_forward(loaded[model_name], sample, device)
            raws[model_name] = raw
            safe_id = f'{idx:03d}_{re.sub(r"[^A-Za-z0-9_-]+", "_", rec.slide_id)}'
            save_raw_npz(out_dir / 'raw_cache' / f'{model_name.lower()}__{safe_id}.npz', raw)
            raw_rows.extend(raw_oracle_rows(raw, gt, patch, model_name, rec.slide_id, support_counts))
        slide['raw'] = raws
        for method_name, raw_name, maker in (('A_E11_FCOS', 'E11', make_ab_candidates), ('B_Epoch6_FCOS', 'Epoch6', make_ab_candidates)):
            slide['candidates'][method_name] = {str(t): maker(raws[raw_name], t) for t in THRESHOLDS}
        slide['candidates']['C_E11_Center'] = {str(t): make_center_candidates(raws['E11'], t, geometry['center_peak_dedup_distance_level0'], geometry['center_roi_half_size_level0']) for t in THRESHOLDS}
        slide_results.append(slide)
        if (idx + 1) % 5 == 0 or idx + 1 == n_wsi:
            print(f'FCOS raw forward {idx + 1}/{n_wsi}', flush=True)
    # Keep a compact JSON geometry record while the lossless per-cell NPZ files remain on HPC.
    compact = []
    for slide in slide_results:
        compact.append({'slide_id': slide['slide_id'], 'patch_size': slide['patch_size'], 'gt': slide['gt'], 'candidates': {m: {t: c for t, c in vals.items()} for m, vals in slide['candidates'].items()}})
    (out_dir / 'candidate_geometry.json').write_text(json.dumps(compact, ensure_ascii=False), encoding='utf-8')
    raw_summary = aggregate_raw(raw_rows)
    cand_rows = []
    for t in THRESHOLDS:
        for method in ('A_E11_FCOS', 'B_Epoch6_FCOS', 'C_E11_Center'):
            cand_rows.extend(group_metrics(slide_results, method, t))
    per_gt = per_gt_rows(slide_results, 0.20)
    slide_results = run_abmil(slide_results, val_ds, device, out_dir)
    system_rows = abmil_system_rows(slide_results)
    recall_budget = [r for r in cand_rows if r['group'] == 'all']
    write_csv(out_dir / 'raw_oracle_epoch_comparison.csv', raw_summary)
    write_csv(out_dir / 'center_candidate_comparison.csv', cand_rows)
    write_csv(out_dir / 'recall_vs_fp.csv', recall_budget)
    write_csv(out_dir / 'medium_tls_analysis.csv', [r for r in cand_rows if r['group'] == 'medium'])
    write_csv(out_dir / 'per_gt_candidate_comparison.csv', per_gt)
    write_csv(out_dir / 'frozen_abmil_system_comparison.csv', system_rows)
    visualizations = make_visualizations(slide_results, per_gt, out_dir / 'visualizations')
    provenance = {
        'experiment': 'Center_Based_Candidate_Pilot_20261129', 'branch': 'fcos/head-diagnosis-20261129',
        'split': 'Split V2 Validation only', 'val_wsi': len(val_ds), 'val_gt': len(raw_rows) // 2,
        'models': provenance_models, 'abmil_checkpoint': str(ABMIL), 'abmil_sha256': sha256(ABMIL),
        'abmil_stage': 'Stage 2 Gated ABMIL frozen; no fine-tuning', 'test_used': False, 'feature_extraction_repeated': False,
        'raw_cache': 'per-cell NPZ contains decoded boxes, grid centers, cls/ctr/joint probabilities, valid mask, grid coordinates; no high-dimensional Feature Grid is saved.',
        'postprocessing_A_B': {'score_thresholds': list(THRESHOLDS), 'topk': TOPK, 'nms_iou': NMS_IOU, 'detections_per_img': MAX_CANDIDATES},
        'center_method': {'score': 'sqrt(sigmoid(cls_logit)*sigmoid(ctr_logit))', 'local_max_kernel': 3, 'primary_threshold': 0.20, 'valid_grid_only': True, 'dedup_distance_level0': geometry['center_peak_dedup_distance_level0'], 'roi_half_size_level0': geometry['center_roi_half_size_level0']},
        'geometry': geometry, 'outputs': ['raw_oracle_epoch_comparison.csv', 'center_candidate_comparison.csv', 'recall_vs_fp.csv', 'medium_tls_analysis.csv', 'per_gt_candidate_comparison.csv', 'frozen_abmil_system_comparison.csv'],
        'visualizations': visualizations,
    }
    (out_dir / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = report_text(provenance, raw_summary, cand_rows, system_rows, visualizations)
    (out_dir / 'experiment_summary.md').write_text(summary, encoding='utf-8')
    (report_dir / 'experiment_summary.md').write_text(summary, encoding='utf-8')
    for name in ['raw_oracle_epoch_comparison.csv', 'center_candidate_comparison.csv', 'recall_vs_fp.csv', 'medium_tls_analysis.csv', 'per_gt_candidate_comparison.csv', 'frozen_abmil_system_comparison.csv', 'provenance.json']:
        (report_dir / name).write_bytes((out_dir / name).read_bytes())
    print(json.dumps({'status': 'finished', 'out_dir': str(out_dir), 'report_dir': str(report_dir), 'visualizations': visualizations, 'val_wsi': n_wsi, 'val_gt': len(raw_rows) // 2}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
