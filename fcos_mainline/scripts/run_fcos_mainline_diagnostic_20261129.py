from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch


ROOT = Path('/data2/lyt/TLS_Detection_Starter')
MAINLINE = ROOT / 'DeepTLS-fcos-mainline/fcos_mainline'
OUT = MAINLINE / 'reports/diagnostics/fcos_mainline_20261129'
RAW_DIR = ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/raw_score_diag_e11'
RAW_CKPT = ROOT / 'experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/run_20ep/epoch_checkpoints/epoch_11.pt'
VAL_MANIFEST = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120/manifests/val.csv'
TRAIN_MANIFEST = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120/manifests/train.csv'
TEST_MANIFEST = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120/manifests/test.csv'
FEATURE_ROOT = ROOT / 'outputs/prepath/full/features/pt_files/h-optimus-1'
COORD_ROOT = ROOT / 'outputs/prepath/full/coords/patches'
CANDIDATE_MANIFEST = ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/mil_data_e11_thr020/candidate_manifest.csv'
ABMIL_AUDIT = MAINLINE / 'reports/abmil_optimization_20261128'

sys.path.insert(0, str(ROOT / 'src'))
from tlsdet.annotations import load_slide_annotations  # noqa: E402
from tlsdet.model import GridSpec  # noqa: E402


THRESHOLDS = (0.01, 0.05, 0.10, 0.20)
BUDGETS = (10, 25, 50, 100)
SEED = 42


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
                seen.add(key)
                fields.append(key)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def parse_list(value: str | None) -> list[float]:
    if value is None or value == '':
        return []
    try:
        out = ast.literal_eval(value)
        return [float(x) for x in out]
    except (ValueError, SyntaxError, TypeError):
        return []


def float_or_none(value: str | None) -> float | None:
    if value in (None, '', 'None', 'nan'):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def int_or_none(value: str | None) -> int | None:
    if value in (None, '', 'None'):
        return None
    try:
        return int(float(value))
    except ValueError:
        return None


def h5_metadata(slide_id: str) -> tuple[np.ndarray, float, tuple[int, int] | None]:
    path = COORD_ROOT / f'{slide_id}.h5'
    with h5py.File(path, 'r') as h:
        ds = h['coords']
        coords = np.asarray(ds, dtype=np.int64)
        patch = float(np.asarray(ds.attrs.get('patch_size', 256)).reshape(-1)[0])
        downsample = float(np.asarray(ds.attrs.get('downsample', (1.0, 1.0))).reshape(-1)[0])
        level_dim_raw = ds.attrs.get('level_dim')
        level_dim = None
        if level_dim_raw is not None:
            vals = np.asarray(level_dim_raw).reshape(-1)
            if len(vals) >= 2:
                level_dim = (int(vals[0]), int(vals[1]))
    return coords, patch * downsample, level_dim


def grid_spec(coords: np.ndarray, stride: float, level_dim: tuple[int, int] | None) -> GridSpec:
    if level_dim is None:
        width = float(coords[:, 0].max()) + stride
        height = float(coords[:, 1].max()) + stride
    else:
        width, height = level_dim
    return GridSpec(stride, math.ceil(width / stride), math.ceil(height / stride))


def anchor_indices(coords: np.ndarray, spec: GridSpec) -> np.ndarray:
    centers = coords.astype(np.float64) + spec.stride / 2.0
    xy = np.floor(centers / spec.stride + 0.5).astype(np.int64)
    xy[:, 0] = np.clip(xy[:, 0], 0, spec.width - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, spec.height - 1)
    return np.stack([xy[:, 1], xy[:, 0]], axis=1)


def boxes_to_grid(boxes: np.ndarray, spec: GridSpec) -> np.ndarray:
    out = boxes.astype(np.float64) / spec.stride
    out[:, 0::2] = np.clip(out[:, 0::2], 0, spec.width)
    out[:, 1::2] = np.clip(out[:, 1::2], 0, spec.height)
    return out


def boxes_iou(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    x0 = max(a[0], b[0]); y0 = max(a[1], b[1])
    x1 = min(a[2], b[2]); y1 = min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-12)


def center_inside(center: list[float], box: list[float]) -> bool:
    return box[0] <= center[0] <= box[2] and box[1] <= center[1] <= box[3]


def size_bin(width: float, height: float, patch: float) -> str:
    # MPP is not available in the formal manifest. This is a relative-to-patch
    # diagnostic, not a physical Small/Medium/Large claim.
    scale = max(width, height) / max(patch, 1.0)
    if scale <= 1.5:
        return 'small_relative_to_patch'
    if scale <= 3.0:
        return 'medium_relative_to_patch'
    return 'large_relative_to_patch'


def assignment_counts(boxes_grid: np.ndarray, valid_flat: np.ndarray, spec: GridSpec, radius: float = 1.0) -> list[dict]:
    ys, xs = np.mgrid[0:spec.height, 0:spec.width]
    centers = np.stack([xs.reshape(-1), ys.reshape(-1)], axis=1).astype(np.float64)
    anchors = np.concatenate([centers - 1.0, centers + 1.0], axis=1)
    out: list[dict] = []
    for gt_id, box in enumerate(boxes_grid):
        gt_center = (box[:2] + box[2:]) / 2.0
        dcenter = np.max(np.abs(centers - gt_center[None, :]), axis=1)
        dist = np.stack([centers[:, 0] - box[0], centers[:, 1] - box[1], box[2] - centers[:, 0], box[3] - centers[:, 1]], axis=1)
        inside = np.min(dist, axis=1) > 0
        size = anchors[:, 2] - anchors[:, 0]
        match = (dcenter < radius * size) & inside
        max_dist = np.max(dist, axis=1)
        match &= (max_dist > 0) & np.isfinite(max_dist)
        # The single formal level has no lower/upper size filtering beyond this.
        official = np.flatnonzero(match)
        official_count = int(len(official))
        valid_count = int(np.sum(valid_flat[official])) if official_count else 0
        out.append({
            'official_positive_count': official_count,
            'valid_positive_count': valid_count,
            'empty_positive_count': official_count - valid_count,
            'official_no_positive': int(official_count == 0),
        })
    return out


def load_annotations(row: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    ann_path = Path(row['annotation_dir'])
    if not ann_path.is_absolute():
        ann_path = ROOT / ann_path
    ann = load_slide_annotations(ann_path)
    return ann.boxes.numpy().astype(np.float64), ann.labels.numpy().astype(np.int64)


def build_support_rows(manifest_rows: list[dict[str, str]]) -> list[dict]:
    rows: list[dict] = []
    for slide_row in manifest_rows:
        slide_id = slide_row['slide_id']
        coords, patch, level_dim = h5_metadata(slide_id)
        spec = grid_spec(coords, patch, level_dim)
        indices = anchor_indices(coords, spec)
        flat = indices[:, 0] * spec.width + indices[:, 1]
        counts = np.bincount(flat, minlength=spec.height * spec.width)
        valid_flat = counts > 0
        boxes, labels = load_annotations(slide_row)
        centers = coords.astype(np.float64) + patch / 2.0
        for gt_id, (box, label) in enumerate(zip(boxes, labels)):
            x0, y0, x1, y1 = box.tolist()
            intersects = ((coords[:, 0] < x1) & (coords[:, 0] + patch > x0) & (coords[:, 1] < y1) & (coords[:, 1] + patch > y0))
            center_in = (centers[:, 0] >= x0) & (centers[:, 0] <= x1) & (centers[:, 1] >= y0) & (centers[:, 1] <= y1)
            cell_in = ((indices[:, 1] * patch >= x0) & (indices[:, 1] * patch <= x1) & (indices[:, 0] * patch >= y0) & (indices[:, 0] * patch <= y1))
            cell_ids = np.unique(flat[cell_in]) if np.any(cell_in) else np.empty(0, dtype=np.int64)
            center_cell_x = int(np.clip(np.floor(((x0 + x1) / 2.0) / patch + 0.5), 0, spec.width - 1))
            center_cell_y = int(np.clip(np.floor(((y0 + y1) / 2.0) / patch + 0.5), 0, spec.height - 1))
            center_flat = center_cell_y * spec.width + center_cell_x
            assignment = assignment_counts(boxes_to_grid(boxes, spec), valid_flat, spec)[gt_id]
            rows.append({
                'split': 'val', 'slide_id': slide_id, 'gt_id': gt_id,
                'gt_class': 'Primary' if int(label) == 0 else 'Secondary',
                'gt_x0': x0, 'gt_y0': y0, 'gt_x1': x1, 'gt_y1': y1,
                'gt_width_level0': x1 - x0, 'gt_height_level0': y1 - y0,
                'patch_size_level0': patch,
                'relative_size': max(x1 - x0, y1 - y0) / max(patch, 1.0),
                'size_bin': size_bin(x1 - x0, y1 - y0, patch),
                'grid_stride_level0': patch, 'grid_height': spec.height, 'grid_width': spec.width,
                'patch_rect_intersection_count': int(intersects.sum()),
                'patch_center_inside_count': int(center_in.sum()),
                'feature_cells_inside_gt_bbox': int(len(cell_ids)),
                'has_feature_in_gt_bbox': int(len(cell_ids) > 0),
                'center_cell_valid': int(valid_flat[center_flat]),
                'center_cell_feature_count': int(counts[center_flat]),
                'grid_collision_any': int(np.any(counts[cell_ids] > 1)) if len(cell_ids) else 0,
                'grid_collision_feature_rows': int(counts[cell_ids].sum() - len(cell_ids)) if len(cell_ids) else 0,
                **assignment,
            })
    return rows


def load_raw() -> tuple[list[dict], list[dict]]:
    return read_rows(RAW_DIR / 'per_gt_raw_score.csv'), read_rows(RAW_DIR / 'per_prediction_raw_score.csv')


def candidate_rows() -> list[dict[str, str]]:
    return [r for r in read_rows(CANDIDATE_MANIFEST) if r.get('split') == 'val']


def index_raw_predictions(pred_rows: list[dict[str, str]]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for row in pred_rows:
        r = dict(row)
        r['score_f'] = float(r['score'])
        r['box_l'] = parse_list(r.get('box'))
        r['center_l'] = parse_list(r.get('center'))
        r['inside_gt'] = int_or_none(r.get('inside_gt_id'))
        out[r['slide_id']].append(r)
    for rows in out.values():
        rows.sort(key=lambda x: (-x['score_f'], int(x.get('pred_id') or 0)))
    return out


def candidate_budget_rows(raw_by_slide: dict[str, list[dict]], gt_lookup: dict[tuple[str, int], dict]) -> list[dict]:
    rows: list[dict] = []
    for threshold in THRESHOLDS:
        for budget in BUDGETS:
            total = tp50 = tp75 = center = fp = 0
            covered: set[tuple[str, int]] = set()
            covered75: set[tuple[str, int]] = set()
            covered_center: set[tuple[str, int]] = set()
            for slide_id, preds in raw_by_slide.items():
                selected = [p for p in preds if p['score_f'] >= threshold][:budget]
                total += len(selected)
                for p in selected:
                    best_key = None; best_iou = 0.0
                    for (sid, gid), g in gt_lookup.items():
                        if sid != slide_id:
                            continue
                        iou = boxes_iou(p['box_l'], [g['gt_x0'], g['gt_y0'], g['gt_x1'], g['gt_y1']])
                        if iou > best_iou:
                            best_iou = iou; best_key = (sid, gid)
                    if best_iou >= 0.50 and best_key not in covered:
                        covered.add(best_key); tp50 += 1
                    if best_iou >= 0.75 and best_key not in covered75:
                        covered75.add(best_key); tp75 += 1
                    if p['inside_gt'] is not None:
                        covered_center.add((slide_id, p['inside_gt']))
            gt_total = len(gt_lookup)
            rows.append({'threshold': threshold, 'budget': budget, 'candidate_count': total,
                         'gt_total': gt_total, 'iou50_covered_gt': tp50,
                         'iou50_recall': tp50 / max(gt_total, 1),
                         'iou75_covered_gt': tp75, 'iou75_recall': tp75 / max(gt_total, 1),
                         'center_or_polygon_covered_gt': len(covered_center),
                         'center_or_polygon_recall': len(covered_center) / max(gt_total, 1)})
    return rows


def build_gt_survival(support: list[dict], raw_gt: list[dict], raw_preds: list[dict], candidates: list[dict]) -> tuple[list[dict], list[dict]]:
    raw_by_key = {(r['slide_id'], int(r['gt_id'])): r for r in raw_gt}
    pred_by_slide = index_raw_predictions(raw_preds)
    cand_by_gt: Counter[tuple[str, int]] = Counter()
    for c in candidates:
        gid = int_or_none(c.get('matched_gt_id'))
        if gid is not None and c.get('kind') == 'positive':
            cand_by_gt[(c['slide_id'], gid)] += 1
    gt_lookup = {(r['slide_id'], int(r['gt_id'])): r for r in support}
    survival: list[dict] = []
    for s in support:
        key = (s['slide_id'], int(s['gt_id']))
        rg = raw_by_key.get(key, {})
        preds = pred_by_slide.get(s['slide_id'], [])
        localized = int(float_or_none(rg.get('localized_raw_count')) or 0)
        raw_best_score = float_or_none(rg.get('joint_score')) or 0.0
        raw_best_rank = int_or_none(rg.get('candidate_rank'))
        raw_polygon_hit = int(rg.get('gt_status') == 'TP')
        final_inside = {t: any(p['inside_gt'] == int(s['gt_id']) and p['score_f'] >= t for p in preds) for t in THRESHOLDS}
        max_iou = 0.0
        max_iou_pred = None
        gt_box = [s['gt_x0'], s['gt_y0'], s['gt_x1'], s['gt_y1']]
        for p in preds:
            iou = boxes_iou(p['box_l'], gt_box)
            if iou > max_iou:
                max_iou = iou; max_iou_pred = p
        stage = 'B0_no_feature_support'
        if s['has_feature_in_gt_bbox']:
            stage = 'B1_no_valid_positive_after_assignment' if not s['valid_positive_count'] else 'B2_no_raw_local_candidate'
            if localized:
                if cand_by_gt[key] > 0:
                    stage = 'B7_final_candidate_covered'
                elif raw_polygon_hit:
                    stage = 'B5_or_B6_candidate_pool_removed'
                elif raw_best_score < 0.20:
                    stage = 'B3_score_threshold_or_low_response'
                else:
                    stage = 'B2_raw_localization_or_matching'
        survival.append({
            **s,
            'raw_gt_status_at_020': rg.get('gt_status'),
            'raw_localized_count_after_topk': localized,
            'raw_best_classification_score': float_or_none(rg.get('classification_score')),
            'raw_best_centerness_score': float_or_none(rg.get('centerness_score')),
            'raw_best_joint_score': raw_best_score,
            'raw_best_candidate_rank': raw_best_rank,
            'raw_polygon_hit_at_020': raw_polygon_hit,
            'topk_survives_1000': int(raw_best_rank is not None and raw_best_rank <= 1000),
            'final_inside_at_001': int(final_inside[0.01]),
            'final_inside_at_005': int(final_inside[0.05]),
            'final_inside_at_010': int(final_inside[0.10]),
            'final_inside_at_020': int(final_inside[0.20]),
            'candidate_manifest_020_count': int(cand_by_gt[key]),
            'candidate_manifest_020_covered': int(cand_by_gt[key] > 0),
            'max_final_iou': max_iou,
            'max_final_iou50': int(max_iou >= 0.50),
            'max_final_iou75': int(max_iou >= 0.75),
            'max_final_iou_pred_score': max_iou_pred['score_f'] if max_iou_pred else None,
            'survival_bottleneck': stage,
        })
    per_slide: list[dict] = []
    for slide_id in sorted(set(r['slide_id'] for r in survival)):
        gt_rows = [r for r in survival if r['slide_id'] == slide_id]
        preds = pred_by_slide.get(slide_id, [])
        count_020 = sum(p['score_f'] >= 0.20 for p in preds)
        per_slide.append({'slide_id': slide_id, 'gt_total': len(gt_rows),
                          'raw_predictions_after_internal_nms_cap': len(preds),
                          'predictions_at_020': count_020,
                          'cap_100_reached': int(count_020 >= 100),
                          'gt_covered_by_manifest_020': sum(r['candidate_manifest_020_covered'] for r in gt_rows),
                          'gt_max_iou50': sum(r['max_final_iou50'] for r in gt_rows),
                          'gt_max_iou75': sum(r['max_final_iou75'] for r in gt_rows)})
    return survival, per_slide


def choose_probe_slides(rows: list[dict[str, str]], n: int) -> list[dict[str, str]]:
    enriched = []
    for r in rows:
        total = int(r.get('n_primary', 0) or 0) + int(r.get('n_secondary', 0) or 0)
        enriched.append((total, r))
    enriched.sort(key=lambda x: x[0])
    if not enriched:
        return []
    idx = np.linspace(0, len(enriched) - 1, min(n, len(enriched))).round().astype(int).tolist()
    picked = [enriched[i][1] for i in idx]
    # Ensure both classes are represented if the manifest provides counts.
    for label in ('n_primary', 'n_secondary'):
        if not any(int(r.get(label, 0) or 0) > 0 for r in picked):
            candidates = [r for _, r in enriched if int(r.get(label, 0) or 0) > 0]
            if candidates:
                picked[-1] = candidates[len(candidates) // 2]
    seen = set(); out = []
    for r in picked:
        if r['slide_id'] not in seen:
            seen.add(r['slide_id']); out.append(r)
    return out


def sample_probe_rows(manifest_rows: list[dict[str, str]], split: str, max_pos_per_slide: int = 128) -> list[dict]:
    ckpt = torch.load(RAW_CKPT, map_location='cpu', weights_only=False)
    state = ckpt['model']
    w = state['projector.projection.0.weight'].float()
    b = state['projector.projection.0.bias'].float()
    gamma = state['projector.projection.1.weight'].float()
    beta = state['projector.projection.1.bias'].float()
    selected = choose_probe_slides(manifest_rows, 10 if split == 'train' else 8)
    all_rows: list[dict] = []
    for row in selected:
        sid = row['slide_id']
        feature_path = FEATURE_ROOT / f'{sid}.pt'
        payload = torch.load(feature_path, map_location='cpu', weights_only=True)
        features = payload if isinstance(payload, torch.Tensor) else next(payload[k] for k in ('features', 'feature', 'embeddings') if k in payload)
        features = features.float()
        coords, patch, level_dim = h5_metadata(sid)
        spec = grid_spec(coords, patch, level_dim)
        idx = anchor_indices(coords, spec)
        flat = idx[:, 0] * spec.width + idx[:, 1]
        counts = np.bincount(flat, minlength=spec.height * spec.width).astype(np.float32)
        projected = torch.nn.functional.gelu(torch.nn.functional.layer_norm(features @ w.T + b, (w.shape[0],), gamma, beta, 1e-5))
        grid_sum = torch.zeros((spec.height * spec.width, projected.shape[1]), dtype=torch.float32)
        grid_sum.index_add_(0, torch.from_numpy(flat), projected)
        grid = grid_sum / torch.from_numpy(counts).clamp_min(1).unsqueeze(1)
        ann_path = Path(row['annotation_dir'])
        if not ann_path.is_absolute():
            ann_path = ROOT / ann_path
        ann = load_slide_annotations(ann_path)
        boxes = ann.boxes.numpy().astype(np.float64)
        labels = ann.labels.numpy().astype(np.int64)
        centers = coords.astype(np.float64) + patch / 2.0
        pos_idx: list[int] = []
        pos_meta: dict[int, tuple[int, str]] = {}
        for i, c in enumerate(centers):
            hits = [j for j, box in enumerate(boxes) if box[0] <= c[0] <= box[2] and box[1] <= c[1] <= box[3]]
            if hits:
                j = min(hits, key=lambda k: (boxes[k, 2] - boxes[k, 0]) * (boxes[k, 3] - boxes[k, 1]))
                pos_idx.append(i)
                pos_meta[i] = (int(labels[j]), size_bin(boxes[j, 2] - boxes[j, 0], boxes[j, 3] - boxes[j, 1], patch))
        neg_idx = []
        for i, c in enumerate(centers):
            if i in pos_meta:
                continue
            safe = True
            for box in boxes:
                dx = max(box[0] - c[0], 0.0, c[0] - box[2])
                dy = max(box[1] - c[1], 0.0, c[1] - box[3])
                if math.hypot(dx, dy) <= patch:
                    safe = False; break
            if safe:
                neg_idx.append(i)
        rng = np.random.default_rng(SEED + len(all_rows) + len(sid))
        rng.shuffle(pos_idx); rng.shuffle(neg_idx)
        keep = pos_idx[:max_pos_per_slide] + neg_idx[:max(2 * max_pos_per_slide, len(pos_idx[:max_pos_per_slide]))]
        for i in keep:
            label = 1 if i in pos_meta else 0
            gt_label, sb = pos_meta.get(i, (-1, 'background'))
            all_rows.append({'split': split, 'slide_id': sid, 'patch_row': i, 'label': label,
                             'gt_class': 'Primary' if gt_label == 0 else ('Secondary' if gt_label == 1 else 'Background'),
                             'size_bin': sb, 'raw': features[i].numpy(),
                             'projected': projected[i].numpy(), 'scatter': grid[flat[i]].numpy(),
                             'collision_count': int(counts[flat[i]])})
    return all_rows


def probe_metrics(rows: list[dict]) -> list[dict]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import average_precision_score, roc_auc_score
    out: list[dict] = []
    reps = ('raw', 'projected', 'scatter')
    train = [r for r in rows if r['split'] == 'train']
    val = [r for r in rows if r['split'] == 'val']
    for rep in reps:
        xtr = np.stack([r[rep] for r in train]); ytr = np.array([r['label'] for r in train])
        xva = np.stack([r[rep] for r in val]); yva = np.array([r['label'] for r in val])
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear', random_state=SEED))
        model.fit(xtr, ytr)
        score = model.predict_proba(xva)[:, 1]
        pred = (score >= 0.5).astype(np.int64)
        order = np.argsort(-score)
        fp = np.cumsum(1 - yva[order]); tp = np.cumsum(yva[order])
        recalls = []
        for fpr in (0.05, 0.10):
            allowed = np.flatnonzero(fp <= fpr * max((yva == 0).sum(), 1))
            recalls.append(float(tp[allowed[-1]] / max((yva == 1).sum(), 1)) if len(allowed) else 0.0)
        out.append({'representation': rep, 'split': 'val', 'n_train': len(train), 'n_val': len(val),
                    'positive_val': int(yva.sum()), 'negative_val': int((yva == 0).sum()),
                    'auroc': float(roc_auc_score(yva, score)), 'auprc': float(average_precision_score(yva, score)),
                    'recall_at_fpr_005': recalls[0], 'recall_at_fpr_010': recalls[1],
                    'accuracy_at_050': float((pred == yva).mean()), 'collision_val_fraction': float(np.mean([r['collision_count'] > 1 for r in val]))})
        for subgroup, subset in [('small', [r for r in val if r['size_bin'] == 'small_relative_to_patch']),
                                  ('medium', [r for r in val if r['size_bin'] == 'medium_relative_to_patch']),
                                  ('large', [r for r in val if r['size_bin'] == 'large_relative_to_patch']),
                                  ('primary', [r for r in val if r['gt_class'] == 'Primary']),
                                  ('secondary', [r for r in val if r['gt_class'] == 'Secondary'])]:
            if len(subset) < 2 or len({r['label'] for r in subset}) < 2:
                continue
            ss = model.predict_proba(np.stack([r[rep] for r in subset]))[:, 1]
            yy = np.array([r['label'] for r in subset])
            out.append({'representation': rep, 'split': 'val_subgroup', 'subgroup': subgroup,
                        'n_val': len(subset), 'positive_val': int(yy.sum()), 'negative_val': int((yy == 0).sum()),
                        'auroc': float(roc_auc_score(yy, ss)), 'auprc': float(average_precision_score(yy, ss))})
    return out


def write_visualizations(survival: list[dict], raw_preds: list[dict], manifest_rows: list[dict]) -> list[str]:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except Exception:
        return []
    by_slide = index_raw_predictions(raw_preds)
    manifest = {r['slide_id']: r for r in manifest_rows}
    candidates = [r for r in survival if r['raw_gt_status_at_020'] == 'FN']
    candidates.sort(key=lambda r: (r['raw_best_joint_score'], -r['raw_localized_count_after_topk']))
    chosen = candidates[:10] + [r for r in survival if r['raw_gt_status_at_020'] == 'TP'][:4]
    out_dir = OUT / 'visualizations'; out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for k, g in enumerate(chosen[:14]):
        sid = g['slide_id']; row = manifest[sid]
        coords, patch, level_dim = h5_metadata(sid)
        centers = coords.astype(np.float64) + patch / 2.0
        box = [g['gt_x0'], g['gt_y0'], g['gt_x1'], g['gt_y1']]
        pad = max(patch * 2, max(box[2] - box[0], box[3] - box[1]) * 1.5)
        xmin, xmax = box[0] - pad, box[2] + pad; ymin, ymax = box[1] - pad, box[3] + pad
        inside = (centers[:, 0] >= xmin) & (centers[:, 0] <= xmax) & (centers[:, 1] >= ymin) & (centers[:, 1] <= ymax)
        fig, ax = plt.subplots(figsize=(8, 7), dpi=150)
        ax.scatter(centers[inside, 0], centers[inside, 1], s=4, c='0.75', alpha=0.45, label='Patch centers / grid support')
        preds = by_slide.get(sid, [])
        for p in preds:
            c = p['center_l'];
            if not c or not (xmin <= c[0] <= xmax and ymin <= c[1] <= ymax):
                continue
            color = '#d62728' if p['score_f'] >= 0.20 else '#1f77b4'
            ax.scatter([c[0]], [c[1]], s=18, c=color, marker='x', alpha=0.75)
            ax.text(c[0], c[1], f"{p['score_f']:.2f}", fontsize=5, color=color)
        ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, lw=2, ec='#2ca02c', label='GT'))
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymax, ymin); ax.set_aspect('equal', adjustable='box')
        ax.set_title(f"{sid} GT {g['gt_id']} {g['gt_class']} | raw={g['raw_best_joint_score']:.3f} | {g['survival_bottleneck']}")
        ax.set_xlabel('Level-0 x'); ax.set_ylabel('Level-0 y'); ax.legend(loc='best', fontsize=7)
        path = out_dir / f'{k:02d}_{sid.replace("/", "_")}_gt{g["gt_id"]}.png'
        fig.tight_layout(); fig.savefig(path); plt.close(fig); made.append(str(path))
    return made


def write_summary(survival: list[dict], slide_rows: list[dict], probe_rows: list[dict], budget_rows: list[dict], provenance: dict) -> None:
    total = len(survival)
    def rate(pred):
        return sum(1 for r in survival if pred(r)) / max(total, 1)
    stage_rows = []
    checks = [
        ('B0_feature_support', lambda r: bool(r['has_feature_in_gt_bbox'])),
        ('B1_official_positive', lambda r: int(r['official_positive_count']) > 0),
        ('B1_valid_positive_after_loss_mask', lambda r: int(r['valid_positive_count']) > 0),
        ('B2_raw_local_candidate_after_topk', lambda r: int(r['raw_localized_count_after_topk']) > 0),
        ('B2_raw_score_ge_001', lambda r: r['raw_localized_count_after_topk'] > 0 and r['raw_best_joint_score'] >= 0.01),
        ('B2_raw_score_ge_005', lambda r: r['raw_localized_count_after_topk'] > 0 and r['raw_best_joint_score'] >= 0.05),
        ('B2_raw_score_ge_010', lambda r: r['raw_localized_count_after_topk'] > 0 and r['raw_best_joint_score'] >= 0.10),
        ('B2_raw_score_ge_020', lambda r: r['raw_localized_count_after_topk'] > 0 and r['raw_best_joint_score'] >= 0.20),
        ('B5_raw_polygon_hit_at_020', lambda r: bool(r['raw_polygon_hit_at_020'])),
        ('B7_candidate_manifest_020', lambda r: bool(r['candidate_manifest_020_covered'])),
        ('B7_IoU50_final', lambda r: bool(r['max_final_iou50'])),
        ('B7_IoU75_final', lambda r: bool(r['max_final_iou75'])),
    ]
    for name, fn in checks:
        n = sum(int(fn(r)) for r in survival)
        stage_rows.append({'stage': name, 'gt_total': total, 'gt_survived': n, 'recall': n / max(total, 1)})
    write_rows(OUT / 'stage_recall_summary.csv', stage_rows)
    counts = Counter(r['survival_bottleneck'] for r in survival)
    cap_slides = sum(r['cap_100_reached'] for r in slide_rows)
    lines = [
        '# FCOS Mainline TLS Diagnostic Summary', '',
        '## Scope and provenance', '',
        '- Frozen E11 FCOS checkpoint; no FCOS retraining, checkpoint modification, full feature extraction, or Test use.',
        f'- Validation scope: {total} GT across {len(slide_rows)} WSI (Split V2).',
        '- B-stage raw output and candidate pool were reused from the saved E11 audit/cache; support and assignment were recomputed with the formal E11 mapping.',
        '- Physical MPP was unavailable; Small/Medium/Large labels in `small_tls_analysis.csv` are relative-to-patch diagnostic bins only.',
        '', '## Main findings', '',
        f'- Feature support inside the GT bbox: {rate(lambda r: r["has_feature_in_gt_bbox"]):.3f} ({sum(r["has_feature_in_gt_bbox"] for r in survival)}/{total}).',
        f'- Valid positive supervision after E11 support mask: {rate(lambda r: r["valid_positive_count"] > 0):.3f}; official positive assignment before mask: {rate(lambda r: r["official_positive_count"] > 0):.3f}.',
        f'- Raw local candidate after the saved top-k stage: {rate(lambda r: r["raw_localized_count_after_topk"] > 0):.3f}.',
        f'- Saved raw-output Polygon-hit coverage at score 0.20: {rate(lambda r: r["raw_polygon_hit_at_020"]):.3f}; candidate-manifest coverage at score 0.20: {rate(lambda r: r["candidate_manifest_020_covered"]):.3f}.',
        f'- Final IoU@0.50 / IoU@0.75 coverage from saved post-NMS/cap predictions: {rate(lambda r: r["max_final_iou50"]):.3f} / {rate(lambda r: r["max_final_iou75"]):.3f}.',
        f'- WSI reaching the 100-candidate cap at score 0.20: {cap_slides}/{len(slide_rows)}.',
        '', '## Failure-stage distribution', '',
    ]
    for k, v in counts.most_common():
        lines.append(f'- `{k}`: {v} GT ({v / max(total, 1):.3f}).')
    lines += ['', '## Probe interpretation', '',
              '- `adapter_probe_results.csv` uses the same sampled spatial locations for raw H-Optimus, frozen E11 Projection, and Scatter Mean representations.',
              '- Probe performance is a diagnostic of linear separability, not proof that information is irrecoverably lost.',
              '- The probe is a representative Train/Val subset because the full 5.8M-row feature matrix is intentionally not materialized.',
              '', '## Post-processing limitations', '',
              '- The saved E11 raw audit contains local raw score summaries and saved post-NMS/cap predictions. Exact suppressed-box identities are not present for every WSI; B5/B6 are therefore reported as risk/evidence flags, not causal proof.',
              '- Threshold/budget scans are offline over the saved internal-threshold-0.0, NMS-0.6, cap-100 prediction table; they do not re-run FCOS.',
              '', '## Recommended next experiment', '',
              'Run one low-cost, single-variable FCOS control: keep the E11 architecture and split fixed, add an explicit loss-level validity mask for empty Feature Cells, and compare against the current E11 checkpoint on a small representative Train/Val subset before any full retraining.',
              '', '## Files', '',
              '- `adapter_probe_results.csv`',
              '- `gt_survival.csv`',
              '- `stage_recall_summary.csv`',
              '- `small_tls_analysis.csv`',
              '- `candidate_recall_vs_budget.csv`',
              '- `visualizations/`',
              '- `provenance.json`',
    ]
    (OUT / 'diagnostic_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    random.seed(SEED); np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    val_rows = read_rows(VAL_MANIFEST)
    train_rows = read_rows(TRAIN_MANIFEST)
    raw_gt, raw_preds = load_raw()
    candidates = candidate_rows()
    support = build_support_rows(val_rows)
    survival, slide_rows = build_gt_survival(support, raw_gt, raw_preds, candidates)
    gt_lookup = {(r['slide_id'], int(r['gt_id'])): r for r in support}
    raw_by_slide = index_raw_predictions(raw_preds)
    budget = candidate_budget_rows(raw_by_slide, gt_lookup)
    probe_samples = sample_probe_rows(train_rows, 'train') + sample_probe_rows(val_rows, 'val')
    probe_results = probe_metrics(probe_samples)
    write_rows(OUT / 'gt_survival.csv', survival)
    write_rows(OUT / 'stage_recall_summary.csv', [])
    write_rows(OUT / 'small_tls_analysis.csv', [r for r in survival])
    write_rows(OUT / 'candidate_recall_vs_budget.csv', budget)
    write_rows(OUT / 'adapter_probe_results.csv', probe_results)
    write_rows(OUT / 'probe_sample_manifest.csv', [{k: v for k, v in r.items() if k not in ('raw', 'projected', 'scatter')} for r in probe_samples])
    visualizations = write_visualizations(survival, raw_preds, val_rows)
    provenance = {
        'created_by': 'run_fcos_mainline_diagnostic_20261129.py', 'seed': SEED,
        'checkpoint': str(RAW_CKPT), 'checkpoint_sha256': sha256(RAW_CKPT), 'checkpoint_epoch': 11,
        'split': 'Split V2 Train/Val/Test = 195/57/29; only Train/Val used',
        'raw_audit_dir': str(RAW_DIR), 'candidate_manifest': str(CANDIDATE_MANIFEST),
        'raw_gt_rows': len(raw_gt), 'raw_prediction_rows': len(raw_preds), 'candidate_val_rows': len(candidates),
        'support_gt_rows': len(support), 'probe_train_slides': sorted({r['slide_id'] for r in probe_samples if r['split'] == 'train'}),
        'probe_val_slides': sorted({r['slide_id'] for r in probe_samples if r['split'] == 'val'}),
        'visualization_count': len(visualizations), 'thresholds': list(THRESHOLDS), 'budgets': list(BUDGETS),
        'physical_mpp_available': False, 'test_used': False,
    }
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    write_summary(survival, slide_rows, probe_results, budget, provenance)
    print(json.dumps({'status': 'completed', 'out': str(OUT), 'gt_survival': len(survival),
                      'candidate_val_rows': len(candidates), 'probe_samples': len(probe_samples),
                      'visualizations': len(visualizations)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
