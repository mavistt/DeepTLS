from __future__ import annotations

import argparse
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
import torch.nn.functional as F

ROOT = Path('/data2/lyt/TLS_Detection_Starter')
REPO = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-route-b-abmil-20261130'
ORIG_MANIFEST = ROOT / 'experiments/diagnostics/region_augmented_gated_abmil_20261130/region_augmented_train_manifest.csv'
REGION_CONFIG = ROOT / 'experiments/diagnostics/region_augmented_gated_abmil_20261130/region_augmented_config.json'
RAW_ROOT = ROOT / 'experiments/fcos_adapter_repair_v1/route_b_abmil_pilot_20261130/candidate_cache'
REGION_CKPT = ROOT / 'experiments/fcos_adapter_repair_v1/region_augmented_gated_abmil_training_20261130/checkpoints/best.pt'
STAGE2_CKPT = ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/abmil_optimization_20261128_v3/stage2_bag_augmentation/checkpoints/best.pt'
VAL_MANIFEST = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_candidate_finalization_20261130_v7/final_candidate_manifest.csv'
OUT = ROOT / 'experiments/fcos_adapter_repair_v1/binary_gated_abmil_20261130'
REPORT = REPO / 'reports/diagnostics/binary_gated_abmil_20261130'
M1_PRED = REPO / 'reports/diagnostics/joint_fcos_e4_abmil_audit_20261130/abmil_candidate_predictions.csv'
REGION_PRED = REPO / 'reports/diagnostics/region_augmented_gated_abmil_training_20261130/validation_predictions.csv'

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/scripts'))
from tlsdet.feature_io import load_patch_data  # noqa: E402
from tlsdet.model import TLSCandidateMIL  # noqa: E402
from build_mil_dataset_e11 import candidate_label  # noqa: E402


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
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(spec: str) -> torch.device:
    if spec.startswith('cuda'):
        if not torch.cuda.is_available():
            raise RuntimeError(f'CUDA unavailable; refusing CPU fallback for {spec}')
        device = torch.device(spec)
        idx = 0 if device.index is None else int(device.index)
        if idx >= torch.cuda.device_count():
            raise RuntimeError(f'{spec} requested, only {torch.cuda.device_count()} CUDA devices visible')
        torch.cuda.set_device(idx)
        return device
    if spec == 'cpu':
        return torch.device('cpu')
    raise ValueError(f'unsupported device: {spec}')


def write_csv(path: Path, rows: list[dict]) -> None:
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


def read_coords(path: Path) -> tuple[np.ndarray, float]:
    with h5py.File(path, 'r') as h:
        ds = h['coords']
        coords = np.asarray(ds, dtype=np.float32)
        patch = float(ds.attrs.get('patch_size', 256.0))
        down = float(np.asarray(ds.attrs.get('downsample', (1.0,))).reshape(-1)[0])
    return coords + patch * down / 2.0, patch * down


def point_counts(points: np.ndarray, poly: list[tuple[float, float]]) -> int:
    if len(points) == 0 or not poly:
        return 0
    q = np.asarray(poly, dtype=np.float32)
    x1, y1 = q.min(axis=0)
    x2, y2 = q.max(axis=0)
    mask = (points[:, 0] >= x1) & (points[:, 0] <= x2) & (points[:, 1] >= y1) & (points[:, 1] <= y2)
    ids = np.flatnonzero(mask)
    if not len(ids):
        return 0
    x = points[ids, 0][:, None]
    y = points[ids, 1][:, None]
    xi, yi = q[:, 0][None, :], q[:, 1][None, :]
    xj, yj = np.roll(q[:, 0], 1)[None, :], np.roll(q[:, 1], 1)[None, :]
    dy = yj - yi
    crossings = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / np.where(dy == 0, 1e-30, dy) + xi)
    return int(np.count_nonzero(np.count_nonzero(crossings, axis=1) % 2))


def load_slides(split: str) -> dict[str, dict]:
    slides: dict[str, dict] = {}
    for path in sorted((RAW_ROOT / split).glob('*.pt')):
        x = torch.load(path, map_location='cpu', weights_only=False)
        centers, patch = read_coords(Path(x['coords_path']))
        x['_centers'] = centers
        x['_patch_size'] = patch
        x['_gt_by_id'] = {int(g['gt_id']): g for g in x.get('gt', [])}
        slides[str(x['slide_id'])] = x
    return slides


def parse_ids(value: str | list[int]) -> list[int]:
    if isinstance(value, list):
        return [int(x) for x in value]
    return [int(x) for x in json.loads(value)]


def bag_geometry(row: dict, slide: dict) -> dict:
    ids = parse_ids(row['bag_indices'])
    centers = slide['_centers']
    valid = [i for i in ids if 0 <= i < len(centers)]
    pts = centers[valid] if valid else np.zeros((0, 2), dtype=np.float32)
    target = slide['_gt_by_id'].get(int(row['gt_id'])) if str(row.get('gt_id', '')).strip() else None
    target_count = point_counts(pts, target['points']) if target else 0
    any_count = 0
    other_count = 0
    other_classes: Counter[str] = Counter()
    for gt in slide.get('gt', []):
        n = point_counts(pts, gt['points'])
        if n:
            any_count += n
            if target is None or int(gt['gt_id']) != int(row['gt_id']):
                other_count += n
                other_classes[str(gt['class_id'])] += n
    return {
        'valid_bag_indices': valid,
        'target_support_count_recomputed': int(target_count),
        'target_support_ratio_recomputed': float(target_count / max(len(valid), 1)),
        'any_gt_polygon_patch_count': int(any_count),
        'other_gt_polygon_patch_count_recomputed': int(other_count),
        'other_gt_classes_recomputed': json.dumps(dict(other_classes), sort_keys=True),
        'background_polygon_contaminated': int(target is None and any_count > 0),
    }


def build_binary_manifest(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    slides = load_slides('train')
    config = json.loads(REGION_CONFIG.read_text(encoding='utf-8'))
    q = config['quality_thresholds']
    min_count = int(q['min_target_polygon_patch_count'])
    min_ratio = float(q['min_target_polygon_patch_ratio'])
    original = list(csv.DictReader(ORIG_MANIFEST.open(encoding='utf-8', newline='')))
    rows: list[dict] = []
    exclusion: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    gt_keys: set[tuple[str, str]] = set()
    recovered: list[dict] = []
    contaminated: list[dict] = []
    quality_rows: list[dict] = []
    for row in original:
        sid = str(row['slide_id'])
        if sid not in slides:
            raise KeyError(f'missing Train cache for {sid}')
        geom = bag_geometry(row, slides[sid])
        target_ok = geom['target_support_count_recomputed'] >= min_count and geom['target_support_ratio_recomputed'] >= min_ratio
        label = int(row['label'])
        use = 0
        binary_label = ''
        binary_name = 'Ignore'
        reason = ''
        binary_source = row['source']
        if label in (1, 2):
            if target_ok and (row['training_use'] == '1' and row['uncertain'] == '0' or row['cross_class_ambiguous'] == '1'):
                use = 1
                binary_label = '1'
                binary_name = 'TLS'
                if row['cross_class_ambiguous'] == '1' and not (row['training_use'] == '1' and row['uncertain'] == '0'):
                    binary_source = 'recovered_cross_class_positive'
                    recovered.append(row)
                gt_keys.add((sid, str(row['gt_id'])))
            else:
                reason = 'positive_support_below_quality_gate' if not target_ok else 'uncertain_positive_not_recoverable'
                exclusion[reason] += 1
        elif row['uncertain'] == '1':
            reason = 'uncertain_background'
            exclusion[reason] += 1
        elif row['training_use'] == '1':
            if geom['background_polygon_contaminated']:
                reason = 'background_contains_gt_polygon_patch'
                exclusion[reason] += 1
                contaminated.append(row)
            else:
                use = 1
                binary_label = '0'
                binary_name = 'Background'
        else:
            reason = 'original_background_not_training_use'
            exclusion[reason] += 1
        new = dict(row)
        new.update({
            'binary_label': binary_label,
            'binary_label_name': binary_name,
            'binary_training_use': str(use),
            'binary_ignore': str(int(not use)),
            'binary_exclusion_reason': reason,
            'binary_source': binary_source,
            **{k: str(v) for k, v in geom.items() if k != 'valid_bag_indices'},
        })
        rows.append(new)
        quality_rows.append({
            'slide_id': sid, 'gt_id': row['gt_id'], 'proposal_id': row['proposal_id'], 'source': binary_source,
            'original_label': row['label_name'], 'binary_label_name': binary_name, 'binary_training_use': use,
            'bag_size': row['bag_size'], 'target_support_count': geom['target_support_count_recomputed'],
            'target_support_ratio': geom['target_support_ratio_recomputed'],
            'any_gt_polygon_patch_count': geom['any_gt_polygon_patch_count'],
            'background_polygon_contaminated': geom['background_polygon_contaminated'],
            'other_gt_polygon_patch_count': geom['other_gt_polygon_patch_count_recomputed'],
            'other_gt_classes': geom['other_gt_classes_recomputed'], 'exclusion_reason': reason,
        })
        source_counts[(binary_source, binary_name, str(use))] += 1
    write_csv(out / 'binary_train_manifest.csv', rows)
    write_csv(out / 'binary_bag_quality.csv', quality_rows)
    train_rows = [r for r in rows if r['binary_training_use'] == '1']
    distribution = [
        {'metric': 'original_manifest_rows', 'value': len(original)},
        {'metric': 'binary_training_rows', 'value': len(train_rows)},
        {'metric': 'binary_tls_rows', 'value': sum(r['binary_label'] == '1' for r in train_rows)},
        {'metric': 'binary_background_rows', 'value': sum(r['binary_label'] == '0' for r in train_rows)},
        {'metric': 'recovered_cross_class_positive_rows', 'value': len(recovered)},
        {'metric': 'contaminated_background_excluded', 'value': len(contaminated)},
        {'metric': 'unique_positive_gt', 'value': len(gt_keys)},
        {'metric': 'ignore_rows', 'value': sum(r['binary_ignore'] == '1' for r in rows)},
    ]
    for name in ('TLS', 'Background', 'Ignore'):
        distribution.append({'metric': f'{name}_rows_all_manifest', 'value': sum(r['binary_label_name'] == name for r in rows)})
    for source in sorted({r['binary_source'] for r in rows}):
        distribution.append({'metric': f'source_{source}_training_rows', 'value': sum(r['binary_training_use'] == '1' and r['binary_source'] == source for r in rows)})
    write_csv(out / 'binary_label_distribution.csv', distribution)
    write_csv(out / 'excluded_samples_breakdown.csv', [{'reason': k, 'count': v} for k, v in sorted(exclusion.items())])
    wsi_rows = []
    for sid in sorted(slides):
        rr = [r for r in train_rows if r['slide_id'] == sid]
        wsi_rows.append({'slide_id': sid, 'TLS': sum(r['binary_label'] == '1' for r in rr), 'Background': sum(r['binary_label'] == '0' for r in rr), 'recovered_positive': sum(r['binary_source'] == 'recovered_cross_class_positive' for r in rr)})
    write_csv(out / 'binary_wsi_distribution.csv', wsi_rows)
    summary = {
        'original_manifest_rows': len(original), 'binary_training_rows': len(train_rows),
        'tls_rows': sum(r['binary_label'] == '1' for r in train_rows), 'background_rows': sum(r['binary_label'] == '0' for r in train_rows),
        'recovered_cross_class_positive_rows': len(recovered), 'contaminated_background_excluded': len(contaminated),
        'unique_positive_gt': len(gt_keys), 'gt_without_usable_positive': sum(1 for sid in slides for g in slides[sid].get('gt', []) if (sid, str(g['gt_id'])) not in gt_keys),
        'ignore_rows': sum(r['binary_ignore'] == '1' for r in rows), 'quality_gate': {'min_count': min_count, 'min_ratio': min_ratio},
        'background_contamination_rule': 'any Bag patch center inside any Train GT Polygon; candidate center is not used as a safety shortcut',
        'test_used': False, 'validation_used_for_construction': False,
    }
    (out / 'binary_manifest_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    report = [
        '# Binary Gated ABMIL Manifest Audit', '',
        '## Frozen scope', '',
        '- Train-only Split V2 construction; Validation and Test were not used to build labels.',
        '- FCOS, H-Optimus Features, Coordinates and the original Region-Augmented Manifest remain unchanged.',
        '- Candidate center location was not required to be inside a Polygon for cross-class Positive recovery.', '',
        '## Counts', '',
        f'- Original rows: **{len(original)}**', f'- Binary training rows: **{len(train_rows)}**',
        f'- TLS: **{summary["tls_rows"]}**; Background: **{summary["background_rows"]}**; Ignore: **{summary["ignore_rows"]}**',
        f'- Recovered cross-class ambiguous Positive: **{len(recovered)}**', f'- Contaminated Background excluded: **{len(contaminated)}**',
        f'- Unique Positive GT: **{len(gt_keys)}**', '',
        '## Rules', '',
        f'- Positive support gate: target polygon patch count >= {min_count} and target polygon patch ratio >= {min_ratio:.6f}.',
        '- Cross-class ambiguity is ignored for Binary TLS/Background when the Positive support gate passes.',
        '- Background is excluded if any Bag patch center lies inside any annotated TLS Polygon; center-outside alone is insufficient.',
        '- Uncertain backgrounds and support-failing Positives remain in the manifest as Ignore and do not enter supervision.', '',
        '## Decision', '',
        '- **PASS WITH WARNINGS**: the binary manifest is structurally ready if all downstream Bag index checks pass. The recovered positives and contaminated-background counts must be included in the training provenance.',
    ]
    (out / 'binary_manifest_audit.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    return summary


class BinaryBagDataset:
    def __init__(self, manifest: Path, slides: dict[str, dict]):
        all_rows = list(csv.DictReader(manifest.open(encoding='utf-8', newline='')))
        self.rows = [r for r in all_rows if r['binary_training_use'] == '1']
        self.slides = slides
        self.features_cache: dict[str, torch.Tensor] = {}
        self.groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
        self.background: list[dict] = []
        for row in self.rows:
            row['binary_label'] = int(row['binary_label'])
            if row['binary_label'] == 1:
                self.groups[(row['slide_id'], row['gt_id'])].append(row)
            else:
                self.background.append(row)
        if not self.groups or not self.background:
            raise RuntimeError('binary manifest has no usable positive GT groups or clean backgrounds')

    def features(self, sid: str) -> torch.Tensor:
        if sid not in self.features_cache:
            slide = self.slides[sid]
            pd = load_patch_data(Path(slide['feature_path']), Path(slide['coords_path']))
            if tuple(pd.features.shape[1:]) != (1536,):
                raise ValueError(f'{sid}: expected [N,1536], got {tuple(pd.features.shape)}')
            self.features_cache[sid] = pd.features.float().contiguous()
        return self.features_cache[sid]

    def bag(self, row: dict, augment: bool = False) -> torch.Tensor:
        feats = self.features(row['slide_id'])
        ids = torch.tensor(parse_ids(row['bag_indices']), dtype=torch.long)
        if len(ids) == 0 or int(ids.min()) < 0 or int(ids.max()) >= len(feats):
            raise IndexError(f'invalid Bag indices: {row["slide_id"]}/{row["proposal_id"]}')
        if int(row['bag_size']) != len(ids):
            raise ValueError(f'Bag size mismatch: {row["slide_id"]}/{row["proposal_id"]}')
        if augment and len(ids) >= 16:
            keep = max(4, int(round(len(ids) * 0.90)))
            ids = ids[torch.randperm(len(ids))[:keep]]
        return feats.index_select(0, ids).contiguous()

    def validate(self) -> tuple[list[dict], Counter]:
        audit = []
        errors: Counter[str] = Counter()
        for row in self.rows:
            status = 'PASS'
            err = ''
            try:
                bag = self.bag(row, augment=False)
                if not torch.isfinite(bag).all():
                    raise ValueError('NaN/Inf Feature')
            except Exception as exc:  # noqa: BLE001
                status = 'ERROR'
                err = f'{type(exc).__name__}: {exc}'
                errors[err] += 1
            audit.append({'slide_id': row['slide_id'], 'proposal_id': row['proposal_id'], 'binary_label': row['binary_label'], 'status': status, 'error': err})
        return audit, errors

    def epoch_rows(self, seed: int, hard_pool: list[dict] | None = None) -> list[dict]:
        rng = random.Random(seed)
        keys = list(self.groups)
        rng.shuffle(keys)
        n = min(len(keys), len(self.background))
        n = (n // 32) * 32
        keys = keys[:n]
        positive = [rng.choice(self.groups[k]) for k in keys]
        if hard_pool is None:
            background = [rng.choice(self.background) for _ in range(n)]
        else:
            hard = hard_pool or self.background[:1]
            regular = self.background
            background = []
            for _ in range(n):
                pool = hard if rng.random() < 0.25 else regular
                background.append(rng.choice(pool))
        result = []
        for i in range(0, n, 32):
            result.extend(positive[i:i + 32])
            result.extend(background[i:i + 32])
        return result


def ragged_forward(model: TLSCandidateMIL, bags: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    sizes = torch.tensor([len(b) for b in bags], dtype=torch.long, device=device)
    feats = torch.cat(bags, dim=0).to(device)
    ids = torch.repeat_interleave(torch.arange(len(bags), device=device), sizes)
    return model.forward_ragged(feats, ids, len(bags)).class_logits


def load_binary_model(device: torch.device, init_ckpt: Path) -> TLSCandidateMIL:
    model = TLSCandidateMIL(1536, 256, 128, 2, 0.10).to(device)
    checkpoint = torch.load(init_ckpt, map_location='cpu', weights_only=False)
    state = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
    current = model.state_dict()
    shared = {k: v for k, v in state.items() if k in current and tuple(v.shape) == tuple(current[k].shape) and not k.startswith('classifier.')}
    model.load_state_dict(shared, strict=False)
    missing = sorted(set(current) - set(shared))
    if sorted(k for k in current if k.startswith('encoder.') or k.startswith('attention.')) != sorted(k for k in shared if k.startswith('encoder.') or k.startswith('attention.')):
        raise RuntimeError('encoder/attention were not fully restored from initialization checkpoint')
    model._binary_init_missing = missing
    return model


def load_validation_records(slides: dict[str, dict]) -> list[dict]:
    rows = list(csv.DictReader(VAL_MANIFEST.open(encoding='utf-8', newline='')))
    records = []
    for row in rows:
        sid = str(row['slide_id'])
        if sid not in slides:
            raise KeyError(f'missing Validation cache slide {sid}')
        if 'derived' in row.get('candidate_source', '').lower() or 'gt' in row.get('candidate_source', '').lower():
            raise RuntimeError(f'GT-derived Validation candidate found: {row}')
        c = next((x for x in slides[sid]['candidates'] if int(x['candidate_id']) == int(row['candidate_id'])), None)
        if c is None:
            raise KeyError(f'missing candidate {sid}/{row["candidate_id"]}')
        records.append({'slide_id': sid, 'candidate_id': int(row['candidate_id']), 'bag_indices': row['bag_indices'], 'bag_size': int(row['bag_size']), 'center': [float(row['center_x']), float(row['center_y'])], 'native_score': float(row['native_score']), 'label': int(c.get('label', 0) > 0), 'gt': slides[sid].get('gt', []), 'patch_size': float(slides[sid]['_patch_size'])})
    if len(records) != 1964 or len({r['slide_id'] for r in records}) != 57 or sum(len(x.get('gt', [])) for x in slides.values()) != 549:
        raise RuntimeError('Validation precondition mismatch')
    return records


def load_record_bag(row: dict, slides: dict[str, dict], feature_cache: dict[str, torch.Tensor]) -> torch.Tensor:
    sid = row['slide_id']
    if sid not in feature_cache:
        pd = load_patch_data(Path(slides[sid]['feature_path']), Path(slides[sid]['coords_path']))
        feature_cache[sid] = pd.features.float().contiguous()
    feats = feature_cache[sid]
    ids = torch.tensor(parse_ids(row['bag_indices']), dtype=torch.long)
    if len(ids) == 0 or int(ids.min()) < 0 or int(ids.max()) >= len(feats) or int(row['bag_size']) != len(ids):
        raise ValueError(f'Validation Bag invalid: {sid}/{row["candidate_id"]}')
    return feats.index_select(0, ids).contiguous()


def evaluate_candidates(model: TLSCandidateMIL, records: list[dict], slides: dict[str, dict], device: torch.device) -> list[dict]:
    model.eval()
    cache: dict[str, torch.Tensor] = {}
    out = []
    with torch.inference_mode():
        for start in range(0, len(records), 64):
            batch = records[start:start + 64]
            logits = ragged_forward(model, [load_record_bag(r, slides, cache) for r in batch], device)
            probs = logits.softmax(dim=1)[:, 1].cpu().tolist()
            for r, p in zip(batch, probs):
                out.append({'slide_id': r['slide_id'], 'candidate_id': r['candidate_id'], 'label': r['label'], 'p_tls': float(p), 'native_score': r['native_score'], 'center': r['center']})
    return out


def auc_metrics(outputs: list[dict]) -> tuple[float | None, float | None]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = [x['label'] for x in outputs]
    p = [x['p_tls'] for x in outputs]
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def binary_system_metrics(outputs: list[dict], slides: dict[str, dict], threshold: float) -> tuple[dict, list[dict]]:
    by_sid = defaultdict(list)
    for x in outputs:
        if x['p_tls'] >= threshold:
            by_sid[x['slide_id']].append(x)
    per = []
    tp = fp = fn = 0
    for sid, slide in slides.items():
        gt = slide.get('gt', [])
        used: set[int] = set()
        chosen = sorted(by_sid.get(sid, []), key=lambda x: -x['p_tls'])
        local_tp = local_fp = 0
        matched = []
        for cand in chosen:
            candidates = [(math.dist(cand['center'], g['center']), i) for i, g in enumerate(gt) if i not in used]
            if candidates:
                dist, idx = min(candidates)
                if dist <= 2.0 * float(slide['_patch_size']):
                    used.add(idx); local_tp += 1; matched.append((cand, idx, dist))
                    continue
            local_fp += 1
        local_fn = len(gt) - len(used)
        tp += local_tp; fp += local_fp; fn += local_fn
        per.append({'slide_id': sid, 'gt_count': len(gt), 'pred_count': len(chosen), 'tp': local_tp, 'fp': local_fp, 'fn': local_fn, 'primary_true': sum(int(g['class_id']) == 1 for g in gt), 'secondary_true': sum(int(g['class_id']) == 2 for g in gt), 'matched_gt_indices': json.dumps([m[1] for m in matched]), 'primary_pred': '', 'secondary_pred': '', 'total_count_abs_error': abs(len(gt) - len(chosen))})
    n = max(len(slides), 1)
    precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1); f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    mae = float(np.mean([r['total_count_abs_error'] for r in per]))
    return {'threshold': float(threshold), 'gt_total': tp + fn, 'pred_total': tp + fp, 'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall, 'f1': f1, 'fp_per_wsi': fp / n, 'total_count_mae': mae}, per


def threshold_sweep(outputs: list[dict], slides: dict[str, dict]) -> tuple[dict, list[dict], list[dict]]:
    rows = []
    for t in [round(x, 2) for x in np.arange(.05, .951, .01)]:
        metric, _ = binary_system_metrics(outputs, slides, t)
        try:
            auroc, auprc = auc_metrics(outputs)
        except Exception:
            auroc = auprc = None
        rows.append({**metric, 'auroc': auroc, 'auprc': auprc})
    best = max(rows, key=lambda x: (x['f1'], x['recall'], -x['fp_per_wsi']))
    metric, per = binary_system_metrics(outputs, slides, best['threshold'])
    return best, rows, per


def train_one_phase(dataset: BinaryBagDataset, val_records: list[dict], val_slides: dict[str, dict], device: torch.device, seed: int, phase: str, init_ckpt: Path, max_epochs: int, patience: int, lr: float, out: Path, hard_pool: list[dict] | None = None) -> dict:
    seed_all(seed)
    phase_dir = out / f'seed_{seed}' / phase
    (phase_dir / 'checkpoints').mkdir(parents=True, exist_ok=True)
    model = load_binary_model(device, init_ckpt)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history = []
    best_score = -1.0
    stale = 0
    for epoch in range(1, max_epochs + 1):
        rows = dataset.epoch_rows(seed * 1000 + epoch, hard_pool)
        model.train(); total = 0.0; seen = 0
        for start in range(0, len(rows), 64):
            batch = rows[start:start + 64]
            logits = ragged_forward(model, [dataset.bag(r, augment=True) for r in batch], device)
            labels = torch.tensor([r['binary_label'] for r in batch], dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
            total += float(loss.detach()) * len(batch); seen += len(batch)
        val_out = evaluate_candidates(model, val_records, val_slides, device)
        best, sweep, per = threshold_sweep(val_out, val_slides)
        auroc, auprc = auc_metrics(val_out)
        row = {'epoch': epoch, 'train_loss': total / max(seen, 1), 'val_auroc': auroc, 'val_auprc': auprc, 'val_system_f1': best['f1'], 'val_precision': best['precision'], 'val_recall': best['recall'], 'val_fp_per_wsi': best['fp_per_wsi'], 'val_total_count_mae': best['total_count_mae'], 'val_threshold': best['threshold'], 'n_train_rows': len(rows)}
        history.append(row)
        payload = {'model': model.state_dict(), 'optimizer': opt.state_dict(), 'epoch': epoch, 'history': history, 'seed': seed, 'phase': phase, 'init': str(init_ckpt)}
        torch.save(payload, phase_dir / 'checkpoints/last.pt')
        if best['f1'] > best_score + 1e-8:
            best_score = best['f1']; stale = 0; torch.save(payload, phase_dir / 'checkpoints/best.pt')
        else:
            stale += 1
        write_csv(phase_dir / 'threshold_sweep.csv', sweep)
        print(json.dumps({'seed': seed, 'phase': phase, **row}, ensure_ascii=False), flush=True)
        if stale >= patience:
            break
    best_ck = torch.load(phase_dir / 'checkpoints/best.pt', map_location=device, weights_only=False)
    model.load_state_dict(best_ck['model'], strict=True)
    final_out = evaluate_candidates(model, val_records, val_slides, device)
    selected, sweep, per = threshold_sweep(final_out, val_slides)
    write_csv(phase_dir / 'training_history.csv', history)
    write_csv(phase_dir / 'per_wsi_metrics.csv', per)
    (phase_dir / 'binary_system_metrics.json').write_text(json.dumps(selected, indent=2), encoding='utf-8')
    write_csv(phase_dir / 'validation_predictions.csv', final_out)
    return {'model': model, 'checkpoint': phase_dir / 'checkpoints/best.pt', 'best_epoch': best_ck['epoch'], 'phase': phase, 'metrics': selected, 'history': history, 'predictions': final_out, 'threshold_sweep': sweep, 'per_wsi': per}


def mine_hard_negatives(dataset: BinaryBagDataset, model: TLSCandidateMIL, device: torch.device, out: Path) -> list[dict]:
    model.eval(); rows = []
    with torch.inference_mode():
        for start in range(0, len(dataset.background), 64):
            batch = dataset.background[start:start + 64]
            p = model(dataset.bag(batch[0]) if False else []) if False else None
            logits = ragged_forward(model, [dataset.bag(r, augment=False) for r in batch], device)
            probs = logits.softmax(dim=1)[:, 1].cpu().tolist()
            for r, score in zip(batch, probs):
                rows.append({'slide_id': r['slide_id'], 'proposal_id': r['proposal_id'], 'candidate_id': r['candidate_id'], 'binary_p_tls': float(score), 'source': r['binary_source'], 'bag_size': r['bag_size'], 'binary_label': 0})
    rows.sort(key=lambda x: -x['binary_p_tls'])
    take = max(1, int(math.ceil(0.20 * len(rows))))
    selected = rows[:take]
    write_csv(out / 'hard_negative_pool.csv', selected)
    (out / 'hard_negative_summary.json').write_text(json.dumps({'clean_background_total': len(rows), 'selected_top_20_percent': len(selected), 'fraction': len(selected) / max(len(rows), 1), 'source_train_only': True, 'polygon_contamination_preexcluded': True, 'test_used': False}, indent=2), encoding='utf-8')
    return [next(r for r in dataset.background if r['proposal_id'] == x['proposal_id'] and r['slide_id'] == x['slide_id']) for x in selected]


def region_predictions() -> dict[tuple[str, int], dict]:
    if not REGION_PRED.exists():
        return {}
    out = {}
    for r in csv.DictReader(REGION_PRED.open(encoding='utf-8', newline='')):
        out[(r['slide_id'], int(r['candidate_id']))] = {'p_tls': float(r['p_tls']), 'p_primary': float(r['p_primary']), 'p_secondary': float(r['p_secondary'])}
    return out


def m1_predictions() -> dict[tuple[str, int], float]:
    if not M1_PRED.exists():
        return {}
    out = {}
    for r in csv.DictReader(M1_PRED.open(encoding='utf-8', newline='')):
        out[(r['WSI_ID'], int(r['Candidate_ID']))] = float(r['M1_P_TLS'])
    return out


def cascade_metrics(binary_out: list[dict], region_map: dict[tuple[str, int], dict], val_slides: dict[str, dict], threshold: float) -> dict:
    accepted = []
    for r in binary_out:
        if r['p_tls'] >= threshold:
            sub = region_map.get((r['slide_id'], r['candidate_id']), {'p_primary': .5, 'p_secondary': .5})
            denom = max(sub['p_primary'] + sub['p_secondary'], 1e-12)
            pred_sub = 1 if sub['p_primary'] >= sub['p_secondary'] else 2
            accepted.append({**r, 'pred_subtype': pred_sub, 'p_primary_given_tls': sub['p_primary'] / denom, 'p_secondary_given_tls': sub['p_secondary'] / denom})
    by_sid = defaultdict(list)
    for r in accepted:
        by_sid[r['slide_id']].append(r)
    tp = fp = fn = subtype_correct = subtype_total = 0
    per = []
    for sid, slide in val_slides.items():
        used = set(); chosen = sorted(by_sid.get(sid, []), key=lambda x: -x['p_tls']); local_tp = local_fp = 0; p1 = p2 = 0; gt1 = gt2 = 0
        for g in slide.get('gt', []):
            if int(g['class_id']) == 1: gt1 += 1
            else: gt2 += 1
        for r in chosen:
            options = [(math.dist(r['center'], g['center']), i, int(g['class_id'])) for i, g in enumerate(slide.get('gt', [])) if i not in used]
            if options:
                dist, i, gt_class = min(options)
                if dist <= 2.0 * float(slide['_patch_size']):
                    used.add(i); local_tp += 1; subtype_total += 1; subtype_correct += int(r['pred_subtype'] == gt_class)
                    p1 += int(r['pred_subtype'] == 1); p2 += int(r['pred_subtype'] == 2); continue
            local_fp += 1; p1 += int(r['pred_subtype'] == 1); p2 += int(r['pred_subtype'] == 2)
        local_fn = len(slide.get('gt', [])) - len(used); tp += local_tp; fp += local_fp; fn += local_fn
        per.append({'slide_id': sid, 'gt_total': len(slide.get('gt', [])), 'pred_total': len(chosen), 'tp': local_tp, 'fp': local_fp, 'fn': local_fn, 'primary_true': gt1, 'secondary_true': gt2, 'primary_pred': p1, 'secondary_pred': p2, 'primary_count_abs_error': abs(gt1 - p1), 'secondary_count_abs_error': abs(gt2 - p2), 'total_count_abs_error': abs(len(slide.get('gt', [])) - len(chosen))})
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1); f = 2 * p * r / max(p + r, 1e-12)
    return {'threshold': threshold, 'tp': tp, 'fp': fp, 'fn': fn, 'precision': p, 'recall': r, 'f1': f, 'fp_per_wsi': fp / max(len(val_slides), 1), 'conditional_primary_secondary_accuracy': subtype_correct / max(subtype_total, 1), 'primary_count_mae': float(np.mean([x['primary_count_abs_error'] for x in per])), 'secondary_count_mae': float(np.mean([x['secondary_count_abs_error'] for x in per])), 'total_count_mae': float(np.mean([x['total_count_abs_error'] for x in per]))}


def compare_frozen_methods(val_records: list[dict], val_slides: dict[str, dict], binary_ensemble: list[dict], binary_threshold: float, out: Path) -> list[dict]:
    region_map = region_predictions(); m1_map = m1_predictions()
    methods = []
    score_sets = [('Binary Ensemble', {(r['slide_id'], r['candidate_id']): r['p_tls'] for r in binary_ensemble}), ('Region-Augmented 3-class', {(k[0], k[1]): v['p_tls'] for k, v in region_map.items()}), ('M1', m1_map)]
    for name, score_map in score_sets:
        outputs = [{**r, 'p_tls': score_map[(r['slide_id'], r['candidate_id'])]} for r in val_records if (r['slide_id'], r['candidate_id']) in score_map]
        if not outputs:
            methods.append({'method': name, 'status': 'UNAVAILABLE'}); continue
        best, _, _ = threshold_sweep(outputs, val_slides)
        row = {'method': name, **best, 'candidate_count': len(outputs)}
        if name == 'Binary Ensemble':
            row['training_selected_threshold'] = binary_threshold
        methods.append(row)
    write_csv(out / 'final_method_comparison.csv', methods)
    return methods


def load_saved_phase(seed: int, phase: str, out: Path) -> dict | None:
    phase_dir = out / f'seed_{seed}' / phase
    pred_path = phase_dir / 'validation_predictions.csv'
    metric_path = phase_dir / 'binary_system_metrics.json'
    ckpt_path = phase_dir / 'checkpoints/best.pt'
    if not (pred_path.exists() and metric_path.exists() and ckpt_path.exists()):
        return None
    preds = []
    for r in csv.DictReader(pred_path.open(encoding='utf-8', newline='')):
        preds.append({'slide_id': r['slide_id'], 'candidate_id': int(r['candidate_id']), 'label': int(r['label']), 'p_tls': float(r['p_tls']), 'native_score': float(r['native_score']), 'center': ast.literal_eval(r['center']) if isinstance(r['center'], str) else r['center']})
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    return {'model': None, 'checkpoint': ckpt_path, 'best_epoch': int(ckpt.get('epoch', 0)), 'phase': phase, 'metrics': json.loads(metric_path.read_text(encoding='utf-8')), 'history': ckpt.get('history', []), 'predictions': preds, 'threshold_sweep': [], 'per_wsi': []}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['build', 'train'], default='build')
    ap.add_argument('--device', default='cuda:6')
    ap.add_argument('--seeds', default='42,43,44')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    if args.mode == 'build':
        summary = build_binary_manifest(OUT)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return
    device = resolve_device(args.device)
    seed_values = [int(x) for x in args.seeds.split(',') if x.strip()]
    train_slides = load_slides('train')
    val_slides = load_slides('val')
    manifest = OUT / 'binary_train_manifest.csv'
    if not manifest.exists():
        raise FileNotFoundError('Binary Manifest missing; run --mode build first')
    dataset = BinaryBagDataset(manifest, train_slides)
    audit, errors = dataset.validate()
    write_csv(OUT / 'binary_loader_audit.csv', audit)
    if errors:
        raise RuntimeError(f'Binary loader errors: {errors.most_common(5)}')
    val_records = load_validation_records(val_slides)
    if len(val_records) != 1964:
        raise RuntimeError('Validation candidate count is not 1964')
    seed_summary = []
    seed_predictions = []
    for seed in seed_values:
        p1 = load_saved_phase(seed, 'phase1', OUT)
        p2 = load_saved_phase(seed, 'phase2', OUT)
        if p1 is None:
            p1 = train_one_phase(dataset, val_records, val_slides, device, seed, 'phase1', REGION_CKPT if REGION_CKPT.exists() else STAGE2_CKPT, 10, 3, 1e-4, OUT)
        if p2 is None:
            hard_pool_path = OUT / f'seed_{seed}' / 'hard_negative_pool.csv'
            if p1['model'] is None:
                p1_model = load_binary_model(device, p1['checkpoint'])
                p1_model.eval()
            else:
                p1_model = p1['model']
            hard_pool = mine_hard_negatives(dataset, p1_model, device, OUT / f'seed_{seed}')
            p2 = train_one_phase(dataset, val_records, val_slides, device, seed, 'phase2', p1['checkpoint'], 5, 2, 5e-5, OUT, hard_pool)
        chosen = p2 if p2['metrics']['f1'] >= p1['metrics']['f1'] else p1
        seed_summary.append({'seed': seed, 'phase1_best_epoch': p1['best_epoch'], 'phase1_system_f1': p1['metrics']['f1'], 'phase1_precision': p1['metrics']['precision'], 'phase1_recall': p1['metrics']['recall'], 'phase1_auroc': auc_metrics(p1['predictions'])[0], 'phase1_auprc': auc_metrics(p1['predictions'])[1], 'phase2_best_epoch': p2['best_epoch'], 'phase2_system_f1': p2['metrics']['f1'], 'phase2_precision': p2['metrics']['precision'], 'phase2_recall': p2['metrics']['recall'], 'phase2_auroc': auc_metrics(p2['predictions'])[0], 'phase2_auprc': auc_metrics(p2['predictions'])[1], 'selected_phase': p2['phase'] if p2['metrics']['f1'] >= p1['metrics']['f1'] else p1['phase']})
        seed_predictions.append(chosen['predictions'])
    write_csv(OUT / 'seed_summary.csv', seed_summary)
    pred_maps = [{(r['slide_id'], r['candidate_id']): r for r in preds} for preds in seed_predictions]
    ensemble = []
    for r in val_records:
        vals = [m[(r['slide_id'], r['candidate_id'])]['p_tls'] for m in pred_maps]
        ensemble.append({'slide_id': r['slide_id'], 'candidate_id': r['candidate_id'], 'label': r['label'], 'native_score': r['native_score'], 'center': r['center'], 'p_tls': float(np.mean(vals)), 'seed_std': float(np.std(vals)), 'n_seeds': len(vals)})
    best, sweep, per = threshold_sweep(ensemble, val_slides)
    write_csv(OUT / 'threshold_sweep.csv', sweep); write_csv(OUT / 'per_wsi_metrics.csv', per); write_csv(OUT / 'validation_predictions.csv', ensemble)
    (OUT / 'candidate_metrics.json').write_text(json.dumps({'n': len(ensemble), 'auroc': auc_metrics(ensemble)[0], 'auprc': auc_metrics(ensemble)[1], 'seed_count': len(seed_values)}, indent=2), encoding='utf-8')
    (OUT / 'binary_system_metrics.json').write_text(json.dumps(best, indent=2), encoding='utf-8')
    region_map = region_predictions()
    cascade = cascade_metrics(ensemble, region_map, val_slides, best['threshold'])
    (OUT / 'subtype_cascade_metrics.json').write_text(json.dumps(cascade, indent=2), encoding='utf-8')
    comparison = compare_frozen_methods(val_records, val_slides, ensemble, best['threshold'], OUT)
    write_csv(REPORT / 'seed_summary.csv', seed_summary)
    for name in ('binary_manifest_audit.md', 'binary_manifest_summary.json', 'binary_label_distribution.csv', 'binary_bag_quality.csv', 'binary_wsi_distribution.csv', 'excluded_samples_breakdown.csv'):
        src = OUT / name
        if src.exists(): (REPORT / name).write_bytes(src.read_bytes())
    for name in ('candidate_metrics.json', 'binary_system_metrics.json', 'threshold_sweep.csv', 'per_wsi_metrics.csv', 'subtype_cascade_metrics.json', 'final_method_comparison.csv', 'validation_predictions.csv', 'hard_negative_pool.csv', 'hard_negative_summary.json'):
        src = OUT / name
        if src.exists(): (REPORT / name).write_bytes(src.read_bytes())
    (OUT / 'training_config.json').write_text(json.dumps({'model': 'TLSCandidateMIL binary', 'input_dim': 1536, 'hidden_dim': 256, 'attention_dim': 128, 'num_classes': 2, 'dropout': .10, 'init_checkpoint': str(REGION_CKPT if REGION_CKPT.exists() else STAGE2_CKPT), 'phases': {'phase1': {'lr': 1e-4, 'max_epochs': 10, 'patience': 3}, 'phase2': {'lr': 5e-5, 'max_epochs': 5, 'patience': 2}}, 'batch_size': 64, 'balanced_batch': '32 TLS + 32 Background', 'epoch_budget': 4096, 'patch_drop': '10% when K>=16, min 4', 'seeds': seed_values, 'hard_negative_fraction': .25, 'test_used': False, 'score_fusion': False}, indent=2), encoding='utf-8')
    (OUT / 'provenance.json').write_text(json.dumps({'manifest_sha256': sha256(manifest), 'original_manifest_sha256': sha256(ORIG_MANIFEST), 'region_checkpoint_sha256': sha256(REGION_CKPT) if REGION_CKPT.exists() else None, 'stage2_checkpoint_sha256': sha256(STAGE2_CKPT), 'validation_manifest_sha256': sha256(VAL_MANIFEST), 'test_used': False, 'validation_candidates': len(val_records), 'train_wsi': len(train_slides), 'seeds': seed_values, 'device': str(device), 'binary_center_rule': 'no center-inside-polygon requirement for recovered cross-class positives'}, indent=2), encoding='utf-8')
    (OUT / 'final_comparison.md').write_text('# Binary Gated ABMIL Final Comparison\n\n' + '\n'.join(f'- {k}: `{v}`' for k, v in best.items()) + '\n\n## Cascade\n\n' + '\n'.join(f'- {k}: `{v}`' for k, v in cascade.items()) + '\n\n## Frozen method comparison\n\n' + '\n'.join(f'- `{r}`' for r in comparison) + '\n', encoding='utf-8')
    for name in ('training_config.json', 'provenance.json', 'final_comparison.md'):
        (REPORT / name).write_bytes((OUT / name).read_bytes())
    print(json.dumps({'status': 'completed', 'device': str(device), 'binary_train_rows': len(dataset.rows), 'tls_rows': len([r for r in dataset.rows if r['binary_label'] == 1]), 'background_rows': len(dataset.background), 'ensemble': best, 'cascade': cascade, 'comparison': comparison}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
