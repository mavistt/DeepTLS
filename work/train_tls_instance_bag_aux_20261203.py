from __future__ import annotations

"""Train-only target audit and optimizer-step smoke test for TLS instance + Bag MIL.

This file deliberately does not implement a full training loop.  It validates the
data/target contract and runs one real optimizer step for the matched Bag-only and
Bag+Instance arms.  Validation/Test data are not loaded.
"""

import argparse
import copy
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import shapely
from shapely.geometry import Polygon, box
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path('/data2/lyt/TLS_Detection_Starter')
REPO = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-route-b-abmil-20261130'
RAW_ROOT = ROOT / 'experiments/fcos_adapter_repair_v1/route_b_abmil_pilot_20261130/candidate_cache'
BINARY_MANIFEST = ROOT / 'experiments/fcos_adapter_repair_v1/binary_gated_abmil_20261130/binary_train_manifest.csv'
WEAK_MANIFEST = REPO / 'reports/experiments/weak_positive_iteration_20261201/weak_positive_manifest.csv'
SPLIT_MANIFEST = ROOT / 'reports/dataset_split_v2/wsi_level_dataset_manifest.csv'
REGION_CKPT = ROOT / 'experiments/fcos_adapter_repair_v1/region_augmented_gated_abmil_training_20261130/checkpoints/best.pt'
OUT = ROOT / 'experiments/fcos_adapter_repair_v1/tls_instance_bag_aux_20261203_preflight_v2'
REPORT = REPO / 'reports/experiments/tls_instance_bag_aux_20261203_v2'
TRAIN_OUT = ROOT / 'experiments/fcos_adapter_repair_v1/tls_instance_bag_aux_20261203_seed42'
TRAIN_REPORT = REPO / 'reports/experiments/tls_instance_bag_aux_20261203_seed42'

INSTANCE_COVERAGE_THRESHOLD = 0.25
AMBIGUITY_RATIO_THRESHOLD = 0.50
SAFE_BACKGROUND_INSTANCE_WEIGHT = 0.25
WP50_WEAK_SAMPLE_WEIGHT = 0.50
EPS = 1e-6

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(REPO / 'work'))
import binary_gated_abmil_20261130 as binary  # noqa: E402
import tls_iteration_20261130 as old  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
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
        index = 0 if device.index is None else int(device.index)
        if index >= torch.cuda.device_count():
            raise RuntimeError(f'{spec} requested, only {torch.cuda.device_count()} devices visible')
        torch.cuda.set_device(index)
        return device
    if spec == 'cpu':
        return torch.device('cpu')
    raise ValueError(f'unsupported device: {spec}')


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def emit_csv(name: str, rows: list[dict]) -> None:
    write_csv(OUT / name, rows)
    write_csv(REPORT / name, rows)


def emit_json(name: str, payload: dict) -> None:
    for root in (OUT, REPORT):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')


def emit_text(name: str, text: str) -> None:
    for root in (OUT, REPORT):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')


def parse_ids(value: str | list[int]) -> list[int]:
    return binary.parse_ids(value)


def repair_polygon(points: list) -> shapely.Geometry:
    polygon = Polygon(points)
    if not polygon.is_valid:
        polygon = shapely.make_valid(polygon)
    if polygon.is_empty or polygon.area <= 0:
        return shapely.GeometryCollection()
    return polygon


def load_train_slides() -> dict[str, dict]:
    slides = binary.load_slides('train')
    if len(slides) != 195:
        raise RuntimeError(f'expected 195 Train raw-cache WSI, found {len(slides)}')
    return slides


def split_audit(train_slides: dict[str, dict]) -> dict:
    rows = read_csv(SPLIT_MANIFEST)
    train = [r for r in rows if r.get('v2_split') == 'train']
    val = [r for r in rows if r.get('v2_split') == 'val']
    if len(train) != 195 or len(val) != 57:
        raise RuntimeError(f'current Split V2 mismatch: train={len(train)}, val={len(val)}')
    train_ids = {str(r['slide_id']) for r in train}
    val_ids = {str(r['slide_id']) for r in val}
    cache_ids = set(train_slides)
    train_cases = {str(r['case_id']) for r in train}
    val_cases = {str(r['case_id']) for r in val}
    train_patients = {str(r['patient_id']) for r in train}
    val_patients = {str(r['patient_id']) for r in val}
    checks = {
        'train_manifest_rows': len(train),
        'val_manifest_rows': len(val),
        'train_cache_rows': len(cache_ids),
        'train_cache_matches_split': cache_ids == train_ids,
        'train_val_slide_disjoint': not train_ids.intersection(val_ids),
        'train_val_case_disjoint': not train_cases.intersection(val_cases),
        'train_val_patient_disjoint': not train_patients.intersection(val_patients),
        'test_rows_not_loaded': True,
        'test_labels_used': False,
        'test_feature_or_gt_loaded': False,
    }
    if not all(checks[key] for key in (
        'train_cache_matches_split', 'train_val_slide_disjoint',
        'train_val_case_disjoint', 'train_val_patient_disjoint',
    )):
        raise RuntimeError(f'Split V2 leakage or cache mismatch: {checks}')
    return {
        'checks': checks,
        'train_cases': len(train_cases),
        'val_cases': len(val_cases),
        'train_patients': len(train_patients),
        'val_patients': len(val_patients),
        'test_rows_present_in_metadata_only': sum(r.get('v2_split') == 'test' for r in rows),
    }


def load_manifests() -> tuple[list[dict], list[dict], dict]:
    all_binary = read_csv(BINARY_MANIFEST)
    base = [r for r in all_binary if r.get('binary_training_use') == '1']
    if not base:
        raise RuntimeError('binary manifest has no training rows')
    bad_labels = [r for r in base if r.get('binary_label') not in {'0', '1'}]
    if bad_labels:
        raise RuntimeError(f'binary manifest contains invalid training labels: {len(bad_labels)}')
    all_weak = read_csv(WEAK_MANIFEST)
    weak_pool = [
        r for r in all_weak
        if r.get('status') == 'conservative_weak'
        and r.get('source') == 'real_fcos_proposal'
        and r.get('binary_training_use') == '1'
    ]
    # The matched experiment uses exactly the historical WP50 pool.  GT-derived
    # weak rows remain auditable but are not silently introduced into sampling.
    info = {
        'binary_manifest_rows_all': len(all_binary),
        'binary_training_rows': len(base),
        'binary_training_positive_rows': sum(r['binary_label'] == '1' for r in base),
        'binary_training_background_rows': sum(r['binary_label'] == '0' for r in base),
        'binary_unique_positive_gt': len({(r['slide_id'], r['gt_id']) for r in base if r['binary_label'] == '1'}),
        'weak_manifest_rows_all': len(all_weak),
        'wp50_weak_pool_rows': len(weak_pool),
        'wp50_weak_pool_unique_gt': len({(r['slide_id'], r['gt_id']) for r in weak_pool}),
        'weak_gt_derived_rows_not_used_in_wp50_pool': sum(r.get('source') == 'gt_derived_proposal' for r in all_weak),
        'weak_pool_status': 'conservative_weak real_fcos_proposal only',
    }
    return base, weak_pool, info


def polygons_for_slide(slide: dict) -> dict[str, shapely.Geometry]:
    return {str(g['gt_id']): repair_polygon(g['points']) for g in slide.get('gt', [])}


def target_bundle(row: dict, slide: dict, polygons: dict[str, shapely.Geometry]) -> tuple[dict, dict]:
    ids = parse_ids(row['bag_indices'])
    centers = slide['_centers']
    invalid = [idx for idx in ids if idx < 0 or idx >= len(centers)]
    valid_ids = [idx for idx in ids if 0 <= idx < len(centers)]
    base = {
        'slide_id': str(row['slide_id']),
        'proposal_id': str(row['proposal_id']),
        'source': str(row.get('source', 'binary_base')),
        'pool_source': str(row.get('_pool_source', 'binary_base')),
        'binary_label': int(row.get('binary_label', '0')),
        'gt_id': str(row.get('gt_id', '')),
        'declared_bag_size': int(row.get('bag_size', len(ids))),
        'actual_bag_size': len(ids),
        'invalid_index_count': len(invalid),
    }
    if invalid or len(valid_ids) != len(ids) or base['declared_bag_size'] != len(ids) or not valid_ids:
        base.update({
            'status': 'ERROR_invalid_bag_indices_or_size',
            'target_patch_count': 0,
            'safe_negative_patch_count': 0,
            'ignored_patch_count': len(ids),
            'other_gt_count': 0,
            'other_gt_ids': '[]',
            'target_area_sum': 0.0,
            'target_union_coverage': 0.0,
            'target_max_patch_coverage': 0.0,
            'other_max_to_target_ratio': 0.0,
            'multi_gt_ambiguous': 0,
        })
        return base, {'status': base['status'], 'targets': np.zeros(len(ids), dtype=np.float32), 'weights': np.zeros(len(ids), dtype=np.float32), 'mask': np.zeros(len(ids), dtype=bool)}

    patch_extent = float(slide['_patch_size'])
    patch_area = patch_extent * patch_extent
    footprints = [
        box(float(centers[idx, 0] - patch_extent / 2), float(centers[idx, 1] - patch_extent / 2),
            float(centers[idx, 0] + patch_extent / 2), float(centers[idx, 1] + patch_extent / 2))
        for idx in valid_ids
    ]
    intersections: dict[str, np.ndarray] = {}
    for gid, polygon in polygons.items():
        if polygon.is_empty:
            continue
        intersections[gid] = np.asarray([
            float(fp.intersection(polygon).area / max(patch_area, EPS)) if fp.intersects(polygon) else 0.0
            for fp in footprints
        ], dtype=np.float32)

    label = base['binary_label']
    target_gid = base['gt_id'] if label == 1 else ''
    target_cov = intersections.get(target_gid, np.zeros(len(valid_ids), dtype=np.float32))
    target_area_sum = float(target_cov.sum() * patch_area)
    other_areas = {
        gid: float(cov.sum() * patch_area)
        for gid, cov in intersections.items()
        if gid != target_gid and float(cov.sum()) > EPS
    }
    other_ids = sorted(other_areas, key=lambda gid: -other_areas[gid])
    max_other_area = max(other_areas.values(), default=0.0)
    union = shapely.union_all(footprints)
    target_polygon = polygons.get(target_gid)
    union_coverage = float(union.intersection(target_polygon).area / max(target_polygon.area, EPS)) if target_polygon and not target_polygon.is_empty else 0.0
    other_ratio = max_other_area / max(target_area_sum, EPS) if label == 1 else 0.0
    any_overlap = any(float(cov.sum()) > EPS for cov in intersections.values())
    positive_mask = target_cov >= INSTANCE_COVERAGE_THRESHOLD
    multi_ambiguous = bool(label == 1 and target_area_sum > EPS and other_ratio >= AMBIGUITY_RATIO_THRESHOLD)

    if label == 1:
        if target_gid not in polygons or target_polygon is None or target_polygon.is_empty:
            status = 'ERROR_missing_or_invalid_target_polygon'
            supervised = np.zeros(len(valid_ids), dtype=bool)
            targets = np.zeros(len(valid_ids), dtype=np.float32)
            weights = np.zeros(len(valid_ids), dtype=np.float32)
        elif multi_ambiguous:
            status = 'positive_multi_gt_ambiguous'
            supervised = np.zeros(len(valid_ids), dtype=bool)
            targets = np.zeros(len(valid_ids), dtype=np.float32)
            weights = np.zeros(len(valid_ids), dtype=np.float32)
        elif target_area_sum <= EPS:
            status = 'positive_no_target_polygon_overlap'
            supervised = np.zeros(len(valid_ids), dtype=bool)
            targets = np.zeros(len(valid_ids), dtype=np.float32)
            weights = np.zeros(len(valid_ids), dtype=np.float32)
        elif not bool(positive_mask.any()):
            status = 'positive_support_below_0.25'
            supervised = np.zeros(len(valid_ids), dtype=bool)
            targets = np.zeros(len(valid_ids), dtype=np.float32)
            weights = np.zeros(len(valid_ids), dtype=np.float32)
        else:
            status = 'positive_supported'
            supervised = positive_mask
            targets = target_cov.copy()
            weights = supervised.astype(np.float32)
    elif any_overlap:
        status = 'background_polygon_overlap_ignored'
        supervised = np.zeros(len(valid_ids), dtype=bool)
        targets = np.zeros(len(valid_ids), dtype=np.float32)
        weights = np.zeros(len(valid_ids), dtype=np.float32)
    else:
        status = 'background_clean'
        supervised = np.ones(len(valid_ids), dtype=bool)
        targets = np.zeros(len(valid_ids), dtype=np.float32)
        weights = np.full(len(valid_ids), SAFE_BACKGROUND_INSTANCE_WEIGHT, dtype=np.float32)

    base.update({
        'status': status,
        'target_patch_count': int((status == 'positive_supported') and supervised.sum()),
        'safe_negative_patch_count': int((status == 'background_clean') and supervised.sum()),
        'ignored_patch_count': int(len(valid_ids) - supervised.sum()),
        'other_gt_count': len(other_ids),
        'other_gt_ids': json.dumps(other_ids),
        'target_area_sum': target_area_sum,
        'target_union_coverage': union_coverage,
        'target_max_patch_coverage': float(target_cov.max()) if len(target_cov) else 0.0,
        'other_max_to_target_ratio': float(other_ratio),
        'multi_gt_ambiguous': int(multi_ambiguous),
        'instance_supervised_patch_count': int(supervised.sum()),
        'instance_weight_sum': float(weights.sum()),
        'soft_target_mean': float(targets[supervised].mean()) if supervised.any() and label == 1 else 0.0,
    })
    return base, {'status': status, 'targets': targets, 'weights': weights, 'mask': supervised, 'valid_ids': valid_ids}


def audit_targets(train_slides: dict[str, dict], base_rows: list[dict], weak_pool: list[dict], manifest_info: dict, split_info: dict) -> tuple[list[dict], dict[tuple[str, str], dict], dict]:
    entries: dict[tuple[str, str], dict] = {}
    for pool_name, rows in (('binary_base', base_rows), ('wp50_weak_pool', weak_pool)):
        for row in rows:
            key = (str(row['slide_id']), str(row['proposal_id']))
            existing = entries.get(key)
            if existing is None:
                new = dict(row)
                new['_pool_source'] = pool_name
                entries[key] = new
            else:
                existing['_pool_source'] = f"{existing.get('_pool_source', '')}+{pool_name}"

    audit_rows: list[dict] = []
    target_map: dict[tuple[str, str], dict] = {}
    errors: Counter[str] = Counter()
    polygons_by_slide = {sid: polygons_for_slide(slide) for sid, slide in train_slides.items()}
    for row in entries.values():
        sid = str(row['slide_id'])
        if sid not in train_slides:
            raise RuntimeError(f'non-Train slide in target pool: {sid}')
        record, bundle = target_bundle(row, train_slides[sid], polygons_by_slide[sid])
        target_map[(sid, str(row['proposal_id']))] = bundle
        audit_rows.append(record)
        if str(record['status']).startswith('ERROR'):
            errors[record['status']] += 1
    audit_rows.sort(key=lambda r: (r['slide_id'], r['proposal_id']))
    emit_csv('instance_target_audit.csv', audit_rows)

    by_wsi: dict[str, list[dict]] = defaultdict(list)
    for row in audit_rows:
        by_wsi[row['slide_id']].append(row)
    wsi_rows = []
    for sid, rows in sorted(by_wsi.items()):
        wsi_rows.append({
            'slide_id': sid,
            'bag_rows': len(rows),
            'binary_base_rows': sum('binary_base' in r['pool_source'] for r in rows),
            'wp50_weak_pool_rows': sum('wp50_weak_pool' in r['pool_source'] for r in rows),
            'positive_bags': sum(r['binary_label'] == 1 for r in rows),
            'background_bags': sum(r['binary_label'] == 0 for r in rows),
            'supported_positive_bags': sum(r['status'] == 'positive_supported' for r in rows),
            'ambiguous_positive_bags': sum(r['status'] == 'positive_multi_gt_ambiguous' for r in rows),
            'positive_support_failure_bags': sum(r['status'] in {'positive_no_target_polygon_overlap', 'positive_support_below_0.25'} for r in rows),
            'clean_background_bags': sum(r['status'] == 'background_clean' for r in rows),
            'contaminated_background_bags': sum(r['status'] == 'background_polygon_overlap_ignored' for r in rows),
            'target_patch_count': sum(int(r['target_patch_count']) for r in rows),
            'safe_negative_patch_count': sum(int(r['safe_negative_patch_count']) for r in rows),
            'ignored_patch_count': sum(int(r['ignored_patch_count']) for r in rows),
            'mean_shared_support_proxy': float(np.mean([float(r['target_union_coverage']) for r in rows])) if rows else 0.0,
        })
    emit_csv('wsi_instance_target_distribution.csv', wsi_rows)

    positive_gt = {(r['slide_id'], r['gt_id']) for r in base_rows + weak_pool if r.get('binary_label') == '1' and r.get('gt_id', '')}
    train_gt_keys = {(sid, str(gt['gt_id'])) for sid, slide in train_slides.items() for gt in slide.get('gt', [])}
    uncovered_train_gt = sorted(train_gt_keys - positive_gt)
    gt_bag_counts = Counter((r['slide_id'], r['gt_id']) for r in audit_rows if r['binary_label'] == 1 and r.get('gt_id', ''))
    summary = {
        **manifest_info,
        'split_audit': split_info,
        'combined_unique_bags': len(audit_rows),
        'combined_unique_positive_gt': len(positive_gt),
        'train_unique_gt_total': len(train_gt_keys),
        'train_gt_without_positive_bag_in_combined_pool': len(uncovered_train_gt),
        'uncovered_train_gt_examples': [f'{sid}/{gid}' for sid, gid in uncovered_train_gt[:20]],
        'supported_positive_bags': sum(r['status'] == 'positive_supported' for r in audit_rows),
        'multi_gt_ambiguous_positive_bags': sum(r['status'] == 'positive_multi_gt_ambiguous' for r in audit_rows),
        'positive_no_target_overlap_bags': sum(r['status'] == 'positive_no_target_polygon_overlap' for r in audit_rows),
        'positive_support_below_0.25_bags': sum(r['status'] == 'positive_support_below_0.25' for r in audit_rows),
        'clean_background_bags': sum(r['status'] == 'background_clean' for r in audit_rows),
        'background_polygon_overlap_ignored_bags': sum(r['status'] == 'background_polygon_overlap_ignored' for r in audit_rows),
        'valid_positive_patch_count': sum(int(r['target_patch_count']) for r in audit_rows),
        'safe_negative_patch_count': sum(int(r['safe_negative_patch_count']) for r in audit_rows),
        'ignored_patch_count': sum(int(r['ignored_patch_count']) for r in audit_rows),
        'max_bags_per_gt_in_combined_pool': max(gt_bag_counts.values(), default=0),
        'gt_with_0_combined_bags': sum(v == 0 for v in gt_bag_counts.values()),
        'error_rows': dict(errors),
        'target_rules': {
            'positive_coverage_threshold': INSTANCE_COVERAGE_THRESHOLD,
            'positive_target': 'intersection_area / physical_patch_area',
            'partial_overlap_rule': '0 < coverage < 0.25 => Ignore',
            'positive_without_overlap': 'Ignore',
            'clean_background_target': 0.0,
            'clean_background_instance_weight': SAFE_BACKGROUND_INSTANCE_WEIGHT,
            'background_polygon_overlap': 'Ignore',
            'multi_gt_ambiguity_ratio': AMBIGUITY_RATIO_THRESHOLD,
            'multi_gt_instance_loss': 'Ignore; retain Bag-level label',
            'geometry_basis': 'H5 upper-left + patch_size*downsample; physical footprint boxes; Polygon make_valid',
        },
        'status': 'PASS_WITH_WARNINGS' if not errors and split_info['checks']['train_val_patient_disjoint'] and uncovered_train_gt else ('PASS' if not errors and split_info['checks']['train_val_patient_disjoint'] else 'FAIL'),
    }
    emit_json('stage_a_summary.json', summary)
    report = [
        '# Stage A — Train-only instance target audit',
        '',
        f"- Decision: **{summary['status']}**",
        f"- Binary training rows: **{summary['binary_training_rows']}**; positive/background = **{summary['binary_training_positive_rows']} / {summary['binary_training_background_rows']}**.",
        f"- WP50 conservative real-FCOS weak pool: **{summary['wp50_weak_pool_rows']} rows**, **{summary['wp50_weak_pool_unique_gt']} unique GT**.",
        f"- Combined audited unique Bags: **{summary['combined_unique_bags']}**.",
        f"- Train GT total / covered by the combined positive pool: **{summary['train_unique_gt_total']} / {summary['combined_unique_positive_gt']}**; uncovered GT: **{summary['train_gt_without_positive_bag_in_combined_pool']}** (coverage limitation, not an index error).",
        f"- Supported positive Bags / ambiguous positive Bags: **{summary['supported_positive_bags']} / {summary['multi_gt_ambiguous_positive_bags']}**.",
        f"- Supervised positive Patch targets: **{summary['valid_positive_patch_count']}**; safe negative Patch targets: **{summary['safe_negative_patch_count']}**; ignored: **{summary['ignored_patch_count']}**.",
        '',
        '## Rules',
        '',
        '- Positive Patch coverage >= 0.25 uses the physical Polygon coverage as a soft target.',
        '- Partial overlap, positive Bags without target overlap, and ambiguous multi-GT positive Bags do not receive instance loss.',
        '- Clean Background Patches are negative with instance weight 0.25; Polygon-overlapping Background Bags are ignored for instance loss.',
        '- The 0.50 dominance rule is preserved: if the largest other-GT footprint area is at least 0.50 of the target area, the positive Bag is instance-ambiguous.',
        '',
        '## Data-quality decision',
        '',
        '- All audited Bag indices are checked against Train H5 coordinate rows.',
        '- Split V2 checks use only Train/Validation metadata; Validation/Test Features, GT, and candidates are not loaded.',
        '- This is a geometric proxy audit, not a histological purity claim.',
    ]
    emit_text('stage_a_report.md', '\n'.join(report) + '\n')
    return audit_rows, target_map, summary


class AuxMIL(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base = binary.TLSCandidateMIL(1536, 256, 128, 2, 0.10)
        self.instance_head = nn.Linear(256, 1)

    def forward_ragged(self, features: torch.Tensor, bag_ids: torch.Tensor, num_bags: int) -> dict[str, torch.Tensor]:
        hidden = self.base.encoder(features)
        attention_logits = self.base.attention(hidden)
        pooled = self.base._pool(hidden, attention_logits, bag_ids.long(), num_bags)
        return {
            'bag_logits': self.base.classifier(pooled),
            'instance_logits': self.instance_head(hidden).squeeze(-1),
            'hidden': hidden,
            'attention_logits': attention_logits,
        }


def load_aux_initial_state(seed: int, device: torch.device) -> tuple[dict, dict]:
    seed_all(seed)
    model = AuxMIL().to(device)
    checkpoint = torch.load(REGION_CKPT, map_location='cpu', weights_only=False)
    source = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
    current = model.base.state_dict()
    shared = {
        key: value for key, value in source.items()
        if key in current and tuple(value.shape) == tuple(current[key].shape)
        and (key.startswith('encoder.') or key.startswith('attention.'))
    }
    required = {key for key in current if key.startswith('encoder.') or key.startswith('attention.')}
    if set(shared) != required:
        raise RuntimeError(f'Region checkpoint did not fully restore Encoder/Attention: missing={sorted(required - set(shared))}')
    model.base.load_state_dict(shared, strict=False)
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    info = {
        'region_checkpoint': str(REGION_CKPT),
        'region_checkpoint_sha256': sha256(REGION_CKPT),
        'encoder_attention_restored_strictly_by_key_and_shape': True,
        'binary_classifier_initialization': 'seeded fresh 2-class classifier; Region checkpoint classifier is 3-class and intentionally not transplanted',
        'instance_head_initialization': 'seeded fresh Linear(256,1)',
        'seed': seed,
    }
    del model
    return state, info


def wp50_sampling(dataset: binary.BinaryBagDataset, weak_pool: list[dict], seed: int) -> list[dict]:
    """Exact reproduction of weak_positive_iteration.py WP50 sampling."""
    base = old.sample(dataset, seed, 'B6_wsi_balanced')
    weak_rng = random.Random(seed + 99173)
    groups = dict(dataset.groups)
    weak_by_gt: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in weak_pool:
        weak_by_gt[(str(row['slide_id']), str(row['gt_id']))].append(row)
    positive = []
    for original in [r for r in base if int(r['binary_label']) == 1]:
        key = (str(original['slide_id']), str(original['gt_id']))
        if key not in weak_by_gt or weak_rng.random() >= 0.20:
            selected, weight = original, 1.0
        else:
            selected, weight = weak_rng.choice(weak_by_gt[key]), WP50_WEAK_SAMPLE_WEIGHT
        positive.append({**selected, 'weight': weight})
    extras = [key for key in weak_by_gt if key not in groups]
    weak_rng.shuffle(extras)
    for key in extras[:len(extras) // 32 * 32]:
        positive.append({**weak_rng.choice(weak_by_gt[key]), 'weight': WP50_WEAK_SAMPLE_WEIGHT})
    n = len(positive)
    by_slide: dict[str, list[dict]] = defaultdict(list)
    for row in dataset.background:
        by_slide[str(row['slide_id'])].append(row)
    slide_ids = list(by_slide)
    background = [{**r, 'weight': 1.0} for r in base if int(r['binary_label']) == 0]
    background_rng = random.Random(seed + 718)
    background.extend({**background_rng.choice(by_slide[background_rng.choice(slide_ids)]), 'weight': 1.0} for _ in range(max(0, n - len(background))))
    return [
        row
        for start in range(0, n, 32)
        for row in positive[start:start + 32] + background[start:start + 32]
    ]


def sampling_signature(rows: list[dict]) -> str:
    payload = [
        (str(r['slide_id']), str(r['proposal_id']), int(r.get('binary_label', 0)), float(r.get('weight', 1.0)))
        for r in rows
    ]
    return hashlib.sha256(json.dumps(payload, separators=(',', ':'), sort_keys=False).encode()).hexdigest()


def aux_loss(model: AuxMIL, bags: list[torch.Tensor], rows: list[dict], target_map: dict[tuple[str, str], dict], device: torch.device, instance_weight: float) -> tuple[dict[str, torch.Tensor], dict]:
    sizes = torch.tensor([len(bag) for bag in bags], dtype=torch.long, device=device)
    features = torch.cat(bags, dim=0).to(device)
    bag_ids = torch.repeat_interleave(torch.arange(len(bags), device=device), sizes)
    output = model.forward_ragged(features, bag_ids, len(bags))
    labels = torch.tensor([int(r['binary_label']) for r in rows], dtype=torch.long, device=device)
    bag_weights = torch.tensor([float(r.get('weight', 1.0)) for r in rows], dtype=torch.float32, device=device)
    bag_terms = F.cross_entropy(output['bag_logits'], labels, reduction='none')
    bag_loss = (bag_terms * bag_weights).sum() / bag_weights.sum().clamp_min(EPS)

    instance_terms = []
    patch_offset = 0
    per_bag = []
    for index, row in enumerate(rows):
        key = (str(row['slide_id']), str(row['proposal_id']))
        bundle = target_map[key]
        count = len(bags[index])
        mask = torch.as_tensor(bundle['mask'], dtype=torch.bool, device=device)
        targets = torch.as_tensor(bundle['targets'], dtype=torch.float32, device=device)
        weights = torch.as_tensor(bundle['weights'], dtype=torch.float32, device=device)
        if len(mask) != count or len(targets) != count:
            raise RuntimeError(f'instance target/bag mismatch for {key}: target={len(mask)}, bag={count}')
        if bool(mask.any()):
            logits = output['instance_logits'][patch_offset:patch_offset + count][mask]
            term = F.binary_cross_entropy_with_logits(logits, targets[mask], reduction='none')
            # Normalize by the number of supervised patches, not by the sum
            # of patch weights.  Otherwise a safe negative Bag with weight
            # 0.25 would be rescaled back to the same loss as a positive Bag.
            term = (term * weights[mask]).sum() / mask.sum().clamp_min(1)
            instance_terms.append(term)
        per_bag.append({'slide_id': row['slide_id'], 'proposal_id': row['proposal_id'], 'status': bundle.get('status', 'runtime'), 'supervised_patch_count': int(mask.sum())})
        patch_offset += count
    if not instance_terms:
        raise RuntimeError('smoke batch has no supervised instance Bag')
    instance_loss = torch.stack(instance_terms).mean()
    total = bag_loss + float(instance_weight) * instance_loss
    return {'total': total, 'bag': bag_loss, 'instance': instance_loss, 'bag_logits': output['bag_logits'], 'instance_logits': output['instance_logits']}, {'per_bag': per_bag, 'supervised_bag_count': len(instance_terms)}


def finite_gradients(model: nn.Module) -> tuple[bool, dict[str, float]]:
    finite = True
    norms = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        value = float(parameter.grad.detach().norm().cpu())
        norms[name] = value
        if not torch.isfinite(parameter.grad).all():
            finite = False
    return finite, norms


def state_change(before: dict[str, torch.Tensor], model: nn.Module) -> dict[str, float | bool]:
    after = model.state_dict()
    deltas = {key: float((after[key].detach().cpu() - value).abs().sum()) for key, value in before.items()}
    groups = {
        'encoder': sum(value for key, value in deltas.items() if key.startswith('base.encoder.')),
        'attention': sum(value for key, value in deltas.items() if key.startswith('base.attention.')),
        'classifier': sum(value for key, value in deltas.items() if key.startswith('base.classifier.')),
        'instance_head': sum(value for key, value in deltas.items() if key.startswith('instance_head.')),
    }
    return {**{f'{key}_delta_l1': value for key, value in groups.items()}, **{f'{key}_changed': value > 0.0 for key, value in groups.items()}}


def run_smoke_arm(name: str, instance_weight: float, initial_state: dict[str, torch.Tensor], dataset: binary.BinaryBagDataset, rows: list[dict], target_map: dict[tuple[str, str], dict], device: torch.device, seed: int) -> dict:
    seed_all(seed)
    model = AuxMIL().to(device)
    model.load_state_dict(initial_state, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    bags = [dataset.bag(row, augment=False) for row in rows]
    if any(not torch.isfinite(bag).all() for bag in bags):
        raise RuntimeError(f'{name}: non-finite Feature in smoke batch')
    before = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    optimizer.zero_grad(set_to_none=True)
    losses, loss_meta = aux_loss(model, bags, rows, target_map, device, instance_weight)
    if not torch.isfinite(losses['total']):
        raise RuntimeError(f'{name}: total loss is not finite')
    losses['total'].backward()
    grad_finite, grad_norms = finite_gradients(model)
    if not grad_finite:
        raise RuntimeError(f'{name}: non-finite gradient')
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    if not torch.isfinite(grad_norm):
        raise RuntimeError(f'{name}: non-finite clipped gradient norm')
    optimizer.step()
    change = state_change(before, model)
    result = {
        'arm': name,
        'instance_loss_weight': instance_weight,
        'batch_size': len(rows),
        'patch_count': sum(len(bag) for bag in bags),
        'positive_bags': sum(int(r['binary_label']) == 1 for r in rows),
        'background_bags': sum(int(r['binary_label']) == 0 for r in rows),
        'weak_wp50_bags': sum(float(r.get('weight', 1.0)) == WP50_WEAK_SAMPLE_WEIGHT for r in rows),
        'bag_logits_shape': list(losses['bag_logits'].shape),
        'instance_logits_shape': list(losses['instance_logits'].shape),
        'bag_loss': float(losses['bag'].detach().cpu()),
        'instance_loss': float(losses['instance'].detach().cpu()),
        'total_loss': float(losses['total'].detach().cpu()),
        'loss_finite': True,
        'gradient_finite': True,
        'clipped_gradient_norm': float(grad_norm.detach().cpu()),
        'supervised_instance_bag_count': loss_meta['supervised_bag_count'],
        'grad_norms': grad_norms,
        **change,
    }
    if result['bag_logits_shape'] != [len(rows), 2] or result['instance_logits_shape'] != [result['patch_count']]:
        raise RuntimeError(f'{name}: unexpected output shapes: {result}')
    if not result['encoder_changed'] or not result['classifier_changed']:
        raise RuntimeError(f'{name}: Bag path parameters did not change')
    if instance_weight > 0 and not result['instance_head_changed']:
        raise RuntimeError(f'{name}: instance head did not change under auxiliary loss')
    if instance_weight == 0 and result['instance_head_changed']:
        raise RuntimeError(f'{name}: control instance head changed despite zero auxiliary loss')
    del optimizer, model, bags
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


def run_smoke(dataset: binary.BinaryBagDataset, weak_pool: list[dict], audit_rows: list[dict], target_map: dict[tuple[str, str], dict], device: torch.device, init_info: dict) -> dict:
    sampled = wp50_sampling(dataset, weak_pool, 42 * 1000 + 1)
    if len(sampled) < 64:
        raise RuntimeError(f'WP50 smoke sampling returned only {len(sampled)} rows')
    rows = sampled[:64]
    # Keep the exact historical WP50 sampled sequence, but choose the first
    # complete 64-row block that exercises at least one weak Bag when one is
    # available.  Each block remains the original 32 positive + 32 background
    # arrangement produced by the historical sampler.
    if weak_pool and not any(float(r.get('weight', 1.0)) == WP50_WEAK_SAMPLE_WEIGHT for r in rows):
        for start in range(0, len(sampled), 64):
            candidate = sampled[start:start + 64]
            if len(candidate) == 64 and any(float(r.get('weight', 1.0)) == WP50_WEAK_SAMPLE_WEIGHT for r in candidate):
                rows = candidate
                break
    sample_rows = []
    for index, row in enumerate(rows):
        bundle = target_map[(str(row['slide_id']), str(row['proposal_id']))]
        sample_rows.append({
            'position': index,
            'slide_id': row['slide_id'],
            'proposal_id': row['proposal_id'],
            'binary_label': int(row['binary_label']),
            'source': row.get('source', ''),
            'sampling_weight': float(row.get('weight', 1.0)),
            'target_status': bundle.get('status', 'runtime'),
            'supervised_instance_patch_count': int(np.asarray(bundle['mask']).sum()),
        })
    emit_csv('smoke_sampling.csv', sample_rows)
    state, _ = load_aux_initial_state(42, device)
    control = run_smoke_arm('BAG_ONLY_CONTROL', 0.0, state, dataset, rows, target_map, device, 42)
    treatment = run_smoke_arm('BAG_PLUS_INSTANCE', 0.1, state, dataset, rows, target_map, device, 42)
    same_sampling = sampling_signature(rows)
    result = {
        'status': 'PASS',
        'device': str(device),
        'test_used': False,
        'validation_loaded': False,
        'sample_seed': 42,
        'sample_epoch_token': 42001,
        'sample_signature': same_sampling,
        'same_rows_for_control_and_treatment': True,
        'feature_cache_slides_loaded': len(dataset.features_cache),
        'feature_cache_load_policy': 'BinaryBagDataset cache; one Feature tensor per Train WSI in this process',
        'initialization': init_info,
        'arms': [control, treatment],
        'optimizer': {'name': 'AdamW', 'lr': 1e-4, 'weight_decay': 1e-4, 'gradient_clip': 10.0},
        'loss': {'bag': 'weighted CrossEntropy with WP50 row weights', 'instance': 'per-Bag normalized BCEWithLogits with soft Polygon target and patch weights', 'total': 'L_bag + instance_loss_weight * L_instance'},
    }
    emit_json('smoke_results.json', result)
    emit_text('smoke_report.md', '\n'.join([
        '# Stage B — Matched optimizer-step smoke test', '',
        '- Decision: **PASS**',
        f'- Same WP50 sampled rows used by both arms: **yes**; signature `{same_sampling}`.',
        f"- Batch: **{control['batch_size']} Bags**, **{control['patch_count']} Patch rows**.",
        f'- BAG_ONLY_CONTROL: Bag loss finite, encoder/classifier updated, instance head unchanged as expected.',
        f'- BAG_PLUS_INSTANCE: Bag loss and instance loss finite, encoder/classifier/instance head updated.',
        '- No optimizer checkpoint was written; the step was discarded after the audit.',
        '- Validation/Test data were not loaded.',
        '',
        'The exact tensor shapes, losses, gradient checks, parameter deltas, and sampled rows are in `smoke_results.json` and `smoke_sampling.csv`.',
    ]) + '\n')
    return result


def provenance(init_info: dict, split_info: dict, manifest_info: dict) -> dict:
    source_files = {
        'source_script': Path(__file__),
        'binary_gated_abmil_source': REPO / 'work/binary_gated_abmil_20261130.py',
        'tls_iteration_source': REPO / 'work/tls_iteration_20261130.py',
        'binary_manifest': BINARY_MANIFEST,
        'weak_manifest': WEAK_MANIFEST,
        'split_manifest': SPLIT_MANIFEST,
        'region_checkpoint': REGION_CKPT,
    }
    return {
        'experiment': 'tls_instance_bag_aux_20261203',
        'base_commit': '76a6a252d899d73f988412f5784887d7d7e78fbc',
        'branch_expected': 'experiments/tls-instance-bag-aux-20261203',
        'test_used': False,
        'validation_loaded': False,
        'feature_extraction': False,
        'model_training': False,
        'optimizer_step': True,
        'stage_scope': ['Stage A Train-only target audit', 'Stage B matched one-step smoke'],
        'source_sha256': {name: sha256(path) for name, path in source_files.items() if path.exists()},
        'device_scope': 'requested device is checked; no silent CPU fallback for cuda specs',
        'manifest_info': manifest_info,
        'split_info': split_info,
        'initialization_info': init_info,
        'target_rules': {
            'coverage_threshold': INSTANCE_COVERAGE_THRESHOLD,
            'ambiguity_ratio': AMBIGUITY_RATIO_THRESHOLD,
            'safe_background_weight': SAFE_BACKGROUND_INSTANCE_WEIGHT,
            'wp50_sample_weight': WP50_WEAK_SAMPLE_WEIGHT,
            'coordinate_rule': 'H5 upper-left Level-0 coordinates + patch_size*downsample physical extent',
        },
    }


def train_emit_csv(name: str, rows: list[dict]) -> None:
    write_csv(TRAIN_OUT / name, rows)
    write_csv(TRAIN_REPORT / name, rows)


def train_emit_json(name: str, payload: dict) -> None:
    for root in (TRAIN_OUT, TRAIN_REPORT):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + '\n', encoding='utf-8')


def train_emit_text(name: str, text: str) -> None:
    for root in (TRAIN_OUT, TRAIN_REPORT):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')


def train_select_positions(length: int, generator: torch.Generator) -> list[int]:
    if length < 16:
        return list(range(length))
    keep = max(4, int(round(length * 0.90)))
    return torch.randperm(length, generator=generator)[:keep].tolist()


def train_build_epoch_plan(dataset: binary.BinaryBagDataset, weak_pool: list[dict], seed: int, epoch: int) -> dict:
    token = seed * 1000 + epoch
    rows = wp50_sampling(dataset, weak_pool, token)
    generator = torch.Generator(device='cpu')
    generator.manual_seed(token + 193847)
    items = []
    for position, row in enumerate(rows):
        bag_ids = parse_ids(row['bag_indices'])
        selected_positions = train_select_positions(len(bag_ids), generator)
        items.append({
            'position': position,
            'batch_index': position // 64,
            'slide_id': str(row['slide_id']),
            'proposal_id': str(row['proposal_id']),
            'candidate_id': str(row.get('candidate_id', '')),
            'binary_label': int(row['binary_label']),
            'source': str(row.get('source', '')),
            'weight': float(row.get('weight', 1.0)),
            'selected_positions': selected_positions,
            'selected_patch_indices': [bag_ids[index] for index in selected_positions],
            '_row': row,
        })
    sampling_payload = [(item['slide_id'], item['proposal_id'], item['binary_label'], item['weight']) for item in items]
    augmentation_payload = [(item['slide_id'], item['proposal_id'], item['selected_positions']) for item in items]
    sampling_signature_value = hashlib.sha256(json.dumps(sampling_payload, separators=(',', ':')).encode()).hexdigest()
    augmentation_signature_value = hashlib.sha256(json.dumps(augmentation_payload, separators=(',', ':')).encode()).hexdigest()
    return {
        'seed': seed,
        'epoch': epoch,
        'token': token,
        'items': items,
        'sampling_signature': sampling_signature_value,
        'augmentation_signature': augmentation_signature_value,
        'weak_bags': sum(item['weight'] == WP50_WEAK_SAMPLE_WEIGHT for item in items),
    }


def train_plan_json(plan: dict) -> dict:
    return {
        key: plan[key] for key in ('seed', 'epoch', 'token', 'sampling_signature', 'augmentation_signature', 'weak_bags')
    } | {
        'row_count': len(plan['items']),
        'batch_count': max((item['batch_index'] for item in plan['items']), default=-1) + 1,
        'items': [{key: item[key] for key in (
            'position', 'batch_index', 'slide_id', 'proposal_id', 'candidate_id',
            'binary_label', 'source', 'weight', 'selected_positions', 'selected_patch_indices',
        )} for item in plan['items']],
    }


def train_save_plan(plan: dict) -> None:
    path = TRAIN_OUT / 'matched_plans' / f'epoch_{plan["epoch"]}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(train_plan_json(plan), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def train_prepare_sample(dataset: binary.BinaryBagDataset, item: dict, target_map: dict[tuple[str, str], dict]) -> dict:
    row = item['_row']
    full = dataset.bag(row, augment=False)
    positions = list(item['selected_positions'])
    if any(position < 0 or position >= len(full) for position in positions):
        raise RuntimeError(f'augmentation position out of range: {item["slide_id"]}/{item["proposal_id"]}')
    selection = torch.as_tensor(positions, dtype=torch.long)
    selected = full.index_select(0, selection)
    bundle = target_map[(item['slide_id'], item['proposal_id'])]
    selected_bundle = {'status': bundle.get('status', 'runtime')}
    for key in ('targets', 'weights', 'mask', 'valid_ids'):
        if key in bundle:
            value = np.asarray(bundle[key])
            selected_bundle[key] = value[positions]
    if len(selected_bundle['targets']) != len(selected) or len(selected_bundle['weights']) != len(selected) or len(selected_bundle['mask']) != len(selected):
        raise RuntimeError(f'Feature/target alignment failed: {item["slide_id"]}/{item["proposal_id"]}')
    return {'row': row, 'item': item, 'bag': selected.contiguous(), 'bundle': selected_bundle}


def train_normalized_instance_loss(logits: torch.Tensor, bundle: dict) -> torch.Tensor | None:
    mask = torch.as_tensor(bundle['mask'], dtype=torch.bool, device=logits.device)
    if not bool(mask.any()):
        return None
    targets = torch.as_tensor(bundle['targets'], dtype=torch.float32, device=logits.device)
    weights = torch.as_tensor(bundle['weights'], dtype=torch.float32, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits[mask], targets[mask], reduction='none')
    # The denominator is supervised patch count. Patch weights therefore affect
    # contribution as intended: a clean-negative Bag contributes 0.25 of an
    # equal-BCE positive Bag, without becoming a weighted mean of weight one.
    return (bce * weights[mask]).sum() / mask.sum().clamp_min(1)


def train_corrected_aux_loss(model: AuxMIL, samples: list[dict], device: torch.device, instance_weight: float) -> tuple[dict[str, torch.Tensor], dict]:
    bags = [sample['bag'] for sample in samples]
    rows = [sample['row'] for sample in samples]
    sizes = torch.tensor([len(bag) for bag in bags], dtype=torch.long, device=device)
    features = torch.cat(bags, dim=0).to(device)
    bag_ids = torch.repeat_interleave(torch.arange(len(bags), device=device), sizes)
    output = model.forward_ragged(features, bag_ids, len(bags))
    labels = torch.tensor([int(row['binary_label']) for row in rows], dtype=torch.long, device=device)
    bag_weights = torch.tensor([float(row.get('weight', 1.0)) for row in rows], dtype=torch.float32, device=device)
    bag_terms = F.cross_entropy(output['bag_logits'], labels, reduction='none')
    bag_loss = (bag_terms * bag_weights).sum() / bag_weights.sum().clamp_min(EPS)

    instance_terms = []
    patch_offset = 0
    for sample, size in zip(samples, sizes.tolist()):
        logits = output['instance_logits'][patch_offset:patch_offset + size]
        term = train_normalized_instance_loss(logits, sample['bundle'])
        if term is not None:
            instance_terms.append(term)
        patch_offset += size
    if not instance_terms:
        raise RuntimeError('batch has no supervised instance Bag')
    instance_loss = torch.stack(instance_terms).mean()
    total = bag_loss + float(instance_weight) * instance_loss
    return {
        'total': total,
        'bag': bag_loss,
        'instance': instance_loss,
        'bag_logits': output['bag_logits'],
        'instance_logits': output['instance_logits'],
    }, {'supervised_instance_bag_count': len(instance_terms), 'patch_count': int(sizes.sum().item())}


def train_unit_tests() -> dict:
    positive = {'mask': np.ones(4, dtype=bool), 'targets': np.full(4, 0.5, dtype=np.float32), 'weights': np.ones(4, dtype=np.float32)}
    negative = {'mask': np.ones(4, dtype=bool), 'targets': np.zeros(4, dtype=np.float32), 'weights': np.full(4, 0.25, dtype=np.float32)}
    pos_loss = train_normalized_instance_loss(torch.zeros(4), positive)
    neg_loss = train_normalized_instance_loss(torch.zeros(4), negative)
    if not np.isclose(float(neg_loss / pos_loss), 0.25, atol=1e-6):
        raise AssertionError('safe-negative weight is not 0.25 after normalization')
    if not np.isclose(float(train_normalized_instance_loss(torch.zeros(2), positive | {'mask': np.ones(2, dtype=bool), 'targets': np.full(2, 0.5, dtype=np.float32), 'weights': np.ones(2, dtype=np.float32)}) - pos_loss), 0.0, atol=1e-6):
        raise AssertionError('Bag-size normalization failed')
    ignored_logits = torch.zeros(2, requires_grad=True)
    ignored_term = train_normalized_instance_loss(ignored_logits, {'mask': np.array([True, False]), 'targets': np.array([0.5, 0.0], dtype=np.float32), 'weights': np.ones(2, dtype=np.float32)})
    ignored_term.backward()
    if float(ignored_logits.grad[1]) != 0.0:
        raise AssertionError('Ignore Patch produced a gradient')
    ambiguous = {'mask': np.array([False, False]), 'targets': np.zeros(2, dtype=np.float32), 'weights': np.zeros(2, dtype=np.float32)}
    if train_normalized_instance_loss(torch.zeros(2), ambiguous) is not None:
        raise AssertionError('ambiguous Bag entered Instance loss')
    return {
        'status': 'PASS',
        'safe_negative_to_positive_loss_ratio': float(neg_loss / pos_loss),
        'bag_size_normalization': 'PASS',
        'ignore_gradient': 'PASS',
        'ambiguous_bag_exclusion': 'PASS',
    }


def train_augmentation_tests(dataset: binary.BinaryBagDataset, plan: dict, target_map: dict[tuple[str, str], dict]) -> dict:
    samples = [train_prepare_sample(dataset, item, target_map) for item in plan['items'][:min(64, len(plan['items']))]]
    long_item = next((item for item in plan['items'] if len(parse_ids(item['_row']['bag_indices'])) >= 16), None)
    short_item = next((item for item in plan['items'] if len(parse_ids(item['_row']['bag_indices'])) < 16), None)
    if long_item is None or short_item is None:
        raise RuntimeError('augmentation test could not find both long and unaugmented Bags')
    long_sample_a = train_prepare_sample(dataset, long_item, target_map)
    long_sample_b = train_prepare_sample(dataset, long_item, target_map)
    if not torch.equal(long_sample_a['bag'], long_sample_b['bag']):
        raise AssertionError('Control/Treatment augmentation is not shared')
    if not np.array_equal(long_sample_a['bundle']['mask'], long_sample_b['bundle']['mask']) or not np.array_equal(long_sample_a['bundle']['weights'], long_sample_b['bundle']['weights']):
        raise AssertionError('Control/Treatment target selection is not shared')
    short_sample = train_prepare_sample(dataset, short_item, target_map)
    if short_item['selected_positions'] != list(range(len(short_sample['bag']))):
        raise AssertionError('unaugmented Bag order changed')
    return {
        'status': 'PASS',
        'shared_feature_selection': True,
        'shared_target_selection': True,
        'shared_weight_selection': True,
        'shared_mask_selection': True,
        'unaugmented_order': True,
        'smoke_batch_patch_count': sum(len(sample['bag']) for sample in samples),
    }


def train_smoke_arm(name: str, instance_weight: float, initial_state: dict[str, torch.Tensor], samples: list[dict], device: torch.device, seed: int) -> dict:
    seed_all(seed)
    model = AuxMIL().to(device)
    model.load_state_dict(initial_state, strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    before = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    optimizer.zero_grad(set_to_none=True)
    losses, metadata = train_corrected_aux_loss(model, samples, device, instance_weight)
    if not torch.isfinite(losses['total']):
        raise RuntimeError(f'{name}: non-finite loss')
    losses['total'].backward()
    grad_finite, grad_norms = finite_gradients(model)
    if not grad_finite:
        raise RuntimeError(f'{name}: non-finite gradient')
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    if not torch.isfinite(grad_norm):
        raise RuntimeError(f'{name}: non-finite clipped gradient')
    optimizer.step()
    change = state_change(before, model)
    result = {
        'arm': name,
        'instance_loss_weight': instance_weight,
        'batch_size': len(samples),
        'patch_count': metadata['patch_count'],
        'positive_bags': sum(int(sample['row']['binary_label']) == 1 for sample in samples),
        'background_bags': sum(int(sample['row']['binary_label']) == 0 for sample in samples),
        'weak_wp50_bags': sum(float(sample['row'].get('weight', 1.0)) == WP50_WEAK_SAMPLE_WEIGHT for sample in samples),
        'bag_logits_shape': list(losses['bag_logits'].shape),
        'instance_logits_shape': list(losses['instance_logits'].shape),
        'bag_loss': float(losses['bag'].detach().cpu()),
        'instance_loss': float(losses['instance'].detach().cpu()),
        'total_loss': float(losses['total'].detach().cpu()),
        'gradient_finite': True,
        'clipped_gradient_norm': float(grad_norm.detach().cpu()),
        'supervised_instance_bag_count': metadata['supervised_instance_bag_count'],
        'grad_norms': grad_norms,
        **change,
    }
    if result['bag_logits_shape'] != [len(samples), 2] or result['instance_logits_shape'] != [metadata['patch_count']]:
        raise RuntimeError(f'{name}: output shape mismatch')
    if not result['encoder_changed'] or not result['attention_changed'] or not result['classifier_changed']:
        raise RuntimeError(f'{name}: Bag path did not update')
    if instance_weight > 0 and not result['instance_head_changed']:
        raise RuntimeError(f'{name}: instance head did not update')
    if instance_weight == 0 and result['instance_head_changed']:
        raise RuntimeError(f'{name}: control instance head unexpectedly updated')
    del optimizer, model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


def train_run_smoke(dataset: binary.BinaryBagDataset, weak_pool: list[dict], target_map: dict[tuple[str, str], dict], device: torch.device, init_info: dict) -> dict:
    plan = train_build_epoch_plan(dataset, weak_pool, 42, 1)
    block = plan['items'][:64]
    if weak_pool and not any(item['weight'] == WP50_WEAK_SAMPLE_WEIGHT for item in block):
        for start in range(0, len(plan['items']), 64):
            candidate = plan['items'][start:start + 64]
            if len(candidate) == 64 and any(item['weight'] == WP50_WEAK_SAMPLE_WEIGHT for item in candidate):
                block = candidate
                break
    samples = [train_prepare_sample(dataset, item, target_map) for item in block]
    unit_tests = train_unit_tests()
    augmentation_tests = train_augmentation_tests(dataset, plan, target_map)
    initial_state, _ = load_aux_initial_state(42, device)
    control = train_smoke_arm('BAG_ONLY_CONTROL', 0.0, initial_state, samples, device, 42)
    treatment = train_smoke_arm('BAG_PLUS_INSTANCE', 0.1, initial_state, samples, device, 42)
    result = {
        'status': 'PASS',
        'device': str(device),
        'test_used': False,
        'validation_loaded': False,
        'sample_seed': 42,
        'sample_epoch_token': 42001,
        'same_rows_for_control_and_treatment': True,
        'sampling_signature': plan['sampling_signature'],
        'augmentation_signature': plan['augmentation_signature'],
        'feature_target_selection_shared': True,
        'initialization': init_info,
        'unit_tests': unit_tests,
        'augmentation_tests': augmentation_tests,
        'arms': [control, treatment],
        'optimizer': {'name': 'AdamW', 'lr': 1e-4, 'weight_decay': 1e-4, 'gradient_clip': 10.0},
        'loss': {'bag': 'WP50 weighted CrossEntropy', 'instance': 'per-Bag sum(weight_i*BCE_i)/supervised_patch_count', 'total': 'L_bag + instance_loss_weight * L_instance'},
    }
    emit_csv('smoke_sampling.csv', [{
        'position': item['position'], 'batch_index': item['batch_index'], 'slide_id': item['slide_id'], 'proposal_id': item['proposal_id'],
        'binary_label': item['binary_label'], 'sampling_weight': item['weight'], 'selected_positions': json.dumps(item['selected_positions']),
        'selected_patch_indices': json.dumps(item['selected_patch_indices']), 'target_status': target_map[(item['slide_id'], item['proposal_id'])].get('status'),
    } for item in block])
    emit_json('smoke_results.json', result)
    emit_text('smoke_report.md', '\n'.join([
        '# Stage B — Corrected matched optimizer-step smoke test', '',
        '- Decision: **PASS**',
        f"- Same WP50 row and augmentation signatures: `{plan['sampling_signature']}` / `{plan['augmentation_signature']}`.",
        f"- Batch: **{control['batch_size']} Bags**, **{control['patch_count']} Patch rows**, weak Bags: **{control['weak_wp50_bags']}**.",
        '- Corrected Instance denominator: supervised Patch count; safe-negative weight 0.25 is not cancelled.',
        '- Features, targets, weights and masks use the same selected Patch positions.',
        '- Control instance head stayed unchanged; treatment instance head updated.',
        '- No checkpoint was written and Validation/Test was not loaded.',
    ]) + '\n')
    return result


def train_load_validation_context() -> dict:
    val_slides = binary.load_slides('val')
    records = binary.load_validation_records(val_slides)
    feature_cache: dict[str, torch.Tensor] = {}
    bags = [binary.load_record_bag(record, val_slides, feature_cache) for record in records]
    meta = {(row['slide_id'], int(row['candidate_id'])): [float(row[key]) for key in ('box_x1', 'box_y1', 'box_x2', 'box_y2')] for row in read_csv(binary.VAL_MANIFEST)}
    if len(records) != 1964 or len(val_slides) != 57 or sum(len(slide.get('gt', [])) for slide in val_slides.values()) != 549:
        raise RuntimeError('Validation frozen precondition mismatch')
    return {'slides': val_slides, 'records': records, 'bags': bags, 'meta': meta, 'feature_cache_slides': len(feature_cache)}


def train_load_support_map() -> dict[tuple[str, int], dict]:
    relation_path = REPO / 'reports/diagnostics/gt_candidate_patch_audit_20261202/gt_candidate_relations.csv'
    support: dict[tuple[str, int], dict] = {}
    for row in read_csv(relation_path):
        if not str(row.get('target_gt_id', '')).strip():
            continue
        try:
            patch_count = float(row.get('target_polygon_patch_count', 0) or 0)
            union_coverage = float(row.get('target_polygon_union_coverage', 0) or 0)
        except ValueError:
            continue
        if patch_count <= 0 and union_coverage <= 0:
            continue
        key = (str(row['slide_id']), int(row['candidate_id']))
        score = (patch_count, union_coverage, float(row.get('target_max_single_patch_coverage', 0) or 0))
        previous = support.get(key)
        if previous is None or score > previous['_score']:
            support[key] = {'gt_id': str(row['target_gt_id']), 'gt_type': str(row.get('gt_type', '')), 'patch_count': patch_count, 'union_coverage': union_coverage, '_score': score}
    for row in support.values():
        row.pop('_score', None)
    return support


def train_build_val_support_bundles(val_context: dict, support_map: dict[tuple[str, int], dict]) -> dict[tuple[str, int], dict]:
    polygons = {sid: polygons_for_slide(slide) for sid, slide in val_context['slides'].items()}
    bundles = {}
    for record in val_context['records']:
        key = (record['slide_id'], int(record['candidate_id']))
        support = support_map.get(key)
        if support is None:
            continue
        pseudo = {
            'slide_id': record['slide_id'],
            'proposal_id': str(record['candidate_id']),
            'source': 'validation_geometric_proxy',
            'binary_label': '1',
            'gt_id': support['gt_id'],
            'bag_indices': record['bag_indices'],
            'bag_size': record['bag_size'],
        }
        _, bundle = target_bundle(pseudo, val_context['slides'][record['slide_id']], polygons[record['slide_id']])
        bundles[key] = bundle
    return bundles


def train_safe_auc(labels: list[int], scores: list[float]) -> tuple[float | None, float | None]:
    if len(set(labels)) < 2:
        return None, None
    from sklearn.metrics import average_precision_score, roc_auc_score
    return float(roc_auc_score(labels, scores)), float(average_precision_score(labels, scores))


def train_evaluate_model(model: AuxMIL, val_context: dict, support_map: dict[tuple[str, int], dict], support_bundles: dict[tuple[str, int], dict], device: torch.device, collect_proxy: bool = False) -> tuple[list[dict], dict]:
    model.eval()
    outputs = []
    attention_rows = []
    patch_labels: list[int] = []
    patch_scores: list[float] = []
    records = val_context['records']
    bags = val_context['bags']
    with torch.inference_mode():
        for start in range(0, len(records), 64):
            batch_records = records[start:start + 64]
            batch_bags = bags[start:start + 64]
            sizes = torch.tensor([len(bag) for bag in batch_bags], dtype=torch.long, device=device)
            features = torch.cat(batch_bags, dim=0).to(device)
            bag_ids = torch.repeat_interleave(torch.arange(len(batch_bags), device=device), sizes)
            result = model.forward_ragged(features, bag_ids, len(batch_bags))
            probs = result['bag_logits'].softmax(dim=1)[:, 1].cpu().tolist()
            instance_probs = result['instance_logits'].sigmoid().cpu()
            attention_logits = result['attention_logits'].cpu()
            offset = 0
            for record, probability, size in zip(batch_records, probs, sizes.tolist()):
                key = (record['slide_id'], int(record['candidate_id']))
                outputs.append({**record, 'p_tls': float(probability)})
                if collect_proxy:
                    local_attention = attention_logits[offset:offset + size].softmax(dim=0).numpy()
                    local_instance = instance_probs[offset:offset + size].numpy()
                    support = support_map.get(key)
                    bundle = support_bundles.get(key)
                    if bundle is not None and bool(np.asarray(bundle['mask']).any()):
                        mask = np.asarray(bundle['mask'], dtype=bool)
                        attention_rows.append({
                            'slide_id': record['slide_id'],
                            'candidate_id': int(record['candidate_id']),
                            'gt_id': support['gt_id'] if support else '',
                            'p_tls': float(probability),
                            'support_patch_count': int(mask.sum()),
                            'attention_mass_tls_support': float(local_attention[mask].sum()),
                            'attention_mass_footprint_weighted': float((local_attention * np.asarray(bundle['targets'], dtype=np.float32)).sum()),
                            'geometric_proxy': True,
                        })
                        patch_labels.extend([1] * int(mask.sum()))
                        patch_scores.extend(local_instance[mask].astype(float).tolist())
                    elif int(record['label']) == 0 and support is None:
                        # Negative patch labels are only taken from candidates
                        # without a geometric GT-support relation; this is a
                        # conservative geometric proxy, not a histological label.
                        patch_labels.extend([0] * len(local_instance))
                        patch_scores.extend(local_instance.astype(float).tolist())
                offset += size
    if collect_proxy:
        patch_auroc, patch_auprc = train_safe_auc(patch_labels, patch_scores)
        proxy = {
            'patch_proxy_auroc': patch_auroc,
            'patch_proxy_auprc': patch_auprc,
            'patch_proxy_positive_count': sum(label == 1 for label in patch_labels),
            'patch_proxy_negative_count': sum(label == 0 for label in patch_labels),
            'attention_rows': attention_rows,
            'attention_mass_mean': float(np.mean([row['attention_mass_tls_support'] for row in attention_rows])) if attention_rows else None,
            'attention_mass_median': float(np.median([row['attention_mass_tls_support'] for row in attention_rows])) if attention_rows else None,
        }
    else:
        proxy = {'patch_proxy_auroc': None, 'patch_proxy_auprc': None, 'patch_proxy_positive_count': None, 'patch_proxy_negative_count': None, 'attention_rows': []}
    return outputs, proxy


def train_match_gt_keys(kept: list[dict], slides: dict[str, dict]) -> set[tuple[str, str]]:
    by_slide: dict[str, list[dict]] = defaultdict(list)
    for row in kept:
        by_slide[row['slide_id']].append(row)
    matched = set()
    for sid, rows in by_slide.items():
        used: set[int] = set()
        for row in sorted(rows, key=lambda item: -item['p_tls']):
            options = [(float(np.linalg.norm(np.asarray(row['center']) - np.asarray(gt['center']))), index) for index, gt in enumerate(slides[sid].get('gt', [])) if index not in used]
            if options:
                distance, index = min(options)
                if distance <= 2.0 * float(slides[sid]['_patch_size']):
                    used.add(index)
                    matched.add((sid, str(slides[sid]['gt'][index]['gt_id'])))
    return matched


def train_validation_metrics(predictions: list[dict], val_context: dict) -> dict:
    slides, meta = val_context['slides'], val_context['meta']
    fixed_kept = old.dedup(predictions, meta, 'box_nms_050', 0.37)
    fixed, fixed_per = binary.binary_system_metrics(fixed_kept, slides, 0.0)
    fixed.update({'workpoint': 'threshold_0.37_box_nms_0.50', 'candidate_count': len(fixed_kept), 'external_threshold': 0.37, 'nms_iou': 0.50})
    workpoints = old.workpoints(predictions, slides, meta)
    eligible = [row for row in workpoints if row['dedup'] == 'box_nms_050' and row['recall'] >= 0.70]
    selected = max(eligible or [row for row in workpoints if row['dedup'] == 'box_nms_050'], key=lambda row: (row['f1'], row['recall']))
    auroc, auprc = binary.auc_metrics(predictions)
    matched = train_match_gt_keys(fixed_kept, slides)
    return {
        'fixed': {**fixed, 'auroc': auroc, 'auprc': auprc},
        'fixed_per_wsi': fixed_per,
        'selection': {**selected, 'auroc': auroc, 'auprc': auprc},
        'matched_gt_keys_fixed': matched,
        'fixed_kept': fixed_kept,
    }


def train_load_gt_buckets() -> dict[str, set[tuple[str, str]]]:
    rows = read_csv(REPO / 'reports/diagnostics/gt_candidate_patch_audit_20261202/fn_audit.csv')
    buckets: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        key = (str(row['slide_id']), str(row['gt_id']))
        buckets['all_current_fn'].add(key)
        buckets[f"failure_{row['failure_category']}"] .add(key)
        if int(row.get('adequate_support_candidate_count', 0) or 0) > 0:
            buckets['adequate_support_candidate_83_reference'].add(key)
    return dict(buckets)


def train_write_bucket_recovery(arm: str, epoch: int | str, matched: set[tuple[str, str]], buckets: dict[str, set[tuple[str, str]]], rows: list[dict]) -> None:
    for bucket, keys in buckets.items():
        rows.append({'arm': arm, 'epoch': epoch, 'bucket': bucket, 'gt_count': len(keys), 'recovered': len(keys.intersection(matched)), 'recall': len(keys.intersection(matched)) / max(len(keys), 1)})


def train_train_epoch(model: AuxMIL, optimizer: torch.optim.Optimizer, samples: list[dict], device: torch.device, instance_weight: float) -> dict:
    model.train()
    total_loss = 0.0
    bag_loss_total = 0.0
    instance_loss_total = 0.0
    updates = 0
    supervised_bags = 0
    for start in range(0, len(samples), 64):
        batch = samples[start:start + 64]
        optimizer.zero_grad(set_to_none=True)
        losses, metadata = train_corrected_aux_loss(model, batch, device, instance_weight)
        if not torch.isfinite(losses['total']):
            raise RuntimeError('non-finite training loss')
        losses['total'].backward()
        grad_finite, _ = finite_gradients(model)
        if not grad_finite:
            raise RuntimeError('non-finite training gradient')
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        if not torch.isfinite(grad_norm):
            raise RuntimeError('non-finite clipped gradient norm')
        optimizer.step()
        updates += 1
        total_loss += float(losses['total'].detach().cpu())
        bag_loss_total += float(losses['bag'].detach().cpu())
        instance_loss_total += float(losses['instance'].detach().cpu())
        supervised_bags += int(metadata['supervised_instance_bag_count'])
    return {
        'train_loss': total_loss / max(updates, 1),
        'train_bag_loss': bag_loss_total / max(updates, 1),
        'train_instance_loss': instance_loss_total / max(updates, 1),
        'updates': updates,
        'supervised_instance_bag_count': supervised_bags,
    }


def train_run_seed42(dataset: binary.BinaryBagDataset, weak_pool: list[dict], target_map: dict[tuple[str, str], dict], init_state: dict[str, torch.Tensor], init_info: dict, device: torch.device, split_info: dict, manifest_info: dict) -> dict:
    TRAIN_OUT.mkdir(parents=True, exist_ok=True)
    TRAIN_REPORT.mkdir(parents=True, exist_ok=True)
    val_context = train_load_validation_context()
    support_map = train_load_support_map()
    support_bundles = train_build_val_support_bundles(val_context, support_map)
    arms = {'BAG_ONLY_CONTROL': 0.0, 'BAG_PLUS_INSTANCE': 0.1}
    models = {}
    optimizers = {}
    for arm in arms:
        models[arm] = AuxMIL().to(device)
        models[arm].load_state_dict(init_state, strict=True)
        optimizers[arm] = torch.optim.AdamW(models[arm].parameters(), lr=1e-4, weight_decay=1e-4)
        (TRAIN_OUT / arm / 'checkpoints').mkdir(parents=True, exist_ok=True)
    histories: list[dict] = []
    best_info = {arm: {'score': -float('inf'), 'epoch': None, 'stale': 0, 'updates': 0} for arm in arms}
    stop_epoch = None
    stop_reason = ''
    signature_rows = []
    bucket_rows: list[dict] = []
    contract_tests = train_unit_tests()
    for epoch in range(1, 7):
        plan = train_build_epoch_plan(dataset, weak_pool, 42, epoch)
        train_save_plan(plan)
        signature_rows.append({'epoch': epoch, 'row_count': len(plan['items']), 'batch_count': max((item['batch_index'] for item in plan['items']), default=-1) + 1, 'sampling_signature': plan['sampling_signature'], 'augmentation_signature': plan['augmentation_signature'], 'weak_bags': plan['weak_bags'], 'arms_share_plan': True})
        samples = [train_prepare_sample(dataset, item, target_map) for item in plan['items']]
        if epoch == 1:
            contract_tests['augmentation'] = train_augmentation_tests(dataset, plan, target_map)
        for arm, instance_weight in arms.items():
            seed_all(42 + epoch)
            train_stats = train_train_epoch(models[arm], optimizers[arm], samples, device, instance_weight)
            predictions, proxy = train_evaluate_model(models[arm], val_context, support_map, support_bundles, device, collect_proxy=False)
            metrics = train_validation_metrics(predictions, val_context)
            selection = metrics['selection']
            score = float(selection['f1']) if float(selection['recall']) >= 0.70 else float(selection['f1']) - 1.0
            improved = score > best_info[arm]['score'] + 1e-8
            if improved:
                best_info[arm].update({'score': score, 'epoch': epoch, 'stale': 0})
            else:
                best_info[arm]['stale'] += 1
            best_info[arm]['updates'] += train_stats['updates']
            row = {
                'arm': arm,
                'epoch': epoch,
                'instance_loss_weight': instance_weight,
                'train_updates_this_epoch': train_stats['updates'],
                'train_updates_total': best_info[arm]['updates'],
                'best_epoch_so_far': best_info[arm]['epoch'],
                'stale': best_info[arm]['stale'],
                'checkpoint_selected': improved,
                'train_loss': train_stats['train_loss'],
                'train_bag_loss': train_stats['train_bag_loss'],
                'train_instance_loss': train_stats['train_instance_loss'],
                'selection_threshold': selection['threshold'],
                'selection_dedup': selection['dedup'],
                'selection_f1': selection['f1'],
                'selection_recall': selection['recall'],
                'selection_precision': selection['precision'],
                'selection_fp_per_wsi': selection['fp_per_wsi'],
                'selection_total_count_mae': selection['total_count_mae'],
                'fixed_threshold_0.37_f1': metrics['fixed']['f1'],
                'fixed_threshold_0.37_recall': metrics['fixed']['recall'],
                'fixed_threshold_0.37_precision': metrics['fixed']['precision'],
                'fixed_threshold_0.37_fp_per_wsi': metrics['fixed']['fp_per_wsi'],
                'fixed_threshold_0.37_total_count_mae': metrics['fixed']['total_count_mae'],
                'candidate_auroc': metrics['fixed']['auroc'],
                'candidate_auprc': metrics['fixed']['auprc'],
                'supervised_instance_bag_count': train_stats['supervised_instance_bag_count'],
            }
            histories.append(row)
            payload = {'model': models[arm].state_dict(), 'optimizer': optimizers[arm].state_dict(), 'epoch': epoch, 'seed': 42, 'arm': arm, 'history': histories, 'best_info': best_info[arm], 'plan_sampling_signature': plan['sampling_signature'], 'plan_augmentation_signature': plan['augmentation_signature']}
            torch.save(payload, TRAIN_OUT / arm / 'checkpoints/last.pt')
            if improved:
                torch.save(payload, TRAIN_OUT / arm / 'checkpoints/best.pt')
            train_write_bucket_recovery(arm, epoch, metrics['matched_gt_keys_fixed'], train_load_gt_buckets(), bucket_rows)
            print(json.dumps({'arm': arm, **row}, ensure_ascii=False), flush=True)
        if best_info['BAG_ONLY_CONTROL']['stale'] >= 2 and best_info['BAG_PLUS_INSTANCE']['stale'] >= 2:
            stop_epoch = epoch
            stop_reason = 'both_arms_patience_2'
            break
    if stop_epoch is None:
        stop_epoch = 6
        stop_reason = 'max_epochs_6'
    train_emit_csv('training_history.csv', histories)
    train_emit_csv('matched_sampling_signatures.csv', signature_rows)
    train_emit_csv('gt_bucket_recovery_by_epoch.csv', bucket_rows)
    final_predictions: list[dict] = []
    comparison: list[dict] = []
    fixed_rows: list[dict] = []
    final_bucket_rows: list[dict] = []
    attention_rows: list[dict] = []
    buckets = train_load_gt_buckets()
    for arm in arms:
        best_path = TRAIN_OUT / arm / 'checkpoints/best.pt'
        checkpoint = torch.load(best_path, map_location='cpu', weights_only=False)
        model = AuxMIL().to(device)
        model.load_state_dict(checkpoint['model'], strict=True)
        predictions, proxy = train_evaluate_model(model, val_context, support_map, support_bundles, device, collect_proxy=True)
        metrics = train_validation_metrics(predictions, val_context)
        for prediction in predictions:
            final_predictions.append({
                'arm': arm,
                'best_epoch': checkpoint['epoch'],
                'slide_id': prediction['slide_id'],
                'candidate_id': prediction['candidate_id'],
                'label': prediction['label'],
                'p_tls': prediction['p_tls'],
                'native_score': prediction['native_score'],
                'center': json.dumps(prediction['center']),
            })
        fixed_rows.append({'arm': arm, 'checkpoint_epoch': checkpoint['epoch'], **metrics['fixed']})
        comparison.append({
            'arm': arm,
            'best_epoch': checkpoint['epoch'],
            'stop_epoch': stop_epoch,
            'stop_reason': stop_reason,
            'optimizer_updates': best_info[arm]['updates'],
            'candidate_auroc': metrics['fixed']['auroc'],
            'candidate_auprc': metrics['fixed']['auprc'],
            'fixed_threshold': 0.37,
            'fixed_nms_iou': 0.50,
            'tp': metrics['fixed']['tp'],
            'fp': metrics['fixed']['fp'],
            'fn': metrics['fixed']['fn'],
            'recall': metrics['fixed']['recall'],
            'precision': metrics['fixed']['precision'],
            'f1': metrics['fixed']['f1'],
            'fp_per_wsi': metrics['fixed']['fp_per_wsi'],
            'total_count_mae': metrics['fixed']['total_count_mae'],
            'selection_threshold': metrics['selection']['threshold'],
            'selection_f1': metrics['selection']['f1'],
            'selection_recall': metrics['selection']['recall'],
            'selection_precision': metrics['selection']['precision'],
            'patch_proxy_auroc': proxy['patch_proxy_auroc'],
            'patch_proxy_auprc': proxy['patch_proxy_auprc'],
            'patch_proxy_positive_count': proxy['patch_proxy_positive_count'],
            'patch_proxy_negative_count': proxy['patch_proxy_negative_count'],
            'attention_mass_mean': proxy['attention_mass_mean'],
            'attention_mass_median': proxy['attention_mass_median'],
        })
        train_write_bucket_recovery(arm, 'best', metrics['matched_gt_keys_fixed'], buckets, final_bucket_rows)
        attention_rows.extend([{**row, 'arm': arm, 'best_epoch': checkpoint['epoch']} for row in proxy['attention_rows']])
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    train_emit_csv('validation_predictions.csv', final_predictions)
    train_emit_csv('experiment_comparison.csv', comparison)
    train_emit_csv('fixed_workpoint_comparison.csv', fixed_rows)
    train_emit_csv('gt_bucket_recovery.csv', final_bucket_rows)
    train_emit_csv('attention_diagnostics.csv', attention_rows)
    model_index = {'seed': 42, 'stop_epoch': stop_epoch, 'stop_reason': stop_reason, 'arms': {arm: {'best_checkpoint_hpc': str(TRAIN_OUT / arm / 'checkpoints/best.pt'), 'last_checkpoint_hpc': str(TRAIN_OUT / arm / 'checkpoints/last.pt'), 'best_epoch': best_info[arm]['epoch'], 'optimizer_updates': best_info[arm]['updates'], 'best_checkpoint_sha256': sha256(TRAIN_OUT / arm / 'checkpoints/best.pt'), 'last_checkpoint_sha256': sha256(TRAIN_OUT / arm / 'checkpoints/last.pt')} for arm in arms}, 'checkpoints_not_published_to_public_git': True}
    train_emit_json('model_index.json', model_index)
    train_emit_json('provenance.json', {
        'experiment': 'tls_instance_bag_aux_20261203_seed42',
        'branch': 'experiments/tls-instance-bag-aux-20261203',
        'base_preflight_commit': 'b65b7ee277d1b92872ddc3bd48878de25bebf388',
        'seed': 42,
        'arms': list(arms),
        'test_used': False,
        'validation_used_for_gradient': False,
        'fcos_retrained': False,
        'feature_extracted': False,
        'stage_a_warning_uncovered_train_gt': 228,
        'region_checkpoint_sha256': sha256(REGION_CKPT),
        'binary_manifest_sha256': sha256(BINARY_MANIFEST),
        'weak_manifest_sha256': sha256(WEAK_MANIFEST),
        'split_manifest_sha256': sha256(SPLIT_MANIFEST),
        'source_script_sha256': sha256(Path(__file__)),
        'validation_precondition': {'wsi': 57, 'gt': 549, 'candidates': 1964, 'threshold': 0.37, 'box_nms_iou': 0.50, 'center_match_radius': '2*patch_size'},
        'synchronized_plan': True,
        'synchronized_early_stopping': True,
    })
    train_emit_json('training_config.json', {
        'architecture': 'AuxMIL(TLSCandidateMIL binary + Linear(256,1) instance_head)',
        'input_dim': 1536, 'hidden_dim': 256, 'attention_dim': 128, 'num_classes': 2, 'dropout': 0.10,
        'arms': {'BAG_ONLY_CONTROL': {'instance_loss_weight': 0.0}, 'BAG_PLUS_INSTANCE': {'instance_loss_weight': 0.1}},
        'optimizer': {'name': 'AdamW', 'lr': 1e-4, 'weight_decay': 1e-4, 'batch_size': 64, 'gradient_clip': 10.0},
        'epochs': 6, 'patience': 2, 'seed': 42, 'sampling': 'historical WP50 sampler; same epoch plan and same augmentation positions for both arms',
        'augmentation': 'if Bag size >=16 keep round(0.90*K), min 4; selected positions applied to Feature/target/weight/mask together',
        'validation': {'wsi': 57, 'gt': 549, 'candidates': 1964, 'threshold': 0.37, 'box_nms_iou': 0.50},
        'secondary_oversampling': False, 'test_used': False,
    })
    report_lines = [
        '# TLS Instance + Candidate Bag Joint Supervision — Seed 42', '',
        '## Decision', '',
        '**Seed 42 completed for both matched arms. Seed 43/44 and ensemble were not started.**', '',
        f'- Synchronized stop: epoch **{stop_epoch}**, reason: `{stop_reason}`.',
        f'- Both arms used identical epoch sampling and augmentation plans; total optimizer updates are recorded in `experiment_comparison.csv`.',
        '', '## Fixed Validation workpoint', '',
        '- 57 WSI / 549 GT / 1964 real FCOS candidate Bags.',
        '- Probability threshold 0.37, Box NMS IoU 0.50, greedy center matching <= 2*patch_size.',
        '', '## Results', '',
        '| Arm | Best epoch | TP | FP | FN | Recall | Precision | F1 | FP/WSI | Count MAE |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in comparison:
        report_lines.append(f"| {row['arm']} | {row['best_epoch']} | {row['tp']} | {row['fp']} | {row['fn']} | {row['recall']:.4f} | {row['precision']:.4f} | {row['f1']:.4f} | {row['fp_per_wsi']:.2f} | {row['total_count_mae']:.4f} |")
    report_lines += [
        '', '## Diagnostics', '',
        '- `gt_bucket_recovery.csv` reports recovery of the historical 77 geometry-adequate FN bucket and the 83 adequate-support reference bucket.',
        '- Patch AUROC/AUPRC are explicitly geometric-proxy metrics, not histological instance labels.',
        '- `attention_diagnostics.csv` reports attention mass on Polygon-supporting patches.',
        '- The 228 Train-GT coverage warning from Stage A remains unchanged; no Validation FN/FP was used for training.',
        '- Checkpoints remain on HPC and are indexed by hash in `model_index.json`; they are not published to public GitHub.',
    ]
    train_emit_text('final_report.md', '\n'.join(report_lines) + '\n')
    return {'status': 'COMPLETED_SEED42', 'stop_epoch': stop_epoch, 'stop_reason': stop_reason, 'comparison': comparison, 'model_index': model_index}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['audit', 'smoke', 'all', 'train_seed42'], default='all')
    parser.add_argument('--device', default='cuda:6')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    device = resolve_device(args.device)
    train_slides = load_train_slides()
    split_info = split_audit(train_slides)
    base_rows, weak_pool, manifest_info = load_manifests()
    audit_rows, target_map, summary = audit_targets(train_slides, base_rows, weak_pool, manifest_info, split_info)
    init_state, init_info = load_aux_initial_state(42, device)
    emit_json('training_config.json', {
        'architecture': 'AuxMIL(TLSCandidateMIL binary + Linear(256,1) instance_head)',
        'input_dim': 1536, 'hidden_dim': 256, 'attention_dim': 128, 'num_classes': 2, 'dropout': 0.10,
        'arms': {'BAG_ONLY_CONTROL': {'instance_loss_weight': 0.0}, 'BAG_PLUS_INSTANCE': {'instance_loss_weight': 0.1}},
        'optimizer': {'name': 'AdamW', 'lr': 1e-4, 'weight_decay': 1e-4, 'gradient_clip': 10.0},
        'sampling': {'base': 'B6_wsi_balanced', 'weak_pool': 'conservative_weak real_fcos_proposal', 'replacement_probability': 0.20, 'weak_sample_weight': 0.50, 'secondary_oversampling': False},
        'smoke': {'batch_size': 64, 'seed': 42, 'optimizer_steps_per_arm': 1, 'full_training_started': args.stage == 'train_seed42'},
        'test_used': False, 'validation_loaded': False,
    })
    emit_json('provenance.json', provenance(init_info, split_info, manifest_info))
    if args.stage in {'smoke', 'all', 'train_seed42'}:
        smoke_result = train_run_smoke(binary.BinaryBagDataset(BINARY_MANIFEST, train_slides), weak_pool, target_map, device, init_info)
    else:
        smoke_result = {'status': 'NOT_RUN'}
    stage_a_ok = summary['status'] in {'PASS', 'PASS_WITH_WARNINGS'}
    stage_b_ok = smoke_result.get('status', 'PASS') == 'PASS'
    overall = 'PASS' if summary['status'] == 'PASS' and stage_b_ok else ('PASS_WITH_WARNINGS' if stage_a_ok and stage_b_ok else 'FAIL')
    preflight = {'stage_a_status': summary['status'], 'stage_b_status': smoke_result.get('status'), 'overall_status': overall, 'stage_a_summary': summary, 'stage_b_summary': smoke_result, 'test_used': False, 'validation_loaded': False}
    emit_json('preflight_summary.json', preflight)
    if args.stage == 'train_seed42':
        if not stage_a_ok or not stage_b_ok:
            raise RuntimeError(f'preflight gate failed: {preflight}')
        dataset = binary.BinaryBagDataset(BINARY_MANIFEST, train_slides)
        result = train_run_seed42(dataset, weak_pool, target_map, init_state, init_info, device, split_info, manifest_info)
        print(json.dumps(result, ensure_ascii=False, default=str), flush=True)
    else:
        print(json.dumps({'status': overall, 'stage_a': summary['status'], 'stage_b': smoke_result.get('status'), 'train_bags': manifest_info['binary_training_rows'], 'weak_pool': manifest_info['wp50_weak_pool_rows'], 'test_used': False}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
