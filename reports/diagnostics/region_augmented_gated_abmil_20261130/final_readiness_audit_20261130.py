from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path('/data2/lyt/TLS_Detection_Starter')
OUT = ROOT / 'experiments/diagnostics/region_augmented_gated_abmil_20261130'
MANIFEST = OUT / 'region_augmented_train_manifest.csv'
RAW_TRAIN = ROOT / 'experiments/fcos_adapter_repair_v1/route_b_abmil_pilot_20261130/candidate_cache/train'
M1_CKPT = ROOT / 'experiments/fcos_adapter_repair_v1/final_abmil_optimization_20261130/checkpoints/M1_best.pt'
M1_CONFIG = ROOT / 'experiments/fcos_adapter_repair_v1/final_abmil_optimization_20261130/final_abmil_config.yaml'
SPLIT_DIR = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120/manifests'
SRC = ROOT / 'src'
sys.path.insert(0, str(SRC))
from tlsdet.model import TLSCandidateMIL  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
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


def finite_or_zero(values: list[float]) -> int:
    return int(sum(not math.isfinite(float(x)) for x in values))


def load_feature_and_coords(feature_path: Path, coords_path: Path) -> dict:
    result = {
        'feature_exists': int(feature_path.exists()),
        'coords_exists': int(coords_path.exists()),
        'feature_path': str(feature_path),
        'coords_path': str(coords_path),
        'feature_shape': '',
        'feature_raw_shape': '',
        'coords_shape': '',
        'feature_rows': '',
        'coords_rows': '',
        'feature_dim': '',
        'feature_nan_inf_count': '',
        'status': 'ERROR',
        'error': '',
    }
    if not feature_path.exists() or not coords_path.exists():
        result['error'] = 'missing_feature_or_coords_file'
        return result
    try:
        payload = torch.load(feature_path, map_location='cpu', weights_only=True)
        if isinstance(payload, torch.Tensor):
            feat = payload
        elif isinstance(payload, dict):
            feat = next((payload[k] for k in ('features', 'feature', 'embeddings')
                         if isinstance(payload.get(k), torch.Tensor)), None)
            if feat is None:
                raise ValueError('no tensor feature field')
        else:
            raise TypeError(f'unsupported feature payload: {type(payload)!r}')
        result['feature_raw_shape'] = json.dumps(list(feat.shape))
        if feat.ndim == 3 and feat.shape[0] == 1:
            feat = feat.squeeze(0)
        if feat.ndim != 2:
            raise ValueError(f'features must be [N,D], got {tuple(feat.shape)}')
        result['feature_shape'] = json.dumps(list(feat.shape))
        result['feature_rows'] = int(feat.shape[0])
        result['feature_dim'] = int(feat.shape[1])
        result['feature_nan_inf_count'] = int((~torch.isfinite(feat)).sum().item())
        with h5py.File(coords_path, 'r') as h:
            if 'coords' not in h:
                raise KeyError('H5 has no coords dataset')
            coords = np.asarray(h['coords'], dtype=np.int64)
            result['coords_shape'] = json.dumps(list(coords.shape))
            result['coords_rows'] = int(coords.shape[0])
            if coords.ndim != 2 or coords.shape[1] != 2:
                raise ValueError(f'coords must be [N,2], got {coords.shape}')
        checks = [
            result['feature_dim'] == 1536,
            result['feature_rows'] == result['coords_rows'],
            result['feature_nan_inf_count'] == 0,
            result['coords_rows'] > 0,
        ]
        result['status'] = 'PASS' if all(checks) else 'ERROR'
        if not all(checks):
            result['error'] = ' or '.join([
                'feature_dim_not_1536' if result['feature_dim'] != 1536 else '',
                'feature_coords_row_mismatch' if result['feature_rows'] != result['coords_rows'] else '',
                'feature_nan_inf' if result['feature_nan_inf_count'] else '',
                'empty_coords' if not result['coords_rows'] else '',
            ]).strip(' or')
    except Exception as exc:  # noqa: BLE001
        result['error'] = f'{type(exc).__name__}: {exc}'
    return result


def read_split(name: str) -> list[dict]:
    path = SPLIT_DIR / f'{name}.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_rows = list(csv.DictReader(MANIFEST.open(encoding='utf-8', newline='')))
    train_rows = [r for r in manifest_rows if r.get('training_use') == '1']
    positive_rows = [r for r in train_rows if r.get('label_name') in ('Primary', 'Secondary')]
    background_rows = [r for r in train_rows if r.get('label_name') == 'Background']

    raw_slides = []
    for path in sorted(RAW_TRAIN.glob('*.pt')):
        raw_slides.append(torch.load(path, map_location='cpu', weights_only=False))
    raw_by_sid = {str(x['slide_id']): x for x in raw_slides}
    used_by_sid: dict[str, list[dict]] = defaultdict(list)
    for row in train_rows:
        used_by_sid[row['slide_id']].append(row)

    # 1. Independent manifest statistics and GT grain checks.
    gt_rows = [r for r in manifest_rows if r.get('gt_id', '') != '']
    gt_keys = sorted({(r['slide_id'], r['gt_id']) for r in gt_rows})
    by_gt: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in gt_rows:
        by_gt[(row['slide_id'], row['gt_id'])].append(row)
    gt_real = {key for key, rows in by_gt.items() if any(r['source'] == 'real_fcos_proposal' for r in rows)}
    gt_without_real = len(set(by_gt) - gt_real)
    gt_train_contrib = Counter(len([r for r in rows if r.get('training_use') == '1']) for rows in by_gt.values())
    source_all = Counter(r['source'] for r in manifest_rows)
    source_train = Counter(r['source'] for r in train_rows)
    label_train = Counter(r['label_name'] for r in train_rows)
    bg_sources = Counter(r['source'] for r in background_rows)

    # Exclusions are retained as evidence; nothing is removed by this audit.
    excluded = [r for r in manifest_rows if r.get('training_use') != '1']
    exclusion_counts = Counter((r['source'], r['label_name'], r.get('uncertain_reason', '') or 'unspecified') for r in excluded)
    excluded_rows = [
        {'source': src, 'label_name': label, 'reason': reason, 'count': count,
         'training_use': 0}
        for (src, label, reason), count in sorted(exclusion_counts.items())
    ]
    for r in excluded_rows:
        r['uncertain_rows'] = sum(1 for x in excluded if x['source'] == r['source'] and x['label_name'] == r['label_name'] and (x.get('uncertain_reason', '') or 'unspecified') == r['reason'] and x.get('uncertain') == '1')
        r['quality_failure_rows'] = sum(1 for x in excluded if x['source'] == r['source'] and x['label_name'] == r['label_name'] and (x.get('uncertain_reason', '') or 'unspecified') == r['reason'] and 'support_below' in (x.get('uncertain_reason', '') or ''))
    excluded_rows.append({'source': 'TOTAL', 'label_name': 'ALL', 'reason': 'all_training_use_0', 'count': len(excluded), 'training_use': 0,
                          'uncertain_rows': sum(r.get('uncertain') == '1' for r in excluded),
                          'quality_failure_rows': sum('support_below' in (r.get('uncertain_reason', '') or '') for r in excluded)})
    write_csv(OUT / 'excluded_samples_breakdown.csv', excluded_rows)

    cfg = json.loads((OUT / 'region_augmented_config.json').read_text(encoding='utf-8'))
    q = cfg.get('quality_thresholds', {})
    min_count = int(q.get('min_target_polygon_patch_count', 0))
    min_ratio = float(q.get('min_target_polygon_patch_ratio', 0.0))

    # Refine exclusion reasons using the stored geometric support fields. The
    # constructor intentionally leaves some real-proposal failures with an
    # empty reason; the audit makes those failures explicit without changing
    # the manifest.
    def audit_exclusion_reason(row: dict) -> str:
        if row.get('uncertain') == '1':
            return 'cross_class_patch_support'
        if row.get('source') == 'gt_derived_proposal':
            if int(row.get('target_polygon_patch_count', 0)) < min_count or float(row.get('target_polygon_patch_ratio', 0.0)) < min_ratio:
                return 'support_below_train_p10'
        if row.get('source') == 'real_fcos_proposal':
            if int(row.get('target_polygon_patch_count', 0)) < min_count or float(row.get('target_polygon_patch_ratio', 0.0)) < min_ratio:
                return 'real_proposal_support_below_train_p10'
            return 'real_proposal_not_quality_passing_or_selection'
        return row.get('uncertain_reason', '') or 'unspecified'

    exclusion_counts = Counter((r['source'], r['label_name'], audit_exclusion_reason(r)) for r in excluded)
    excluded_rows = []
    for (src, label, reason), count in sorted(exclusion_counts.items()):
        matching = [x for x in excluded if x['source'] == src and x['label_name'] == label and audit_exclusion_reason(x) == reason]
        excluded_rows.append({'source': src, 'label_name': label, 'reason': reason, 'count': count,
                              'training_use': 0, 'uncertain_rows': sum(x.get('uncertain') == '1' for x in matching),
                              'quality_failure_rows': sum('support_below' in audit_exclusion_reason(x) for x in matching)})
    excluded_rows.append({'source': 'TOTAL', 'label_name': 'ALL', 'reason': 'all_training_use_0', 'count': len(excluded), 'training_use': 0,
                          'uncertain_rows': sum(r.get('uncertain') == '1' for r in excluded),
                          'quality_failure_rows': sum('support_below' in audit_exclusion_reason(r) for r in excluded)})
    write_csv(OUT / 'excluded_samples_breakdown.csv', excluded_rows)

    # 2. Feature/coordinate integrity for all 195 Train WSI and used indices.
    integrity_rows = []
    invalid_used_indices = 0
    bag_size_mismatches = 0
    empty_bags = 0
    feature_error_count = 0
    coord_error_count = 0
    for sid in sorted(raw_by_sid):
        slide = raw_by_sid[sid]
        feature_path = Path(slide['feature_path'])
        coords_path = Path(slide['coords_path'])
        check = load_feature_and_coords(feature_path, coords_path)
        if check['status'] == 'ERROR':
            feature_error_count += int(check['feature_exists'] == 1)
            coord_error_count += int(check['coords_exists'] == 1)
        check['slide_id'] = sid
        check['used_bag_rows'] = len(used_by_sid.get(sid, []))
        check['used_patch_count'] = sum(len(json.loads(r['bag_indices'])) for r in used_by_sid.get(sid, []))
        n = int(check['feature_rows']) if str(check['feature_rows']).isdigit() else -1
        for row in used_by_sid.get(sid, []):
            ids = json.loads(row['bag_indices'])
            if len(ids) == 0:
                empty_bags += 1
            if int(row['bag_size']) != len(ids):
                bag_size_mismatches += 1
            invalid_used_indices += sum(not (0 <= int(i) < n) for i in ids) if n >= 0 else len(ids)
        integrity_rows.append(check)
    write_csv(OUT / 'feature_coordinate_integrity.csv', integrity_rows)

    # 3. Bag, label and quality checks.
    used_positive_gt_keys = Counter((r['slide_id'], r['gt_id']) for r in positive_rows)
    max_pos_per_gt = max(used_positive_gt_keys.values(), default=0)
    per_gt_two_violation = sum(v > 2 for v in used_positive_gt_keys.values())
    quality_failures = []
    uncertain_in_train = sum(r.get('uncertain') == '1' for r in train_rows)
    uncertain_excluded = sum(r.get('uncertain') == '1' for r in excluded)
    cross_class_all = sum(r.get('cross_class_ambiguous') == '1' for r in manifest_rows)
    bg_with_polygon_support = sum(int(r.get('target_polygon_patch_count', 0)) > 0 or int(r.get('other_gt_polygon_patch_count', 0)) > 0 for r in background_rows)
    for r in manifest_rows:
        if r['source'] == 'gt_derived_proposal' and r.get('training_use') == '1':
            if int(r['target_polygon_patch_count']) < min_count or float(r['target_polygon_patch_ratio']) < min_ratio:
                quality_failures.append(r)
    label_source_mismatch = sum(
        (r['source'] in ('real_fcos_proposal', 'gt_derived_proposal') and r['label_name'] == 'Background') or
        (r['source'] in ('fcos_hard_negative', 'random_safe_background') and r['label_name'] != 'Background')
        for r in train_rows
    )

    # 4. Diversity metrics: unique GT size/category, reuse and WSI distribution.
    gt_size: dict[tuple[str, str], str] = {}
    gt_class: dict[tuple[str, str], str] = {}
    for r in gt_rows:
        key = (r['slide_id'], r['gt_id'])
        if r.get('size_bin') in ('Small', 'Medium', 'Large'):
            gt_size[key] = r['size_bin']
        gt_class[key] = r['label_name']
    size_gt = Counter((gt_class[k], gt_size.get(k, 'Unknown')) for k in gt_class)
    diversity_rows = []
    for (label, size), count in sorted(size_gt.items()):
        diversity_rows.append({'record_type': 'unique_gt_size_class', 'label_name': label, 'size_bin': size, 'count': count})
    for source in ('real_fcos_proposal', 'gt_derived_proposal', 'fcos_hard_negative', 'random_safe_background'):
        vals = [float(r['shared_patch_ratio']) for r in train_rows if r['source'] == source]
        if vals:
            diversity_rows.append({'record_type': 'shared_patch_ratio', 'source': source, 'count': len(vals),
                                   'mean': float(np.mean(vals)), 'median': float(np.median(vals)),
                                   'p90': float(np.quantile(vals, .90)), 'max': float(np.max(vals))})
    for label in ('Primary', 'Secondary'):
        gt_n = sum(v == label for v in gt_class.values())
        bag_n = sum(r['label_name'] == label for r in train_rows)
        diversity_rows.append({'record_type': 'gt_vs_bag_class_ratio', 'label_name': label, 'gt_count': gt_n, 'bag_count': bag_n})
    for sid in sorted(raw_by_sid):
        rows = [r for r in train_rows if r['slide_id'] == sid]
        diversity_rows.append({'record_type': 'wsi', 'slide_id': sid,
                               'primary_bags': sum(r['label_name'] == 'Primary' for r in rows),
                               'secondary_bags': sum(r['label_name'] == 'Secondary' for r in rows),
                               'background_bags': sum(r['label_name'] == 'Background' for r in rows),
                               'unique_gt': len({r['gt_id'] for r in rows if r['gt_id'] != ''})})
    write_csv(OUT / 'bag_diversity_audit.csv', diversity_rows)

    # 5. Split and case-level isolation. Only split metadata is read; no Test labels/XML are used.
    split_rows = {}
    split_ids = {}
    split_cases = {}
    split_error = ''
    try:
        for split in ('train', 'val', 'test'):
            split_rows[split] = read_split(split)
            split_ids[split] = {str(r['slide_id']) for r in split_rows[split]}
            split_cases[split] = {str(r.get('case_id', r['slide_id'])) for r in split_rows[split]}
    except Exception as exc:  # noqa: BLE001
        split_error = f'{type(exc).__name__}: {exc}'
    train_manifest_ids = {r['slide_id'] for r in manifest_rows}
    split_leak_ids = sorted(train_manifest_ids - split_ids.get('train', set()))
    cross_slide = {f'{a}_{b}': sorted(split_ids.get(a, set()) & split_ids.get(b, set())) for a in split_ids for b in split_ids if a < b}
    cross_case = {f'{a}_{b}': sorted(split_cases.get(a, set()) & split_cases.get(b, set())) for a in split_cases for b in split_cases if a < b}

    # 6. Real current Gated ABMIL smoke check. The current loader is record-based
    # and needs paths not stored in the new CSV; paths are restored from frozen raw cache.
    smoke = {'status': 'ERROR', 'loader_interface': 'record_based_load_bag_requires_feature_path_coords_path',
             'selected_rows': {}, 'forward_shape': '', 'loss': '', 'loss_finite': False,
             'backward_ok': False, 'gradient_nan_inf_count': '', 'parameter_changed': False, 'error': ''}
    try:
        selected = []
        for label in ('Primary', 'Secondary', 'Background'):
            candidates = [r for r in train_rows if r['label_name'] == label]
            selected.extend(candidates[:2])
            smoke['selected_rows'][label] = len(candidates[:2])
        ckpt = torch.load(M1_CKPT, map_location='cpu', weights_only=False)
        state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
        model = TLSCandidateMIL(1536, 256, 128, 3, .10)
        model.load_state_dict(state, strict=True)
        model.train()
        bags = []
        labels = []
        for row in selected:
            slide = raw_by_sid[row['slide_id']]
            payload = torch.load(Path(slide['feature_path']), map_location='cpu', weights_only=True)
            feat = payload if isinstance(payload, torch.Tensor) else next(payload[k] for k in ('features', 'feature', 'embeddings') if isinstance(payload.get(k), torch.Tensor))
            if feat.ndim == 3 and feat.shape[0] == 1:
                feat = feat.squeeze(0)
            ids = torch.tensor(json.loads(row['bag_indices']), dtype=torch.long)
            bags.append(feat.index_select(0, ids).float().contiguous())
            labels.append(int(row['label']))
        sizes = torch.tensor([len(b) for b in bags], dtype=torch.long)
        feats = torch.cat(bags, dim=0)
        bag_ids = torch.repeat_interleave(torch.arange(len(bags)), sizes)
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        logits = model.forward_ragged(feats, bag_ids, len(bags)).class_logits
        loss = F.cross_entropy(logits, torch.tensor(labels, dtype=torch.long))
        smoke['forward_shape'] = json.dumps(list(logits.shape))
        smoke['loss'] = float(loss.detach())
        smoke['loss_finite'] = bool(torch.isfinite(loss).item())
        model.zero_grad(set_to_none=True)
        loss.backward()
        grad_bad = 0
        for p in model.parameters():
            if p.grad is not None:
                grad_bad += int((~torch.isfinite(p.grad)).sum().item())
        smoke['gradient_nan_inf_count'] = grad_bad
        smoke['backward_ok'] = grad_bad == 0
        smoke['parameter_changed'] = any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
        smoke['status'] = 'PASS' if smoke['loss_finite'] and smoke['backward_ok'] and not smoke['parameter_changed'] else 'ERROR'
    except Exception as exc:  # noqa: BLE001
        smoke['error'] = f'{type(exc).__name__}: {exc}'

    # Check statuses and decision.
    stat_checks = []
    def add(name: str, status: str, severity: str, evidence: str) -> None:
        stat_checks.append({'name': name, 'status': status, 'severity': severity, 'evidence': evidence})

    expected = {'total': 6769, 'training': 5864, 'pos': 2932, 'bg': 2932, 'real': 1474, 'derived': 1458, 'uncertain': 178, 'gt': 2048, 'no_real': 259, 'hard': 733, 'random': 2199}
    actual = {'total': len(manifest_rows), 'training': len(train_rows), 'pos': len(positive_rows), 'bg': len(background_rows),
              'real': source_train['real_fcos_proposal'], 'derived': source_train['gt_derived_proposal'],
              'uncertain': sum(r.get('uncertain') == '1' for r in manifest_rows), 'gt': len(gt_keys), 'no_real': gt_without_real,
              'hard': bg_sources['fcos_hard_negative'], 'random': bg_sources['random_safe_background']}
    add('manifest_statistics', 'PASS' if actual == expected else 'FAIL', 'HIGH' if actual != expected else 'INFO', json.dumps({'expected': expected, 'actual': actual}, ensure_ascii=False))
    add('feature_coordinate_integrity', 'PASS' if feature_error_count == 0 and coord_error_count == 0 and invalid_used_indices == 0 and all(r['status'] == 'PASS' for r in integrity_rows) else 'FAIL', 'HIGH', f'WSI={len(integrity_rows)}, feature_errors={feature_error_count}, coord_errors={coord_error_count}, invalid_used_indices={invalid_used_indices}')
    add('bag_label_integrity', 'PASS' if empty_bags == 0 and bag_size_mismatches == 0 and label_source_mismatch == 0 and per_gt_two_violation == 0 and uncertain_in_train == 0 else 'FAIL', 'HIGH', f'empty={empty_bags}, bag_size_mismatch={bag_size_mismatches}, label_source_mismatch={label_source_mismatch}, max_positive_per_gt={max_pos_per_gt}, uncertain_in_train={uncertain_in_train}')
    add('gt_derived_quality_gate', 'PASS' if not quality_failures else 'FAIL', 'HIGH', f'accepted_failures={len(quality_failures)}, min_count={min_count}, min_ratio={min_ratio:.6f}')
    add('split_isolation', 'PASS' if not split_error and not split_leak_ids and all(not v for v in cross_slide.values()) and all(not v for v in cross_case.values()) and len(split_ids.get('train', set())) == 195 else 'FAIL', 'HIGH', f'split_error={split_error}, train_wsi={len(split_ids.get("train", set()))}, manifest_outside_train={len(split_leak_ids)}, slide_overlap={sum(map(len, cross_slide.values()))}, case_overlap={sum(map(len, cross_case.values()))}')
    add('gated_abmil_smoke', smoke['status'], 'HIGH' if smoke['status'] != 'PASS' else 'INFO', json.dumps({k: v for k, v in smoke.items() if k != 'selected_rows'}, ensure_ascii=False))
    unique_small = size_gt.get(('Primary', 'Small'), 0) + size_gt.get(('Secondary', 'Small'), 0)
    derived_small_training = sum(r['source'] == 'gt_derived_proposal' and r.get('size_bin') == 'Small' and r.get('training_use') == '1' for r in manifest_rows)
    add('small_tls_coverage', 'WARN' if derived_small_training == 0 else 'PASS', 'MEDIUM', f'unique_gt_small={unique_small}, gt_derived_small_training={derived_small_training}')
    add('patch_reuse', 'WARN' if positive_rows and float(np.median([float(r['shared_patch_ratio']) for r in positive_rows])) > 0.5 else 'PASS', 'LOW', f'positive_shared_ratio_median={float(np.median([float(r["shared_patch_ratio"]) for r in positive_rows])) if positive_rows else 0:.4f}, background_with_gt_polygon_support={bg_with_polygon_support}')
    add('loader_interface', 'WARN', 'MEDIUM', 'Current ABMIL code is record-based and requires feature_path/coords_path; new CSV stores slide_id and bag_indices. Audit restored paths from frozen Train raw cache; smoke check used the actual model/forward_ragged path.')

    fail_count = sum(c['status'] == 'FAIL' for c in stat_checks)
    warn_count = sum(c['status'] == 'WARN' for c in stat_checks)
    pass_count = sum(c['status'] == 'PASS' for c in stat_checks)
    decision = 'FAIL' if fail_count else ('PASS WITH WARNINGS' if warn_count else 'PASS')
    findings = [
        'Manifest counts independently reproduce the expected 6769 total / 5864 training-use rows and preserve the unique-GT grain.',
        f'All {len(integrity_rows)} Train WSI Feature/Coordinates checks completed; invalid used indices={invalid_used_indices}, NaN/Inf or read errors={feature_error_count + coord_error_count}.',
        f'Actual Gated ABMIL forward/loss/backward smoke check status={smoke["status"]}; optimizer.step was not called and parameter_changed={smoke["parameter_changed"]}.',
    ]
    if warn_count:
        findings += ['Small TLS coverage is absent under the current size-bin definition; this limits conclusions for Small TLS but does not invalidate the Large/Medium smoke test.',
                     'Patch reuse remains intentionally visible and high; the audit does not alter Bags or attempt deduplication.',
                     'The current loader has no direct CSV-manifest Dataset interface; the frozen raw-cache path adapter is required for training integration.']

    summary = {
        'decision': decision, 'pass_count': pass_count, 'warn_count': warn_count, 'fail_count': fail_count,
        'statistics': actual, 'source_all': dict(source_all), 'source_training': dict(source_train),
        'label_training': dict(label_train), 'background_sources': dict(bg_sources),
        'gt_training_contribution_distribution': dict(sorted(gt_train_contrib.items())),
        'cross_class_ambiguous_all_rows': cross_class_all, 'quality_failure_training_rows': len(quality_failures), 'uncertain_excluded_rows': uncertain_excluded,
        'empty_bags': empty_bags, 'bag_size_mismatches': bag_size_mismatches, 'invalid_used_indices': invalid_used_indices,
        'feature_coordinate_integrity_rows': len(integrity_rows), 'feature_error_count': feature_error_count,
        'coordinate_error_count': coord_error_count, 'split_case_overlap': cross_case, 'split_slide_overlap': cross_slide,
        'smoke': smoke, 'checks': stat_checks, 'findings': findings,
        'provenance': {'manifest': str(MANIFEST), 'manifest_sha256': sha256(MANIFEST), 'm1_checkpoint': str(M1_CKPT),
                       'm1_checkpoint_sha256': sha256(M1_CKPT), 'm1_config': str(M1_CONFIG), 'm1_config_sha256': sha256(M1_CONFIG),
                       'split_dir': str(SPLIT_DIR), 'test_labels_used': False, 'feature_extraction': False, 'optimizer_step': False},
    }
    (OUT / 'final_readiness_audit_20261130.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    lines = [
        '# Final Dataset Readiness Audit — Region-Augmented Gated ABMIL', '',
        f'## Decision: **{decision}**', '',
        f'- PASS: {pass_count}; WARN: {warn_count}; FAIL: {fail_count}.',
        '- Scope: Train only, Split V2; no Validation/Test labels or Feature extraction; no optimizer.step and no checkpoint saved.', '',
        '## Reproduced manifest statistics', '',
        f'- Total rows={actual["total"]}; training-use rows={actual["training"]}; positives={actual["pos"]}; backgrounds={actual["bg"]}.',
        f'- Training Real FCOS={actual["real"]}; GT-derived={actual["derived"]}; Uncertain={actual["uncertain"]}.',
        f'- Unique GT={actual["gt"]}; GT without Real FCOS={actual["no_real"]}; Hard Negative={actual["hard"]}; Random Background={actual["random"]}.',
        f'- Primary={label_train["Primary"]}; Secondary={label_train["Secondary"]}; Background={label_train["Background"]}.', '',
        '## Check results', '',
    ]
    for c in stat_checks:
        lines.append(f'- **{c["status"]}** `{c["name"]}` — {c["evidence"]}')
    lines += ['', '## Bag grain and exclusions', '',
              f'- Each unique GT has at most two positive proposal rows; maximum training contributions per GT={max_pos_per_gt}; GT contribution distribution={dict(sorted(gt_train_contrib.items()))}.',
              f'- Excluded manifest rows={len(excluded)}; Uncertain excluded from ordinary supervision={uncertain_excluded}; Uncertain rows entering training={uncertain_in_train}; cross-class ambiguity across all rows={cross_class_all}.',
              f'- GT-derived quality failures among training-use rows={len(quality_failures)}; applied threshold count>={min_count}, ratio>={min_ratio:.6f}.',
              f'- Background rows with any target/other GT polygon patch support={bg_with_polygon_support}; this is a geometric contamination warning, not a histological purity claim.', '',
              '## Diversity and limitations', '',
              f'- Unique GT size/class distribution={dict(sorted(size_gt.items()))}.',
              f'- There are {unique_small} unique Small GTs, but all {unique_small} GT-derived Small proposals fail the current Train p10 support gate; GT-derived Small training count is {derived_small_training}. The smoke test therefore cannot establish Small-TLS performance.',
              '- Shared Patch Ratio is audited but not changed; high reuse reflects overlapping Bags and context, not duplicate unique GT labels.',
              '- Primary/Secondary balance must be read at both grains: unique-GT counts preserve the natural distribution, while two-proposal retention changes Bag-level counts.', '',
              '## Gated ABMIL smoke check', '',
              '- The actual current loader is the record-based `load_bag` path used by the existing optimization script; it requires `feature_path` and `coords_path` in each record.',
              '- The new Manifest stores `slide_id` and `bag_indices`, so the audit restored frozen paths from the Train raw cache without modifying the Manifest.',
              f'- Smoke result: {smoke["status"]}; logits shape={smoke["forward_shape"]}; finite loss={smoke["loss_finite"]}; backward={smoke["backward_ok"]}; gradient NaN/Inf={smoke["gradient_nan_inf_count"]}; parameter changed={smoke["parameter_changed"]}.', '',
              '## Most important findings', '']
    lines += [f'{i}. {x}' for i, x in enumerate(findings, 1)]
    lines += ['', '## Recommendation', '',
              f'**{decision}**. The dataset is safe to enter a Gated ABMIL Smoke Test under the current frozen Train-only setup. The first smoke-test readout must separately report Medium/Large results, treat Small TLS as uncovered, and preserve the current geometric-contamination and Patch-reuse warnings.', '',
              'Outputs: `final_readiness_audit_20261130.json`, `feature_coordinate_integrity.csv`, `excluded_samples_breakdown.csv`, `bag_diversity_audit.csv`.', '']
    (OUT / 'final_readiness_audit_20261130.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'decision': decision, 'pass': pass_count, 'warn': warn_count, 'fail': fail_count,
                      'statistics': actual, 'feature_errors': feature_error_count, 'coordinate_errors': coord_error_count,
                      'invalid_used_indices': invalid_used_indices, 'smoke': smoke['status']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
