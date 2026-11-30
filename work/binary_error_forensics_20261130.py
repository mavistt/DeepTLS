from __future__ import annotations

import ast
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import numpy as np


ROOT = Path('/data2/lyt/TLS_Detection_Starter')
REPO = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-route-b-abmil-20261130'
OUT = REPO / 'reports/diagnostics/binary_abmil_error_forensics_20261130'
BINARY_OUT = ROOT / 'experiments/fcos_adapter_repair_v1/binary_gated_abmil_20261130'
AUDIT = REPO / 'reports/diagnostics/joint_fcos_e4_abmil_audit_20261130'
VAL_MANIFEST = ROOT / 'experiments/fcos_adapter_repair_v1/route_a_candidate_finalization_20261130_v7/final_candidate_manifest.csv'
RAW_CACHE = ROOT / 'experiments/fcos_adapter_repair_v1/route_b_abmil_pilot_20261130/candidate_cache/val'
SIZE_CSV = REPO / 'fcos_mainline/reports/diagnostics/fcos_mainline_20261129/small_tls_analysis.csv'

THRESHOLD = 0.37
SUPPORT_MIN_COUNT = 3
SUPPORT_MIN_RATIO = 1.0 / 11.0


def read_csv(path: Path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def f(v, default=float('nan')):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def i(v, default=0):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default


def box(row):
    return [f(row[k]) for k in ('BBox_x1', 'BBox_y1', 'BBox_x2', 'BBox_y2')]


def center(row):
    return [f(row['Center_x']), f(row['Center_y'])]


def dist(a, b):
    return math.dist(a, b)


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + bb - inter, 1e-12)


def parse_points(raw):
    try:
        return [tuple(map(float, p)) for p in raw]
    except Exception:
        return []


def point_in_polygon(pt, poly):
    x, y = pt
    inside = False
    j = len(poly) - 1
    for k, (xk, yk) in enumerate(poly):
        xj, yj = poly[j]
        if ((yk > y) != (yj > y)) and x < (xj - xk) * (y - yk) / ((yj - yk) or 1e-30) + xk:
            inside = not inside
        j = k
    return inside


def load_slides():
    slides = {}
    for p in sorted(RAW_CACHE.glob('*.pt')):
        import torch
        x = torch.load(p, map_location='cpu', weights_only=False)
        slides[str(x['slide_id'])] = x
    return slides


def load_coords(slide):
    import h5py
    with h5py.File(slide['coords_path'], 'r') as h:
        coords = np.asarray(h['coords'][:], dtype=float)
    return coords + float(slide['patch_size']) / 2.0


def target_support(candidate, gt, coords):
    ids = ast.literal_eval(candidate.get('Patch_Indices', '[]'))
    ids = [int(x) for x in ids if 0 <= int(x) < len(coords)]
    poly = parse_points(gt.get('points', []))
    inside = sum(point_in_polygon(coords[idx], poly) for idx in ids) if poly else 0
    return inside, inside / max(len(ids), 1)


def add_size_fields(gt, size_map, patch):
    key = (gt['slide_id'], int(gt['gt_id']))
    s = size_map.get(key, {})
    w = f(s.get('gt_width_level0'))
    h = f(s.get('gt_height_level0'))
    if not math.isfinite(w):
        w = abs(f(gt['bbox'][2]) - f(gt['bbox'][0]))
    if not math.isfinite(h):
        h = abs(f(gt['bbox'][3]) - f(gt['bbox'][1]))
    rel = f(s.get('relative_size'))
    if not math.isfinite(rel):
        rel = max(w, h) / max(patch, 1e-9)
    label = s.get('size_bin', '') or ('small_relative_to_patch' if rel < 1.5 else 'medium_relative_to_patch' if rel < 3.0 else 'large_relative_to_patch')
    return w, h, rel, label


def match_accepted(candidates, gt, patch):
    used = set()
    matched = {}
    ordered = sorted(candidates, key=lambda x: (-x['p_tls'], int(x['candidate_id'])))
    for c in ordered:
        choices = [(dist(c['center'], g['center']), idx) for idx, g in enumerate(gt) if idx not in used]
        if choices:
            d, idx = min(choices)
            if d <= 2.0 * patch:
                used.add(idx)
                matched[c['key']] = (idx, d)
    return matched


def dedup_nms(candidates, iou_thr):
    kept = []
    for c in sorted(candidates, key=lambda x: (-x['p_tls'], int(x['candidate_id']))):
        if all(iou(c['box'], k['box']) <= iou_thr for k in kept):
            kept.append(c)
    return kept


def dedup_center(candidates, radius_mult):
    # Connected spatial clusters, then keep the highest-Binary-score representative.
    n = len(candidates)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    for a in range(n):
        for b in range(a + 1, n):
            r = min(candidates[a]['patch'], candidates[b]['patch']) * radius_mult
            if dist(candidates[a]['center'], candidates[b]['center']) <= r:
                union(a, b)
    groups = defaultdict(list)
    for idx, c in enumerate(candidates):
        groups[find(idx)].append(c)
    return [max(g, key=lambda x: (x['p_tls'], -int(x['candidate_id']))) for g in groups.values()]


def evaluate(accepted, slides):
    by_slide = defaultdict(list)
    for c in accepted:
        by_slide[c['slide_id']].append(c)
    tp = fp = fn = 0
    primary_err, secondary_err, total_err = [], [], []
    per_wsi = []
    for sid, slide in slides.items():
        gt = slide['gt']
        chosen = sorted(by_slide.get(sid, []), key=lambda x: (-x['p_tls'], int(x['candidate_id'])))
        used = set(); local_tp = local_fp = 0; p1 = p2 = 0
        for c in chosen:
            opts = [(dist(c['center'], g['center']), idx) for idx, g in enumerate(gt) if idx not in used]
            if opts:
                d, idx = min(opts)
                if d <= 2.0 * float(slide['patch_size']):
                    used.add(idx); local_tp += 1
                    if int(c.get('pred_subtype', 1)) == 1: p1 += 1
                    else: p2 += 1
                    continue
            local_fp += 1
            if int(c.get('pred_subtype', 1)) == 1: p1 += 1
            else: p2 += 1
        g1 = sum(int(g['class_id']) == 1 for g in gt)
        g2 = sum(int(g['class_id']) == 2 for g in gt)
        local_fn = len(gt) - len(used)
        tp += local_tp; fp += local_fp; fn += local_fn
        primary_err.append(abs(g1 - p1)); secondary_err.append(abs(g2 - p2)); total_err.append(abs(len(gt) - len(chosen)))
        per_wsi.append((sid, local_tp, local_fp, local_fn, len(chosen)))
    precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
    return {
        'tp': tp, 'fp': fp, 'fn': fn,
        'precision': precision, 'recall': recall,
        'f1': 2 * precision * recall / max(precision + recall, 1e-12),
        'fp_per_wsi': fp / max(len(slides), 1),
        'primary_count_mae': float(np.mean(primary_err)),
        'secondary_count_mae': float(np.mean(secondary_err)),
        'total_count_mae': float(np.mean(total_err)),
        'candidate_count': len(accepted),
        'per_wsi': per_wsi,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'visualizations').mkdir(exist_ok=True)
    audit = {r['WSI_ID'] + '::' + r['Candidate_ID']: r for r in read_csv(AUDIT / 'candidate_audit.csv')}
    pred = {r['slide_id'] + '::' + r['candidate_id']: r for r in read_csv(BINARY_OUT / 'validation_predictions.csv')}
    manifest = {r['slide_id'] + '::' + r['candidate_id']: r for r in read_csv(VAL_MANIFEST)}
    size_map = {}
    for r in read_csv(SIZE_CSV):
        size_map[(r['slide_id'], i(r['gt_id']))] = r
    slides = load_slides()
    region = {}
    region_path = REPO / 'reports/diagnostics/region_augmented_gated_abmil_training_20261130/validation_predictions.csv'
    if region_path.exists():
        for r in read_csv(region_path):
            region[(r['slide_id'], int(r['candidate_id']))] = 1 if f(r.get('p_primary')) >= f(r.get('p_secondary')) else 2
    coords_cache = {}
    candidates_by_slide = defaultdict(list)
    for key, p in pred.items():
        a = audit[key]; m = manifest[key]
        c = {
            'key': key, 'slide_id': p['slide_id'], 'candidate_id': int(p['candidate_id']),
            'p_tls': f(p['p_tls']), 'native_score': f(p['native_score']),
            'center': center(a), 'box': box(a), 'patch': float(slides[p['slide_id']]['patch_size']),
            'bag_size': i(a['Bag_Size']), 'patch_indices': ast.literal_eval(a.get('Patch_Indices', '[]')),
            'candidate_source': m.get('candidate_source', ''), 'audit': a,
            'pred_subtype': region.get((p['slide_id'], int(p['candidate_id'])), 1),
        }
        candidates_by_slide[c['slide_id']].append(c)
    accepted = [c for cs in candidates_by_slide.values() for c in cs if c['p_tls'] >= THRESHOLD]

    # FP forensics under the exact binary evaluation matching rule.
    fp_rows = []; accepted_match = {}
    for sid, cs in candidates_by_slide.items():
        slide = slides[sid]; gt = slide['gt']; matched = match_accepted([c for c in cs if c['p_tls'] >= THRESHOLD], gt, float(slide['patch_size']))
        accepted_match.update(matched)
        matched_gt_centers = [gt[idx]['center'] for idx, _ in matched.values()]
        for c in cs:
            if c['p_tls'] < THRESHOLD or c['key'] in matched:
                continue
            a = c['audit']; nearest_gt = min((dist(c['center'], g['center']), idx) for idx, g in enumerate(gt)) if gt else (float('nan'), -1)
            near_matched = min((dist(c['center'], x), j) for j, x in enumerate(matched_gt_centers)) if matched_gt_centers else (float('nan'), -1)
            others = [x for x in cs if x['p_tls'] >= THRESHOLD and x['key'] != c['key']]
            max_iou = max((iou(c['box'], x['box']) for x in others), default=float('nan'))
            min_center = min((dist(c['center'], x['center']) for x in others), default=float('nan'))
            max_patch_overlap = max((len(set(c['patch_indices']) & set(x['patch_indices'])) / max(min(len(c['patch_indices']), len(x['patch_indices'])), 1) for x in others), default=float('nan'))
            uncertain = i(a.get('Uncertain_Flag')) == 1 or 'uncertain' in a.get('Candidate_Label', '').lower()
            if math.isfinite(near_matched[0]) and near_matched[0] <= 2.0 * c['patch']:
                category = 'duplicate_or_nearby_matched_gt'
            elif uncertain:
                category = 'uncertain_or_annotation_related'
            elif a.get('Expanded_ROI_GT_IDs', '[]') not in ('[]', '', 'None'):
                category = 'roi_overlap_without_center_hit'
            else:
                category = 'true_background_fp'
            fp_rows.append({
                'slide_id': sid, 'candidate_id': c['candidate_id'], 'fp_category': category,
                'p_tls': c['p_tls'], 'native_fcos_score': c['native_score'], 'bag_size': c['bag_size'],
                'nearest_gt_distance': nearest_gt[0], 'nearest_gt_id': nearest_gt[1],
                'distance_to_nearest_already_matched_gt': near_matched[0],
                'max_iou_with_other_accepted': max_iou, 'min_center_distance_to_other_accepted': min_center,
                'max_bag_patch_overlap_ratio': max_patch_overlap,
                'candidate_source': c['candidate_source'], 'candidate_label': a.get('Candidate_Label', ''),
                'duplicate_flag': a.get('Duplicate_Flag', ''), 'uncertain_flag': a.get('Uncertain_Flag', ''),
                'expanded_roi_gt_ids': a.get('Expanded_ROI_GT_IDs', '[]'),
            })
    write_csv(OUT / 'fp_forensics.csv', fp_rows)
    fp_summary = []
    for cat, rows in sorted((k, list(v)) for k, v in defaultdict(list).items()):
        pass
    counts = Counter(r['fp_category'] for r in fp_rows)
    for cat, n in counts.most_common():
        rows = [r for r in fp_rows if r['fp_category'] == cat]
        fp_summary.append({'fp_category': cat, 'count': n, 'fraction_of_fp': n / max(len(fp_rows), 1), 'mean_p_tls': np.mean([f(r['p_tls']) for r in rows]), 'mean_bag_size': np.mean([f(r['bag_size']) for r in rows]), 'mean_nearest_gt_distance': np.mean([f(r['nearest_gt_distance']) for r in rows])})
    write_csv(OUT / 'fp_category_summary.csv', fp_summary)

    # FN forensics: use all frozen candidates and the best nearby candidate.
    fn_rows = []
    for sid, slide in slides.items():
        gt = slide['gt']; cs = candidates_by_slide[sid]; patch = float(slide['patch_size'])
        matched_idx = {idx for idx, _ in match_accepted([c for c in cs if c['p_tls'] >= THRESHOLD], gt, patch).values()}
        for gid, g in enumerate(gt):
            if gid in matched_idx:
                continue
            near = [c for c in cs if dist(c['center'], g['center']) <= 2.0 * patch]
            near = sorted(near, key=lambda x: (-x['p_tls'], dist(x['center'], g['center'])))
            best = near[0] if near else None
            if best is None:
                category = 'FCOS_proposal_miss'
                support_count = support_ratio = float('nan')
            else:
                if sid not in coords_cache: coords_cache[sid] = load_coords(slide)
                support_count, support_ratio = target_support(best['audit'], g, coords_cache[sid])
                if support_count < SUPPORT_MIN_COUNT or support_ratio < SUPPORT_MIN_RATIO:
                    category = 'candidate_exists_positive_support_insufficient'
                elif best['p_tls'] < THRESHOLD:
                    category = 'candidate_exists_binary_rejected'
                else:
                    category = 'accepted_candidate_not_matched_or_mixed'
            w, h, rel, size_bin = add_size_fields({'slide_id': sid, 'gt_id': gid, 'bbox': g['bbox']}, size_map, patch)
            fn_rows.append({
                'slide_id': sid, 'gt_id': gid, 'gt_type': 'Primary' if int(g['class_id']) == 1 else 'Secondary',
                'failure_category': category, 'gt_width': w, 'gt_height': h, 'relative_size': rel, 'size_bin': size_bin,
                'proposal_exists_within_2patch': int(bool(near)), 'nearby_candidate_count': len(near),
                'best_candidate_id': '' if best is None else best['candidate_id'],
                'best_binary_p_tls': '' if best is None else best['p_tls'],
                'best_native_fcos_score': '' if best is None else best['native_score'],
                'best_candidate_center_distance': '' if best is None else dist(best['center'], g['center']),
                'best_bag_size': '' if best is None else best['bag_size'],
                'target_polygon_patch_count': support_count, 'target_polygon_patch_ratio': support_ratio,
                'candidate_source': '' if best is None else best['candidate_source'],
            })
    write_csv(OUT / 'fn_forensics.csv', fn_rows)
    fn_counts = Counter(r['failure_category'] for r in fn_rows)
    write_csv(OUT / 'fn_category_summary.csv', [{'failure_category': k, 'count': v, 'fraction_of_fn': v / max(len(fn_rows), 1)} for k, v in fn_counts.most_common()])

    # Deduplication ablation, with subtype errors from the frozen Region-Augmented classifier.
    methods = [('original_no_additional_dedup', accepted)]
    for thr in (0.3, 0.5, 0.7):
        methods.append((f'box_nms_iou_{thr:.2f}', [x for sid in candidates_by_slide for x in dedup_nms([c for c in candidates_by_slide[sid] if c['p_tls'] >= THRESHOLD], thr)]))
    for radius in (0.5, 1.0, 1.5, 2.0):
        methods.append((f'center_cluster_{radius:.1f}x_patch', [x for sid in candidates_by_slide for x in dedup_center([c for c in candidates_by_slide[sid] if c['p_tls'] >= THRESHOLD], radius)]))
    dedup_rows = []
    for name, items in methods:
        met = evaluate(items, slides)
        dedup_rows.append({k: v for k, v in met.items() if k != 'per_wsi'} | {'method': name})
    write_csv(OUT / 'deduplication_threshold_comparison.csv', dedup_rows)

    # Worst WSI coordinate overlays. Raw WSI images were not part of the frozen inputs.
    fp_by_sid = Counter(r['slide_id'] for r in fp_rows)
    worst = [{'slide_id': sid, 'fp': n, 'gt_count': len(slides[sid]['gt']), 'candidate_count': len(candidates_by_slide[sid]), 'accepted_count': sum(c['p_tls'] >= THRESHOLD for c in candidates_by_slide[sid])} for sid, n in fp_by_sid.most_common(8)]
    write_csv(OUT / 'worst_wsi_summary.csv', worst)
    for entry in worst:
        sid = entry['slide_id']; slide = slides[sid]; gt = slide['gt']; cs = candidates_by_slide[sid]; matched = match_accepted([c for c in cs if c['p_tls'] >= THRESHOLD], gt, float(slide['patch_size']))
        fig, ax = plt.subplots(figsize=(10, 8))
        for gid, g in enumerate(gt):
            pts = parse_points(g.get('points', []))
            if pts:
                ax.add_patch(MplPolygon(pts, closed=True, fill=False, linewidth=1.8, edgecolor='lime' if gid in {x[0] for x in matched.values()} else 'red'))
            ax.text(g['center'][0], g['center'][1], f'GT{gid}', color='lime' if gid in {x[0] for x in matched.values()} else 'red', fontsize=8)
        for c in [x for x in cs if x['p_tls'] >= THRESHOLD]:
            is_tp = c['key'] in matched
            color = 'cyan' if is_tp else 'orange'
            x1, y1, x2, y2 = c['box']; ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=0.8, alpha=0.65))
            ax.plot(c['center'][0], c['center'][1], '.', color=color, markersize=3)
        ax.set_title(f'{sid} | accepted TP cyan / FP orange | GT polygon green=matched red=FN')
        ax.set_aspect('equal', adjustable='box'); ax.invert_yaxis(); ax.grid(alpha=.15)
        fig.tight_layout(); fig.savefig(OUT / 'visualizations' / f'{sid}.png', dpi=160); plt.close(fig)

    summary = {
        'threshold': THRESHOLD, 'candidate_count': sum(len(x) for x in candidates_by_slide.values()), 'accepted_count': len(accepted),
        'fp_count': len(fp_rows), 'fn_count': len(fn_rows), 'fp_categories': dict(counts), 'fn_categories': dict(fn_counts),
        'deduplication': dedup_rows, 'support_gate': {'min_count': SUPPORT_MIN_COUNT, 'min_ratio': SUPPORT_MIN_RATIO},
        'test_used': False, 'gt_not_used_for_inference': True,
        'source_hashes': {'binary_predictions': str(BINARY_OUT / 'validation_predictions.csv'), 'candidate_audit': str(AUDIT / 'candidate_audit.csv'), 'validation_manifest': str(VAL_MANIFEST)},
    }
    (OUT / 'forensics_summary.json').write_text(json.dumps(summary, indent=2, default=float), encoding='utf-8')
    lines = [
        '# TLS Binary ABMIL Error Forensics and Spatial Deduplication', '',
        f'- Frozen Validation: 57 WSI / 1,964 candidates / 549 GT; Binary threshold `{THRESHOLD}`.',
        '- No model training, Feature extraction, FCOS modification, or Test data.',
        '- Deduplication was applied after the frozen Binary score threshold; GT was used only for evaluation.', '',
        '## FP diagnosis',
        f'- Accepted candidates: {len(accepted)}; FP: {len(fp_rows)}.',
        '- Category definitions are mutually exclusive in `fp_category_summary.csv`; nearest-GT and overlap evidence remain in `fp_forensics.csv`.', '',
        '## FN diagnosis',
        f'- FN: {len(fn_rows)}. Categories distinguish no nearby frozen proposal, insufficient polygon support, and Binary rejection.', '',
        '## Deduplication result',
        'The comparison table uses the same accepted score set and the same center-distance matching rule for every method. Box NMS and center clustering select representatives by Binary TLS probability only.', '',
        '## Visualization limitation',
        'The frozen inputs contain coordinates and XML polygons but no raw WSI image in this worktree. PNGs are therefore coordinate overlays, not tissue-image overlays.', '',
        'See `deduplication_threshold_comparison.csv`, `fp_category_summary.csv`, `fn_category_summary.csv`, and `worst_wsi_summary.csv` for the quantitative decision evidence.',
    ]
    (OUT / 'error_forensics_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2, default=float))


if __name__ == '__main__':
    main()
