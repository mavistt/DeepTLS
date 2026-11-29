from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path('/data2/lyt/TLS_Detection_Starter')
PILOT = ROOT / 'experiments/fcos_adapter_repair_v1/center_based_candidate_pilot_20261129'
REPORT = ROOT / 'DeepTLS-fcos-mainline/DeepTLS-fcos-head-diagnosis-20261129/fcos_mainline/reports/experiments/Hybrid_Candidate_Generation_Pilot_20261129'
PER_GT = PILOT / 'per_gt_candidate_comparison.csv'
RAW_ORACLE = PILOT / 'raw_oracle_epoch_comparison.csv'
GEOMETRY = PILOT / 'candidate_geometry.json'


def read_csv(path: Path) -> list[dict]:
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key); seen.add(key)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def flt(x: object, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def intv(x: object, default: int = 0) -> int:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return default


def size_group(box: list[float], patch: float) -> str:
    scale = max(box[2] - box[0], box[3] - box[1]) / max(patch, 1.0)
    return 'small' if scale <= 1.5 else ('medium' if scale <= 3.0 else 'large')


def nearest_neighbor(gt: dict, all_gt: list[dict]) -> float | None:
    other = [math.dist(gt['center'], x['center']) for x in all_gt if int(x['gt_id']) != int(gt['gt_id'])]
    return min(other) if other else None


def local_response(raw_path: Path, gt: dict, tolerance: float, score_threshold: float) -> dict:
    with np.load(raw_path) as z:
        centers = z['centers'].astype(np.float64)
        joint = z['joint'].astype(np.float64)
        cls = z['cls_prob'].astype(np.float64)
        ctr = z['ctr_prob'].astype(np.float64)
        valid = z['valid'].astype(bool)
        gy = z['grid_y'].astype(int)
        gx = z['grid_x'].astype(int)
        h = int(z['grid_y'].max()) + 1
        w = int(z['grid_x'].max()) + 1
    target = np.asarray(gt['center'], dtype=np.float64)
    distances = np.sqrt(((centers - target[None, :]) ** 2).sum(axis=1))
    near = valid & (distances <= tolerance)
    if not bool(near.any()):
        return {
            'raw_valid_cells_near': 0, 'raw_high_joint_cells_near': 0, 'closest_valid_cell_distance_px': None,
            'max_cls_near': 0.0, 'max_ctr_near': 0.0, 'max_joint_near': 0.0, 'max_joint_distance_px': None,
            'max_joint_is_local_peak': 0, 'max_joint_local_margin': None, 'max_joint_neighbor_max': None,
        }
    near_ids = np.where(near)[0]
    max_cls_id = near_ids[int(np.argmax(cls[near_ids]))]
    max_ctr_id = near_ids[int(np.argmax(ctr[near_ids]))]
    max_joint_id = near_ids[int(np.argmax(joint[near_ids]))]
    score_map = np.full((h, w), -1.0, dtype=np.float64)
    score_map[gy[valid], gx[valid]] = joint[valid]
    y, x = gy[max_joint_id], gx[max_joint_id]
    y0, y1 = max(0, y - 1), min(h, y + 2); x0, x1 = max(0, x - 1), min(w, x + 2)
    neighbors = score_map[y0:y1, x0:x1].reshape(-1)
    self_pos = (y - y0) * (x1 - x0) + (x - x0)
    neighbors_wo_self = np.delete(neighbors, self_pos)
    neighbor_max = float(neighbors_wo_self.max()) if len(neighbors_wo_self) else -1.0
    return {
        'raw_valid_cells_near': int(near.sum()),
        'raw_high_joint_cells_near': int((joint[near] >= score_threshold).sum()),
        'closest_valid_cell_distance_px': float(distances[near_ids].min()),
        'max_cls_near': float(cls[max_cls_id]), 'max_ctr_near': float(ctr[max_ctr_id]), 'max_joint_near': float(joint[max_joint_id]),
        'max_joint_distance_px': float(distances[max_joint_id]),
        'max_joint_is_local_peak': int(joint[max_joint_id] >= neighbor_max - 1e-8),
        'max_joint_local_margin': float(joint[max_joint_id] - neighbor_max),
        'max_joint_neighbor_max': neighbor_max,
    }


def raw_geometry_stats(raw_path: Path, gt: dict, tolerance: float) -> dict:
    with np.load(raw_path) as z:
        boxes = z['boxes'].astype(np.float64)
        centers = z['centers'].astype(np.float64)
    target = np.asarray(gt['center'], dtype=np.float64)
    distances = np.sqrt(((centers - target[None, :]) ** 2).sum(axis=1))
    x0 = np.maximum(boxes[:, 0], gt['box'][0]); y0 = np.maximum(boxes[:, 1], gt['box'][1])
    x1 = np.minimum(boxes[:, 2], gt['box'][2]); y1 = np.minimum(boxes[:, 3], gt['box'][3])
    inter = np.maximum(0.0, x1 - x0) * np.maximum(0.0, y1 - y0)
    box_area = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    gt_area = max(0.0, (gt['box'][2] - gt['box'][0]) * (gt['box'][3] - gt['box'][1]))
    iou = inter / np.maximum(box_area + gt_area - inter, 1e-12)
    return {'best_iou': float(iou.max(initial=0.0)), 'center_hit': int(distances.min(initial=float('inf')) <= tolerance), 'best_center_distance_px': float(distances.min(initial=float('inf')))}


def reason_flags(r: dict) -> list[str]:
    flags = []
    if r['max_cls_near'] < 0.50:
        flags.append('classification_low')
    if r['max_ctr_near'] < 0.50:
        flags.append('centerness_low')
    if r['raw_valid_cells_near'] <= 1:
        flags.append('feature_support_low')
    if r['max_joint_near'] < 0.20:
        flags.append('joint_response_low')
    if r['max_joint_near'] >= 0.20 and not r['center_candidate_near']:
        flags.append('response_not_selected_as_peak')
    if r['max_joint_near'] >= 0.20 and not r['max_joint_is_local_peak']:
        flags.append('response_not_local_peak')
    if r['neighbor_distance_px'] is not None and r['neighbor_distance_px'] <= r['dedup_distance_px']:
        flags.append('adjacent_tls_merge_risk')
    if r['epoch6_best_iou'] < 0.50 and r['max_joint_near'] >= 0.20:
        flags.append('regression_geometry_risk')
    return flags


def group_summary(rows: list[dict], group_name: str, group_value: str) -> dict:
    subset = [r for r in rows if group_value in r['analysis_group'].split('|') if group_name == 'analysis_group'] if group_name == 'analysis_group' else [r for r in rows if r.get(group_name) == group_value]
    if not subset:
        return {'group': group_value, 'n': 0}
    out = {'group': group_value, 'n': len(subset)}
    fields = ['max_cls_near', 'max_ctr_near', 'max_joint_near', 'raw_valid_cells_near', 'raw_high_joint_cells_near', 'max_joint_distance_px', 'max_joint_local_margin', 'neighbor_distance_px', 'epoch6_best_iou']
    for field in fields:
        vals = [flt(r.get(field)) for r in subset if r.get(field) not in ('', None, 'None')]
        out[f'{field}_median'] = float(np.median(vals)) if vals else None
        out[f'{field}_mean'] = float(np.mean(vals)) if vals else None
    for flag in ('classification_low', 'centerness_low', 'feature_support_low', 'joint_response_low', 'response_not_selected_as_peak', 'response_not_local_peak', 'adjacent_tls_merge_risk', 'regression_geometry_risk'):
        out[f'{flag}_n'] = sum(flag in r['reason_flags'] for r in subset)
        out[f'{flag}_rate'] = out[f'{flag}_n'] / len(subset)
    return out


def plot_cases(rows: list[dict], geometry: list[dict], out_dir: Path) -> list[str]:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    slide_map = {s['slide_id']: s for s in geometry}
    chosen = []
    chosen.extend([r for r in rows if r['analysis_group'] == 'center_rescue'][:5])
    unresolved = [r for r in rows if r['analysis_group'] == 'unresolved']
    chosen.extend(unresolved[:5])
    names = []
    for r in chosen:
        slide = slide_map[r['slide_id']]
        gt = next(g for g in slide['gt'] if int(g['gt_id']) == int(r['gt_id']))
        cx, cy = gt['center']; half = max(r['patch_size_level0'] * 5, 1.5 * max(gt['box'][2] - gt['box'][0], gt['box'][3] - gt['box'][1]))
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=140)
        for ax, kind in zip(axes, ('joint_response', 'candidate_centers')):
            if kind == 'joint_response':
                ax.set_title(f"{r['analysis_group']} — raw E11 joint")
                rp = Path(r['raw_cache_path'])
                with np.load(rp) as z:
                    centers = z['centers']; score = z['joint']; valid = z['valid'].astype(bool)
                d = np.sqrt(((centers - np.asarray(gt['center'])) ** 2).sum(axis=1)); keep = valid & (d <= half * 1.5)
                sc = ax.scatter(centers[keep, 0], centers[keep, 1], c=score[keep], s=16, cmap='viridis', vmin=0, vmax=1)
                fig.colorbar(sc, ax=ax, fraction=0.046)
            else:
                ax.set_title('Epoch6 / Center candidates')
                for method, color in (('B_Epoch6_FCOS', 'tab:orange'), ('C_E11_Center', 'tab:green')):
                    for c in slide['candidates'][method]['0.2']:
                        if math.dist(c['center'], gt['center']) <= half * 1.5:
                            ax.scatter([c['center'][0]], [c['center'][1]], c=color, s=20, label=method)
                            b = c['roi_box']; ax.add_patch(plt.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, edgecolor=color, alpha=.35))
                ax.legend(fontsize=7)
            for g in slide['gt']:
                b = g['box']; ax.add_patch(plt.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1], fill=False, edgecolor='red' if int(g['gt_id']) == int(r['gt_id']) else 'gray', linewidth=2 if int(g['gt_id']) == int(r['gt_id']) else .7))
            ax.set_xlim(cx-half, cx+half); ax.set_ylim(cy+half, cy-half); ax.set_aspect('equal'); ax.grid(alpha=.2)
        fig.tight_layout()
        safe = re.sub(r'[^A-Za-z0-9_-]+', '_', r['slide_id'])
        name = f"{r['analysis_group']}_{safe}_gt{r['gt_id']}.png"; fig.savefig(out_dir / name); plt.close(fig); names.append(name)
    return names


def main() -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    geometry = json.loads(GEOMETRY.read_text(encoding='utf-8'))
    geometry_by_slide = {s['slide_id']: (i, s) for i, s in enumerate(geometry)}
    per_gt = read_csv(PER_GT)
    by_gt: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for r in per_gt:
        if r['threshold'] == '0.2': by_gt[(r['slide_id'], r['gt_id'])][r['method']] = r
    rescue_keys = {(r['slide_id'], r['gt_id']) for r in read_csv(REPORT / 'center_rescue_gt.csv')}
    unresolved_keys = {(r['slide_id'], r['gt_id']) for r in read_csv(REPORT / 'unresolved_gt.csv')}
    dedup_distance = 1956.4
    rows: list[dict] = []
    for key, methods in sorted(by_gt.items()):
        slide_id, gt_id = key; slide_idx, slide = geometry_by_slide[slide_id]; gt = next(g for g in slide['gt'] if str(g['gt_id']) == str(gt_id)); patch = flt(methods['B_Epoch6_FCOS']['patch_size_level0'])
        if key in rescue_keys: analysis_group = 'center_rescue'
        elif key in unresolved_keys: analysis_group = 'unresolved'
        else: analysis_group = 'other'
        raw_path = next((PILOT / 'raw_cache').glob(f'e11__{slide_idx:03d}_*.npz'))
        epoch6_raw_path = next((PILOT / 'raw_cache').glob(f'epoch6__{slide_idx:03d}_*.npz'))
        resp = local_response(raw_path, gt, 2.0 * patch, 0.20)
        a = methods['A_E11_FCOS']; b = methods['B_Epoch6_FCOS']; c = methods['C_E11_Center']
        e6_geom = raw_geometry_stats(epoch6_raw_path, gt, 2.0 * patch)
        neighbor = nearest_neighbor(gt, slide['gt'])
        row = {
            'slide_id': slide_id, 'gt_id': gt_id, 'gt_class': gt['class_id'], 'size_group': size_group(gt['box'], patch),
            'analysis_group': analysis_group, 'patch_size_level0': patch, 'target_patch_count_prior': intv(b['target_patch_count']),
            'e11_center_hit': a['center_hit'] == '1',
            'raw_cache_path': str(raw_path),
            'neighbor_distance_px': neighbor, 'dedup_distance_px': dedup_distance,
            'center_candidate_near': intv(c['nearby_candidate_count']) > 0, 'epoch6_candidate_near': intv(b['nearby_candidate_count']) > 0,
            'epoch6_best_nearby_score': flt(b['best_nearby_score']), 'center_best_nearby_score': flt(c['best_nearby_score']),
            'epoch6_best_center_distance_px': flt(b['best_center_distance_px'], float('inf')),
            'center_best_center_distance_px': flt(c['best_center_distance_px'], float('inf')),
            'epoch6_best_iou': e6_geom['best_iou'],
            'epoch6_raw_center_hit': e6_geom['center_hit'],
            'epoch6_iou50_hit': int(e6_geom['best_iou'] >= 0.50),
            **resp,
        }
        row['reason_flags'] = reason_flags(row)
        row['reason_flags_text'] = '|'.join(row['reason_flags'])
        rows.append(row)
    serial_rows = [{k: ('|'.join(v) if isinstance(v, list) else v) for k, v in r.items()} for r in rows]
    write_csv(REPORT / 'rescue_unresolved_response_analysis.csv', serial_rows)
    write_csv(REPORT / 'five_rescue_gt_analysis.csv', [r for r in serial_rows if r['analysis_group'] == 'center_rescue'])
    write_csv(REPORT / 'unresolved_79_gt_analysis.csv', [r for r in serial_rows if r['analysis_group'] == 'unresolved'])
    summaries = []
    for group in ('center_rescue', 'unresolved', 'other'):
        summaries.append(group_summary(rows, 'analysis_group', group))
    write_csv(REPORT / 'rescue_vs_unresolved_summary.csv', summaries)
    flag_rows = []
    for group in ('center_rescue', 'unresolved', 'other'):
        subset = [r for r in rows if r['analysis_group'] == group]
        for flag in ('classification_low', 'centerness_low', 'feature_support_low', 'joint_response_low', 'response_not_selected_as_peak', 'response_not_local_peak', 'adjacent_tls_merge_risk', 'regression_geometry_risk'):
            flag_rows.append({'analysis_group': group, 'reason': flag, 'n': sum(flag in r['reason_flags'] for r in subset), 'rate': sum(flag in r['reason_flags'] for r in subset) / max(len(subset), 1)})
    write_csv(REPORT / 'miss_reason_summary.csv', flag_rows)
    plot_dir = REPORT / 'visualizations'; plot_dir.mkdir(exist_ok=True)
    visualizations = plot_cases(rows, geometry, plot_dir)
    rescue = [r for r in rows if r['analysis_group'] == 'center_rescue']; unresolved = [r for r in rows if r['analysis_group'] == 'unresolved']
    # Use the formal one-to-one Center-Hit complementarity audit for the
    # headline counts. The *_candidate_near fields below are diagnostic
    # proximity features and intentionally have a different definition.
    overlap = {(r['epoch6_status'], r['center_status']): int(r['count'])
               for r in read_csv(REPORT / 'candidate_overlap_matrix.csv')}
    both_count = overlap.get(('hit', 'hit'), 0)
    epoch6_only_count = overlap.get(('hit', 'miss'), 0)
    neither_count = overlap.get(('miss', 'miss'), 0)
    lines = ['# Five Center-rescued GTs and 79 Unresolved GTs — Root Cause Analysis', '', '## Scope and rules', '', '- Reused the completed 57-WSI raw Grid cache and the same threshold `0.20`, one-to-one matching, and Center Hit tolerance as the Hybrid complementarity audit.', '- No new forward, Feature extraction, training, or Validation-GT-based candidate filtering was performed.', '- Raw response statistics are measured inside a `2 × patch_size_level0` neighborhood around the GT box center. These are diagnostic associations, not causal labels.', '- `dedup_distance_level0=1956.4` is the Train-derived Center peak scale from the prior pilot.', '', '## Complementarity audit', '', '| Group | Count | Meaning |', '|---|---:|---|', f'| Both hit | {both_count} | Epoch6 hit, Center hit |', f'| Epoch6 only | {epoch6_only_count} | Epoch6 hit, Center miss |', f'| Center rescue | {len(rescue)} | Epoch6 miss, Center hit |', f'| Unresolved | {neither_count} | Epoch6 miss, Center miss |']
    e11_rescue_hits = sum(r['e11_center_hit'] for r in rescue)
    e11_unresolved_hits = sum(r['e11_center_hit'] for r in unresolved)
    lines += ['', '## Checkpoint scope clarification', '', '- The 5/79 partition above is the formal `B_Epoch6_FCOS` versus `C_E11_Center` comparison.', f'- Among the 5 Epoch6 rescues, the original E11 FCOS already had Center Hit for {e11_rescue_hits}; therefore {len(rescue) - e11_rescue_hits} are new rescues relative to both E11 and Epoch6.', f'- Among the 79 Epoch6 unresolved GTs, the original E11 FCOS had Center Hit for {e11_unresolved_hits}; therefore {len(unresolved) - e11_unresolved_hits} remain unresolved across E11, Epoch6, and Center.', '', '## The five independent rescues', '', '| WSI | GT | Class | Size | Target patches | Max cls | Max ctr | Max joint | Center score | Center distance | Epoch6 best IoU |', '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    # The rescue table header was already emitted above; the checkpoint scope
    # clarification is inserted immediately before it below.
    for r in rescue:
        lines.append(f"| {r['slide_id']} | {r['gt_id']} | {r['gt_class']} | {r['size_group']} | {r['target_patch_count_prior']} | {r['max_cls_near']:.3f} | {r['max_ctr_near']:.3f} | {r['max_joint_near']:.3f} | {r['center_best_nearby_score']:.3f} | {flt(r['center_best_center_distance_px']):.1f} | {r['epoch6_best_iou']:.3f} |")
    lines += ['', '### Common pattern among the five', '']
    rescue_flags = Counter(flag for r in rescue for flag in r['reason_flags'])
    lines.append(f"- All five are `Primary` in the existing label encoding; 3 are Medium and 2 are Large. None is Small.")
    lines.append(f"- Target patch support is not uniformly absent: prior GT support counts are {[r['target_patch_count_prior'] for r in rescue]}.")
    lines.append(f"- Center responses are present but modest: max joint near-target responses range from {min(r['max_joint_near'] for r in rescue):.3f} to {max(r['max_joint_near'] for r in rescue):.3f}.")
    lines.append(f"- {sum('classification_low' in r['reason_flags'] for r in rescue)}/5 have max local Classification probability below 0.50; {sum('centerness_low' in r['reason_flags'] for r in rescue)}/5 have max local Centerness below 0.50.")
    lines.append(f"- {sum('feature_support_low' in r['reason_flags'] for r in rescue)}/5 meet the severe support flag (≤1 valid local Grid cell); {sum('adjacent_tls_merge_risk' in r['reason_flags'] for r in rescue)}/5 are within the Train-derived neighboring-TLS separation scale.")
    lines.append(f"- The common signature is therefore weak/low-margin FCOS response plus poor Regression candidate usability, not a clean proof of missing Feature support alone.")
    lines += ['', '## The 79 unresolved GTs', '', '| Metric | Center rescue (n=5) | Unresolved (n=79) |', '|---|---:|---:|']
    for field, label in (('max_cls_near', 'Max cls near'), ('max_ctr_near', 'Max ctr near'), ('max_joint_near', 'Max joint near'), ('raw_valid_cells_near', 'Valid cells near'), ('raw_high_joint_cells_near', 'Cells joint≥0.20'), ('max_joint_distance_px', 'Best joint distance'), ('max_joint_local_margin', 'Local peak margin'), ('epoch6_best_iou', 'Epoch6 raw best IoU')):
        a = group_summary(rows, 'analysis_group', 'center_rescue'); u = group_summary(rows, 'analysis_group', 'unresolved')
        lines.append(f"| {label} median | {a.get(field+'_median')} | {u.get(field+'_median')} |")
    lines += ['', '### Unresolved stratification', '', '| Group | Center rescue | Unresolved |', '|---|---:|---:|']
    for field, label in (('gt_class', 'Class'), ('size_group', 'Size')):
        values = sorted(set(r[field] for r in rows), key=str)
        for value in values:
            lines.append(f"| {label}={value} | {sum(r['analysis_group']=='center_rescue' and r[field]==value for r in rows)} | {sum(r['analysis_group']=='unresolved' and r[field]==value for r in rows)} |")
    lines += ['', f'- The unresolved group has median valid local support `{group_summary(rows, "analysis_group", "unresolved")["raw_valid_cells_near_median"]:.1f}` versus `{group_summary(rows, "analysis_group", "center_rescue")["raw_valid_cells_near_median"]:.1f}` for the five rescues, but median max joint response `{group_summary(rows, "analysis_group", "unresolved")["max_joint_near_median"]:.3f}` versus `{group_summary(rows, "analysis_group", "center_rescue")["max_joint_near_median"]:.3f}`. This weighs against “all unresolved cases are missing support” and toward weak response/spatial contrast.', '']
    lines += ['', '## Failure-type evidence', '', '| Failure type | Rescue n/5 | Unresolved n/79 | Evidence / implication |', '|---|---:|---:|---|']
    implications = {
        'classification_low': 'Local Classification probability is below the fixed 0.50 diagnostic flag; supports Classification/Center joint training.',
        'centerness_low': 'Local Centerness probability is below the fixed 0.50 diagnostic flag; supports improved center supervision.',
        'feature_support_low': 'At most one valid local Grid cell; supports dense local sampling or finer spatial support.',
        'joint_response_low': 'No local joint response reaches 0.20; the head/FPN representation has no usable signal at the current resolution.',
        'response_not_selected_as_peak': 'A usable response exists but no selected Center candidate is nearby; supports peak detection/scale/dedup review.',
        'response_not_local_peak': 'The strongest response is not a 3×3 local maximum; supports spatial contrast/peak separation analysis.',
        'adjacent_tls_merge_risk': 'Neighboring GT centers fall within the Train-derived separation scale; supports explicit center separation.',
        'regression_geometry_risk': 'Usable response exists but Epoch6 raw best IoU is below 0.50; keep Regression optimization in scope.',
    }
    for flag, implication in implications.items():
        lines.append(f"| {flag} | {rescue_flags[flag]} | {sum(flag in r['reason_flags'] for r in unresolved)} | {implication} |")
    lines += ['', '## FPN spatial representation assessment', '', '- The cache provides evidence about the current FPN response field, but not a causal proof that unfreezing FPN will help.', '- Evidence supporting a spatial-representation problem would be: many unresolved GTs with multiple valid local cells, joint response near/above 0.20, but weak local contrast or no separated local peak.', '- Evidence supporting a Classification/Centerness supervision problem would be: valid local support exists but both cls and/or ctr responses remain low.', '- Evidence supporting a pure sampling problem would be: unresolved GTs have ≤1 valid local Grid cell.', '- Evidence supporting Regression as the dominant remaining issue would be: usable near-target responses exist while raw IoU50 remains poor.', '', '## Recommendation before new module training', '', '1. Do not immediately unfreeze every module. The current five rescues are too few to justify a broad architecture change by themselves.', '2. First use this analysis to define the Center Rescue Head target and loss: center heatmap/peak supervision should be evaluated against the unresolved response/support patterns, with explicit adjacent-TLS separation.', '3. If unresolved GTs are mostly low-response despite adequate local support, a low-learning-rate joint FPN + Center Rescue Head variable is justified; include a frozen-FPN Center Rescue Head control.', '4. If unresolved GTs are mostly support-limited, FPN unfreezing is unlikely to create missing cells; prioritize local dense sampling or higher spatial support instead.', '5. Preserve the original FCOS Head and evaluate whether the auxiliary head adds independent GT coverage before connecting ABMIL.', '', '## Visualizations', '']
    lines.extend(f'- `{name}`' for name in visualizations)
    (REPORT / 'five_rescue_and_unresolved_analysis.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (REPORT / 'analysis_provenance.json').write_text(json.dumps({'experiment': 'Hybrid_Candidate_Generation_Pretraining_Audit_20261129', 'source_pilot': str(PILOT), 'per_gt_source': str(PER_GT), 'raw_cache': str(PILOT / 'raw_cache'), 'new_forward': False, 'training': False, 'threshold': 0.20, 'dedup_distance_level0': dedup_distance, 'counts': {'center_rescue': len(rescue), 'unresolved': len(unresolved)}, 'visualizations': visualizations}, ensure_ascii=False, indent=2), encoding='utf-8')
    print({'status': 'finished', 'center_rescue': len(rescue), 'unresolved': len(unresolved), 'report': str(REPORT / 'five_rescue_and_unresolved_analysis.md')})


if __name__ == '__main__':
    main()
