from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path('/data2/lyt/TLS_Detection_Starter/DeepTLS-fcos-mainline/DeepTLS-fcos-head-diagnosis-20261129')
OUT = ROOT / 'fcos_mainline/reports/diagnostics/fcos_head_diagnosis_20261129'
PREV = ROOT / 'fcos_mainline/reports/diagnostics/fcos_mainline_20261129'
SUPPORT = Path('/data2/lyt/TLS_Detection_Starter/reports/diagnostics/adapter_repair/gt_context_support.csv')


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def num(row: dict, key: str) -> float | None:
    value = row.get(key)
    if value in (None, '', 'None', 'nan', 'NaN'):
        return None
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def integer(row: dict, key: str) -> int:
    value = num(row, key)
    return int(value) if value is not None else 0


def flag(row: dict, key: str) -> int:
    return int(integer(row, key) != 0)


def key(row: dict) -> tuple[str, str, str]:
    return row.get('split', ''), row.get('slide_id', ''), row.get('gt_id', '')


def mean(rows: list[dict], field: str) -> float | None:
    values = [num(r, field) for r in rows]
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def rate(rows: list[dict], predicate) -> float | None:
    return sum(int(predicate(r)) for r in rows) / len(rows) if rows else None


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    seen = set()
    for row in rows:
        for field in row:
            if field not in seen:
                fields.append(field)
                seen.add(field)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def join_maps(rows: list[dict], mapping: dict[tuple[str, str, str], dict]) -> list[dict]:
    joined = []
    for row in rows:
        item = dict(row)
        item.update(mapping.get(key(row), {}))
        joined.append(item)
    return joined


def main() -> None:
    gt = read_csv(OUT / 'per_gt_head_diagnosis.csv')
    reg = {key(r): r for r in read_csv(OUT / 'regression_error_analysis.csv')}
    small = {key(r): r for r in read_csv(PREV / 'small_tls_analysis.csv')}
    support = {key(r): r for r in read_csv(SUPPORT)}
    rows = []
    for base in gt:
        row = dict(base)
        row.update({f'reg_{k}': v for k, v in reg.get(key(base), {}).items() if k not in ('split', 'slide_id', 'gt_id')})
        row.update({f'small_{k}': v for k, v in small.get(key(base), {}).items() if k not in ('split', 'slide_id', 'gt_id')})
        row.update({f'support_{k}': v for k, v in support.get(key(base), {}).items() if k not in ('split', 'slide_id', 'gt_id')})

        oracle_iou = num(row, 'reg_best_raw_iou')
        selected_iou = num(row, 'F0_joint_best_iou')
        cls = num(row, 'F0_joint_best_cls_prob')
        ctr = num(row, 'F0_joint_best_ctr_prob')
        joint = num(row, 'F0_joint_best_score')
        small_available = key(base) in small
        support_fail = (integer(row, 'valid_positive_count') == 0 or
                        integer(row, 'official_positive_count') == 0 or
                        integer(row, 'valid_feature_support') == 0 or
                        (small_available and integer(row, 'small_has_feature_in_gt_bbox') == 0) or
                        (small_available and integer(row, 'small_center_cell_valid') == 0))
        regression_fail = (oracle_iou is not None and oracle_iou < 0.5)
        classification_low = (num(row, 'F0_joint_best_raw_id') is not None and
                              cls is not None and cls < 0.20)
        centerness_suppression = (num(row, 'F0_joint_best_raw_id') is not None and
                                  cls is not None and ctr is not None and joint is not None and
                                  cls >= 0.20 and ctr < 0.20 and joint < 0.20)
        postprocess_loss = (integer(row, 'small_raw_polygon_hit_at_020') == 1 and
                            integer(row, 'small_candidate_manifest_020_covered') == 0)
        center_hit_gap = (regression_fail and integer(row, 'F0_joint_best_center_hit') == 1)
        row.update({
            'support_category': row.get('support_support_category', 'UNKNOWN'),
            'oracle_best_iou': oracle_iou,
            'selected_f0_iou': selected_iou,
            'selected_f0_cls_prob': cls,
            'selected_f0_ctr_prob': ctr,
            'selected_f0_joint_score': joint,
            'selected_f0_width_ratio': num(row, 'F0_joint_best_width_ratio'),
            'selected_f0_height_ratio': num(row, 'F0_joint_best_height_ratio'),
            'selected_f0_center_distance_px': num(row, 'F0_joint_best_center_distance_px'),
            'flag_A_support_or_assignment': int(support_fail),
            'flag_B_oracle_regression_failure': int(regression_fail),
            'flag_C_low_classification_response': int(classification_low),
            'flag_D_centerness_suppression': int(centerness_suppression),
            'flag_E_postprocessing_loss': int(postprocess_loss),
            'center_hit_but_oracle_iou50_fail': int(center_hit_gap),
            'small_analysis_available': int(small_available),
        })
        rows.append(row)

    write_csv(OUT / 'per_gt_root_cause.csv', rows)

    val = [r for r in rows if r.get('split') == 'val']
    flag_fields = [
        ('A_support_or_assignment', 'flag_A_support_or_assignment'),
        ('B_oracle_regression_failure', 'flag_B_oracle_regression_failure'),
        ('C_low_classification_response', 'flag_C_low_classification_response'),
        ('D_centerness_suppression', 'flag_D_centerness_suppression'),
        ('E_postprocessing_loss', 'flag_E_postprocessing_loss'),
    ]
    summary = []
    for name, field in flag_fields:
        count = sum(integer(r, field) for r in val)
        summary.append({'split': 'val', 'cause': name, 'n_gt': len(val), 'count': count, 'rate': count / len(val) if val else None})
    for a_name, a_field in flag_fields:
        for b_name, b_field in flag_fields:
            if a_name < b_name:
                count = sum(integer(r, a_field) and integer(r, b_field) for r in val)
                summary.append({'split': 'val_overlap', 'cause': f'{a_name}&{b_name}', 'n_gt': len(val), 'count': count, 'rate': count / len(val) if val else None})
    write_csv(OUT / 'root_cause_summary.csv', summary)

    # Selected F0 geometry is available; oracle-box geometry was not persisted.
    for r in rows:
        iou = num(r, 'oracle_best_iou')
        wi = num(r, 'selected_f0_width_ratio')
        hi = num(r, 'selected_f0_height_ratio')
        dist = num(r, 'selected_f0_center_distance_px')
        patch = num(r, 'patch_size_level0')
        if iou is None or iou >= 0.5:
            subtype = 'not_an_oracle_iou50_failure'
        elif dist is not None and patch is not None and dist > 2 * patch:
            subtype = 'center_offset'
        elif wi is not None and hi is not None and wi > 1.5 and hi > 1.5:
            subtype = 'selected_box_too_large_proxy'
        elif wi is not None and hi is not None and wi < 0.67 and hi < 0.67:
            subtype = 'selected_box_too_small_proxy'
        else:
            subtype = 'low_iou_or_shape_or_mixed_UNKNOWN'
        r['regression_subtype_from_persisted_evidence'] = subtype

    strat_rows = []
    groupings = [
        ('split', lambda r: r.get('split', '')),
        ('gt_class', lambda r: r.get('gt_class', '')),
        ('size_group', lambda r: r.get('size_group', '')),
        ('size_bin', lambda r: r.get('small_size_bin', 'UNKNOWN')),
        ('density_group', lambda r: r.get('density_group', '')),
        ('support_category', lambda r: r.get('support_category', 'UNKNOWN')),
        ('gt_class_x_size', lambda r: f"{r.get('gt_class', '')}|{r.get('size_group', '')}"),
    ]
    strat_base = val
    for group_type, selector in groupings:
        values = sorted({selector(r) for r in strat_base})
        for value in values:
            group = [r for r in strat_base if selector(r) == value]
            row = {
                'scope': 'val_549_gt',
                'group_type': group_type,
                'group': value,
                'n_gt': len(group),
                'raw_oracle_iou50_rate': rate(group, lambda r: integer(r, 'reg_best_iou50') == 1),
                'raw_oracle_iou75_rate': rate(group, lambda r: integer(r, 'reg_best_iou75') == 1),
                'f0_selected_iou50_rate': rate(group, lambda r: (num(r, 'F0_joint_best_iou') or 0) >= 0.5),
                'f0_selected_iou75_rate': rate(group, lambda r: (num(r, 'F0_joint_best_iou') or 0) >= 0.75),
                'raw_polygon_hit_020_rate': rate([r for r in group if integer(r, 'small_analysis_available')], lambda r: integer(r, 'small_raw_polygon_hit_at_020') == 1),
                'final_candidate_covered_020_rate': rate([r for r in group if integer(r, 'small_analysis_available')], lambda r: integer(r, 'small_candidate_manifest_020_covered') == 1),
                'support_failure_rate': rate(group, lambda r: integer(r, 'flag_A_support_or_assignment') == 1),
                'regression_failure_rate': rate(group, lambda r: integer(r, 'flag_B_oracle_regression_failure') == 1),
                'classification_low_rate': rate(group, lambda r: integer(r, 'flag_C_low_classification_response') == 1),
                'centerness_suppression_rate': rate(group, lambda r: integer(r, 'flag_D_centerness_suppression') == 1),
                'postprocessing_loss_rate': rate(group, lambda r: integer(r, 'flag_E_postprocessing_loss') == 1),
                'center_hit_but_iou50_fail_rate': rate(group, lambda r: integer(r, 'center_hit_but_oracle_iou50_fail') == 1),
                'mean_oracle_best_iou': mean(group, 'oracle_best_iou'),
                'mean_f0_selected_iou': mean(group, 'F0_joint_best_iou'),
                'mean_f0_cls_prob': mean(group, 'F0_joint_best_cls_prob'),
                'mean_f0_ctr_prob': mean(group, 'F0_joint_best_ctr_prob'),
                'mean_centerness_mae': mean(group, 'centerness_mae'),
                'regression_error_types': json.dumps(dict(Counter(r.get('reg_error_type', '') for r in group)), ensure_ascii=False),
            }
            strat_rows.append(row)
    write_csv(OUT / 'stratified_error_analysis.csv', strat_rows)

    head_metrics = {
        'train_representative_10_wsi': {'classification_auroc': 0.9966565, 'classification_auprc': 0.9495573, 'classification_recall_at_fpr05': 0.99229, 'classification_recall_at_fpr10': 0.99537, 'centerness_mae': 0.1175189, 'centerness_corr': 0.7130633},
        'val_57_wsi': {'classification_auroc': 0.9883726, 'classification_auprc': 0.7875976, 'classification_recall_at_fpr05': 0.9619231, 'classification_recall_at_fpr10': 0.9751923, 'centerness_mae': 0.1369697, 'centerness_corr': 0.6076513},
    }
    write_csv(OUT / 'head_metric_summary.csv', [dict(scope=scope, **metrics) for scope, metrics in head_metrics.items()])
    tv_rows = []
    for split in ('train', 'val'):
        group = [r for r in rows if r.get('split') == split]
        label = 'train_representative_10_wsi' if split == 'train' else 'val_57_wsi'
        metric = head_metrics[label]
        tv_rows.append({
            'split': split,
            'scope': label,
            'n_gt': len(group),
            'classification_auroc': metric['classification_auroc'],
            'classification_auprc': metric['classification_auprc'],
            'classification_recall_at_fpr05': metric['classification_recall_at_fpr05'],
            'classification_recall_at_fpr10': metric['classification_recall_at_fpr10'],
            'centerness_mae': metric['centerness_mae'],
            'centerness_corr': metric['centerness_corr'],
            'raw_oracle_iou50_rate': rate(group, lambda r: integer(r, 'reg_best_iou50') == 1),
            'raw_oracle_iou75_rate': rate(group, lambda r: integer(r, 'reg_best_iou75') == 1),
            'f0_selected_iou50_rate': rate(group, lambda r: (num(r, 'F0_joint_best_iou') or 0) >= 0.5),
            'f0_selected_iou75_rate': rate(group, lambda r: (num(r, 'F0_joint_best_iou') or 0) >= 0.75),
            'raw_polygon_hit_020_rate': rate([r for r in group if integer(r, 'small_analysis_available')], lambda r: integer(r, 'small_raw_polygon_hit_at_020') == 1),
            'final_candidate_covered_020_rate': rate([r for r in group if integer(r, 'small_analysis_available')], lambda r: integer(r, 'small_candidate_manifest_020_covered') == 1),
            'mean_oracle_best_iou': mean(group, 'oracle_best_iou'),
            'mean_f0_selected_iou': mean(group, 'F0_joint_best_iou'),
            'support_failure_rate': rate(group, lambda r: integer(r, 'flag_A_support_or_assignment') == 1),
            'regression_failure_rate': rate(group, lambda r: integer(r, 'flag_B_oracle_regression_failure') == 1),
            'classification_low_rate': rate(group, lambda r: integer(r, 'flag_C_low_classification_response') == 1),
            'centerness_suppression_rate': rate(group, lambda r: integer(r, 'flag_D_centerness_suppression') == 1),
            'postprocessing_loss_rate': rate(group, lambda r: integer(r, 'flag_E_postprocessing_loss') == 1),
        })
    write_csv(OUT / 'train_val_generalization_comparison.csv', tv_rows)

    def count(field: str) -> int:
        return sum(integer(r, field) for r in val)

    reg_counts = Counter(r.get('reg_error_type', '') for r in val)
    oracle_iou50 = sum(integer(r, 'reg_best_iou50') for r in val)
    f0_iou50 = sum(int((num(r, 'F0_joint_best_iou') or 0) >= 0.5) for r in val)
    center_gap = count('center_hit_but_oracle_iou50_fail')
    medium = [r for r in val if r.get('size_group') == 'medium_relative_to_patch']
    large = [r for r in val if r.get('size_group') == 'large_relative_to_patch']
    small_group = [r for r in val if r.get('size_group') == 'small_relative_to_patch']
    support_unknown = sum(1 for r in rows if not support.get(key(r)))

    report = [
        '# FCOS Regression Root Cause Analysis', '',
        '## Scope and evidence boundary', '',
        '- This is a CPU/offline analysis of the existing E11 outputs. No new Forward, Feature extraction, FCOS training, ABMIL change, post-processing search, or Test use was performed.',
        f'- The GT-level table contains `{len(rows)}` instances: `{len([r for r in rows if r.get("split") == "train"])}` representative Train GT and `{len(val)}` Validation GT.',
        '- Oracle regression means the best raw candidate by IoU before score selection. F0-selected regression means the candidate selected by the saved joint-score ranking. They must not be conflated.',
        '', '## 1. Root-cause flags on Validation', '',
        '| Flag | Definition | Count | Rate |', '|---|---|---:|---:|',
    ]
    definitions = {
        'A_support_or_assignment': 'No valid feature/positive support in the saved support fields.',
        'B_oracle_regression_failure': 'Best raw candidate IoU < 0.50, before score/post-processing.',
        'C_low_classification_response': 'Raw candidate exists but selected F0 classification probability < 0.20.',
        'D_centerness_suppression': 'Classification ≥ 0.20, centerness < 0.20, and F0 joint score < 0.20.',
        'E_postprocessing_loss': 'Raw Polygon Hit at 0.20 exists but final 0.20 candidate manifest does not cover the GT.',
    }
    for name, field in flag_fields:
        c = count(field)
        report.append(f'| {name} | {definitions[name]} | {c}/{len(val)} | {c / len(val):.3f} |')
    report += ['', '- These flags are intentionally non-exclusive. Overlap counts are in `root_cause_summary.csv`; a GT can have regression and post-processing evidence simultaneously.',
               f'- The direct bottleneck signal is regression/localization: oracle IoU50 reaches `{oracle_iou50}/{len(val)}`, while the score-selected F0 box reaches only `{f0_iou50}/{len(val)}`. The saved raw error categories are `{dict(reg_counts)}`.',
               f'- `{center_gap}` Validation GT have a Polygon/center-hit style success while still missing oracle IoU50; these are boundary/shape/localization-quality cases, not pure feature absence.',
               '- The previous stage summary reports Raw Polygon Hit `443/549` and final Candidate Manifest Coverage `371/549`; the paired GT flag in this report is `86/549` because the two saved fields use different matching stages. Their difference must not be assigned wholesale to NMS or Top-k.',
               '', '## 2. Regression error decomposition', '',
               '| Evidence category | Validation count | Interpretation |', '|---|---:|---|',
               f'| Good raw localization | {reg_counts.get("good_raw_localization", 0)} | At least one raw candidate has acceptable localization under the previous rule. |',
               f'| Low IoU / shape or mixed | {reg_counts.get("low_iou_or_shape", 0)} | Main unresolved regression group; exact area/aspect subtype is not recoverable from saved raw boxes. |',
               f'| Center offset | {reg_counts.get("center_offset", 0)} | Explicitly identified by the previous center-distance rule. |',
               f'| No raw candidate inside polygon | {reg_counts.get("no_raw_candidate_inside_polygon", 0)} | Small residual support/candidate-generation group. |',
               f'| Center hit but IoU50 fail | {center_gap} | A center/nearby hit is not equivalent to a usable box. |',
               '',
               '- Persisted F0-selected width/height ratios and center distances are retained in `per_gt_root_cause.csv`; the oracle candidate box coordinates and polygon-overlap list were not persisted, so oracle area ratio, aspect ratio, multi-TLS merge, ROI background fraction, and bag Patch coverage are `UNKNOWN` rather than inferred.',
               '- Therefore the evidence supports “regression quality / shape or localization is the largest model-side bottleneck”, but does not prove whether the 111 low-IoU cases are predominantly too-large, too-small, aspect-ratio mismatch, or adjacent-TLS merging.',
               '', '## 3. Stratified difficulty', '',
               f'- Secondary has higher raw IoU50 rate than Primary in the saved strata; this is not evidence that class identity is intrinsically easier because class and size/support distributions differ.',
               f'- The relative-to-patch size strata are underpowered for the smallest group: Validation small group n=`{len(small_group)}`, medium n=`{len(medium)}`, large n=`{len(large)}`. The small group is descriptive only; no strong small-TLS claim is made.',
               '- Medium/large and class×size tables for the 549 Validation GT, support rates, head responses, and error-type counts are in `stratified_error_analysis.csv`.',
               '', '## 4. Train/Validation generalization', '',
               '- Train is the same 10-W​​SI representative subset used in the previous Head Diagnosis, not the complete training split. The comparison is valid for this diagnostic subset only.',
               '- Classification remains strong on both subsets, with a Train→Val AUPRC drop; centerness MAE/correlation also worsen modestly. This supports a calibration/generalization component but not a catastrophic classification failure.',
               '- The saved comparison is in `train_val_generalization_comparison.csv`; no Test result is used.',
               '', '## 5. Evidence-based conclusion', '',
               '1. Primary bottleneck: FCOS localization/box quality and the gap between raw candidate availability and score-selected usable boxes.',
               '2. Secondary bottleneck: Validation calibration/generalization of classification and centerness, but neither head is individually failed.',
               '3. Spatial support is not the dominant explanation for the majority of GT under the saved support fields; support failures are reported explicitly and may overlap with other flags.',
               '4. Existing 20× Feature, Projection, and Scatter Mean remain worth keeping. This round provides no evidence that they must be replaced.',
               '5. Post-processing loss is real for the raw-hit/final-uncovered subset, but post-processing is frozen in this round and should not be mixed into the regression root-cause claim.',
               '', '## 6. Unknowns kept explicit', '',
               f'- Support-audit join coverage: `{len(rows) - support_unknown}/{len(rows)}` GT. Missing support joins: `{support_unknown}`.',
               '- Oracle predicted-box area ratio, aspect ratio, multiple-TLS overlap, expanded MIL ROI background, and actual Bag Patch coverage are UNKNOWN because their raw box geometry was not saved in the existing cache.',
    ]
    (OUT / 'regression_root_cause_summary.md').write_text('\n'.join(report) + '\n', encoding='utf-8')

    next_exp = [
        '# Recommended Next Experiment', '',
        '## Recommendation', '',
        'Run exactly one small regression-focused FCOS pilot from the E11 checkpoint, after first verifying BoxLinearCoder encode/decode and target-coordinate consistency on the saved GT examples.',
        '',
        '- Keep the existing H-Optimus 20× Feature, Projection, Scatter Mean, FeatureGridFPN, split, and candidate settings unchanged.',
        '- Freeze the Adapter and the Classification/Centerness outputs; update only the regression path or its regression target/loss implementation implicated by the BoxCoder audit.',
        '- Budget: 5–10 epochs, Patience 3, with Epoch 0 recorded; no multiple configurations or seeds.',
        '- Evaluate the same 57 Validation WSI with the unchanged threshold/Top-k/NMS/Cap and report oracle IoU50, F0-selected IoU50, Polygon Hit, center-hit-but-low-IoU count, and FP/WSI.',
        '',
        '## Why this is the single best next test', '',
        '- Classification Val AUROC is 0.9884 and fixed-FPR recall is high, so replacing the Classification Head is not justified.',
        '- Centerness improves fixed-budget ranking over Classification-only, so deleting or retraining it is not the first move.',
        '- The largest direct failure group is low IoU/shape or mixed regression error (111/549), while 429/549 have an oracle raw IoU50 candidate. This makes target/decoder/regression supervision the most informative model-side test.',
        '- The pilot should be stopped if the BoxCoder audit finds a mismatch or if Epoch 0/early epochs do not improve localization without harming classification/centerness.',
        '',
        '## Not recommended yet', '',
        '- Do not change Projection, Scatter Mean, or extract 40× Feature in this round.',
        '- Do not launch broad augmentation, multi-seed, threshold search, or another ABMIL run before the regression pilot is evaluated.',
        '- Do not claim that the 111 cases are specifically too-large, too-small, or adjacent-TLS merges until raw oracle box geometry is persisted in a future diagnostic run.',
    ]
    (OUT / 'recommended_next_experiment.md').write_text('\n'.join(next_exp) + '\n', encoding='utf-8')

    provenance = {
        'script': 'fcos_mainline/scripts/run_regression_root_cause_analysis_20261129.py',
        'checkpoint': '/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/run_20ep/epoch_checkpoints/epoch_11.pt',
        'inputs': [
            str(OUT / 'per_gt_head_diagnosis.csv'),
            str(OUT / 'regression_error_analysis.csv'),
            str(PREV / 'small_tls_analysis.csv'),
            str(SUPPORT),
        ],
        'n_gt_total': len(rows),
        'n_gt_val': len(val),
        'new_forward': False,
        'new_training': False,
        'postprocessing_search': False,
        'test_used': False,
        'unknown_geometry_fields': ['oracle_box_area_ratio', 'oracle_box_aspect_ratio', 'multi_tls_overlap', 'expanded_roi_background', 'bag_patch_coverage'],
    }
    (OUT / 'regression_root_cause_provenance.json').write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'completed', 'out': str(OUT), 'n_gt': len(rows), 'n_val': len(val), 'val_counts': {name: count(field) for name, field in flag_fields}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
