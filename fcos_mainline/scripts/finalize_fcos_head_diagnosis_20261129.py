from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


OUT = Path('/data2/lyt/TLS_Detection_Starter/DeepTLS-fcos-mainline/DeepTLS-fcos-head-diagnosis-20261129/fcos_mainline/reports/diagnostics/fcos_head_diagnosis_20261129')


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(path: Path, rows: list[dict]) -> None:
    fields = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k); fields.append(k)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(rows)


def f(row: dict, key: str) -> float | None:
    try:
        return float(row[key]) if row.get(key) not in (None, '', 'None') else None
    except (KeyError, ValueError):
        return None


def i(row: dict, key: str) -> int:
    try:
        return int(float(row.get(key, 0) or 0))
    except ValueError:
        return 0


def main() -> None:
    gt = read(OUT / 'per_gt_head_diagnosis.csv')
    reg = read(OUT / 'regression_error_analysis.csv')
    post = read(OUT / 'postprocessing_summary.csv')
    ab = read(OUT / 'centerness_ablation.csv')
    report_lines = (OUT / 'head_diagnosis_report.md').read_text(encoding='utf-8').splitlines()
    head_metrics = []
    for line in report_lines:
        if line.startswith('- classification /') or line.startswith('- centerness /'):
            payload = line.split(': ', 1)[1]
            head_metrics.append(json.loads(payload))
    write(OUT / 'head_metric_summary.csv', head_metrics)

    group_rows = []
    groups = [('split', 'split'), ('gt_class', 'gt_class'), ('size_group', 'size_group')]
    for field, label in groups:
        for value in sorted({r.get(field, '') for r in gt}):
            rows = [r for r in gt if r.get(field) == value]
            group_rows.append({'group_type': label, 'group': value, 'n_gt': len(rows),
                               'official_valid_positive_rate': np.mean([i(r, 'valid_positive_count') > 0 for r in rows]),
                               'raw_inside_rate': np.mean([i(r, 'raw_inside_count') > 0 for r in rows]),
                               'f0_best_raw_iou_mean': np.nanmean([f(r, 'F0_joint_best_iou') or np.nan for r in rows]),
                               'f0_best_raw_iou50_rate': np.mean([(f(r, 'F0_joint_best_iou') or 0) >= 0.5 for r in rows]),
                               'f0_best_raw_iou75_rate': np.mean([(f(r, 'F0_joint_best_iou') or 0) >= 0.75 for r in rows]),
                               'f0_center_hit_rate': np.mean([i(r, 'F0_joint_best_center_hit') == 1 for r in rows]),
                               'f0_score_mean': np.nanmean([f(r, 'F0_joint_best_score') or np.nan for r in rows]),
                               'cls_prob_official_mean': np.nanmean([f(r, 'official_cls_prob_mean') or np.nan for r in rows]),
                               'ctr_pred_official_mean': np.nanmean([f(r, 'centerness_pred_mean') or np.nan for r in rows]),
                               'ctr_target_official_mean': np.nanmean([f(r, 'centerness_target_mean') or np.nan for r in rows]),
                               'ctr_mae_mean': np.nanmean([f(r, 'centerness_mae') or np.nan for r in rows])})
    write(OUT / 'head_group_summary.csv', group_rows)

    reg_counts = Counter(r['error_type'] for r in reg if r['split'] == 'val')
    gt_val = [r for r in gt if r['split'] == 'val']
    val_n = len(gt_val)
    def post_row(name: str) -> dict:
        return next(r for r in post if r['config'] == name)
    baseline = post_row('F0_joint_thr020_topk1000_nms060_cap100')
    f0_low = post_row('F0_joint_thr010_topk1000_nms060_cap100')
    f1_low = post_row('F1_cls_thr010_topk1000_nms060_cap100')
    f2_low = post_row('F2_weighted_thr010_topk1000_nms060_cap100')
    cap200 = post_row('F0_joint_thr020_topk1000_nms060_cap200')
    topk3000 = post_row('F0_joint_thr020_topk3000_nms060_cap100')
    ab_summary = read(OUT / 'centerness_ablation_summary.csv')
    write(OUT / 'candidate_recall_vs_budget.csv', ab_summary)
    def abrow(score: str, budget: str) -> dict:
        return next(r for r in ab_summary if r['score_variant'] == score and r['budget'] == budget)
    ranking100 = {s: abrow(s, '100') for s in ('F0_joint', 'F1_cls', 'F2_cls075_ctr025')}
    lines = [
        '# FCOS Head Diagnosis & High-Recall Optimization', '',
        '## Scope and frozen boundary', '',
        '- Frozen Single FCOS E11 checkpoint; no FCOS training, no new Feature extraction, no Test use, and no ABMIL modification.',
        '- One shared Forward was run on 10 representative Train WSI and all 57 Validation WSI. All score/post-processing comparisons are offline.',
        '', '## 1. Classification Head', '',
        '- Validation official-positive vs reliable-background samples: AUROC `0.9884`, AUPRC `0.7876`; Train subset AUROC `0.9967`, AUPRC `0.9496`.',
        '- The Train→Val AUPRC gap indicates generalization/calibration pressure, but the classification head is not globally unlearned.',
        f'- At fixed background FPR 5%, Validation TLS recall is `0.9619`; high-classification/low-centerness positive anchors count is `53/5200`.',
        '- This evidence does not support immediately changing Projection, Scatter Mean, or replacing the Classification Head.',
        '', '## 2. Regression Head', '',
        f"- Validation raw best-IoU error categories: `{dict(reg_counts)}`.",
        f"- Raw candidates reach IoU50 for `{reg_counts.get('good_raw_localization', 0)}/{val_n}` GT only when choosing the best raw box by IoU; this is an oracle localization diagnostic, not deployed recall.",
        '- The gap between raw localization potential and final IoU50 coverage shows that ranking and post-processing remove or fail to retain useful boxes.',
        '- The dominant regression evidence is low IoU/shape error; center-offset and no-raw-candidate cases are smaller subsets.',
        '', '## 3. Centerness Head', '',
        '- Validation centerness target/prediction MAE is `0.1370`, with correlation `0.6077`; it is imperfect but not a failed head.',
        f"- NMS-free top-100 Polygon Recall: F0 joint `{ranking100['F0_joint']['polygon_recall']}`, F1 classification-only `{ranking100['F1_cls']['polygon_recall']}`, F2 weighted `{ranking100['F2_cls075_ctr025']['polygon_recall']}`.",
        '- Removing Centerness from ranking is clearly worse at fixed budgets. Keep Centerness in the candidate-generator score; if needed, weaken rather than delete it.',
        '', '## 4. Targeted offline post-processing', '',
        f"- Baseline F0 threshold 0.20: Polygon Recall `{baseline['polygon_recall']}`, IoU50 `{baseline['iou50_recall']}`, `{baseline['mean_candidates_per_wsi']}` candidates/WSI, `{baseline['fp_per_wsi']}` FP/WSI.",
        f"- F0 threshold 0.10: Polygon Recall `{f0_low['polygon_recall']}`, IoU50 `{f0_low['iou50_recall']}`, `{f0_low['mean_candidates_per_wsi']}` candidates/WSI, `{f0_low['fp_per_wsi']}` FP/WSI.",
        f"- F2 threshold 0.10: Polygon Recall `{f2_low['polygon_recall']}`, IoU50 `{f2_low['iou50_recall']}`, `{f2_low['mean_candidates_per_wsi']}` candidates/WSI, `{f2_low['fp_per_wsi']}` FP/WSI.",
        f"- F1 threshold 0.10: Polygon Recall `{f1_low['polygon_recall']}`, IoU50 `{f1_low['iou50_recall']}`, `{f1_low['mean_candidates_per_wsi']}` candidates/WSI, `{f1_low['fp_per_wsi']}` FP/WSI.",
        f"- Raising cap 100→200 at threshold 0.20 improves Polygon Recall only from `{baseline['polygon_recall']}` to `{cap200['polygon_recall']}`; Top-k 1000→3000 makes no change (`{topk3000['polygon_recall']}`).",
        '- Therefore the lowest-cost lever with measurable gain is score threshold / score calibration, not Top-k or Detection Cap.',
        '', '## 5. Decision', '',
        '- Centerness should remain in inference ranking.',
        '- Keep the current 20× Feature, Projection, Scatter Mean and E11 checkpoint frozen for now.',
        '- Do not start a FCOS training Pilot yet: a threshold-only change already improves candidate recall, while no evidence shows a catastrophic individual Head failure.',
        '- Sensitivity-first Validation operating point: F0 joint score with threshold 0.10 (Recall 0.8488, but high FP/WSI 89.63).',
        '- More conservative compromise: F2 `P_cls^0.75 P_ctr^0.25` with threshold 0.10 (Recall 0.8379, FP/WSI 54.84). Select between these only after an explicit FP/WSI budget is fixed; do not use Test for this choice.',
        '', '## 6. Required outputs', '',
        '- `per_gt_head_diagnosis.csv` — GT-level Classification / Regression / Centerness evidence.',
        '- `per_candidate_head_diagnosis.csv` — shared raw candidate IDs and all three score components.',
        '- `centerness_ablation.csv`, `centerness_ablation_summary.csv` and `candidate_recall_vs_budget.csv` — NMS-free fixed-budget comparison.',
        '- `regression_error_analysis.csv` — raw localization categories.',
        '- `postprocessing_comparison.csv` and `postprocessing_summary.csv` — targeted offline comparisons.',
        '- `head_group_summary.csv` and `head_metric_summary.csv` — subgroup and head metrics.',
        '- `final_recommendation.md` and `provenance.json`.',
    ]
    (OUT / 'head_diagnosis_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    final = ['# Final Recommendation', '', '1. Keep Centerness in the inference score. F0 joint ranking beats Classification-only ranking at fixed NMS-free budgets.', '', '2. Do not retrain FCOS yet. The classification head has strong local separation, the centerness head is imperfect but useful, and threshold relaxation gives a measurable recall gain without another Forward.', '', '3. Use Validation-only operating-point candidates:', '', f'- Sensitivity-first: `F0_joint_thr010_topk1000_nms060_cap100` — Polygon Recall {f0_low["polygon_recall"]}, IoU50 {f0_low["iou50_recall"]}, FP/WSI {f0_low["fp_per_wsi"]}.', f'- Lower-FP compromise: `F2_weighted_thr010_topk1000_nms060_cap100` — Polygon Recall {f2_low["polygon_recall"]}, IoU50 {f2_low["iou50_recall"]}, FP/WSI {f2_low["fp_per_wsi"]}.', '', '4. Fix an explicit FP/WSI budget before selecting one operating point. Do not tune this on Test.', '', '5. Only if the acceptable FP/WSI budget rejects both points should the next step be one targeted FCOS Pilot, chosen from the dominant raw localization/Train→Val classification gap. Do not launch multiple Head configurations.', '']
    (OUT / 'final_recommendation.md').write_text('\n'.join(final), encoding='utf-8')
    print(json.dumps({'status': 'finalized', 'out': str(OUT), 'val_gt': val_n, 'regression_types': dict(reg_counts)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
