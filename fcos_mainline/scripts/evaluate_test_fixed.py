from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path('/data2/lyt/TLS_Detection_Starter'); V2 = ROOT / 'experiments/fcos_adapter_repair_v1/split_v2_20261120'; sys.path.insert(0, str(ROOT / 'experiments/stage2_mil_v2_hard_background'))
from evaluate_mil_v2_system import match, parse_gt, prf, write_csv


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); ap.add_argument('--threshold', type=float, required=True); ap.add_argument('--out', required=True); args = ap.parse_args()
    sys.path.insert(0, str(ROOT / 'src')); from tlsdet.dataset import read_manifest
    recs = {}
    for split in ('train', 'val', 'test'):
        for r in read_manifest(V2 / f'manifests/{split}.csv', ROOT): recs[r.slide_id] = r
    outputs = json.loads((Path(args.run) / 'test_outputs.json').read_text(encoding='utf-8')); per = []
    for slide in outputs:
        gt = parse_gt(recs[slide['slide_id']].annotation_dir); preds = [p for p in slide['candidates'] if int(p['predicted_class']) != 0 and float(p['fg_score']) >= args.threshold]; tp, fp, fn, cs = match(gt, preds); gt1 = sum(g['class_id'] == 1 for g in gt); gt2 = sum(g['class_id'] == 2 for g in gt); pred1 = sum(int(p['predicted_class']) == 1 for p in preds); pred2 = sum(int(p['predicted_class']) == 2 for p in preds); per.append({'slide_id': slide['slide_id'], 'gt_total': len(gt), 'pred_total': len(preds), 'tp': tp, 'fp': fp, 'fn': fn, 'gt_primary': gt1, 'gt_secondary': gt2, 'pred_primary': pred1, 'pred_secondary': pred2, 'primary_abs_error': abs(pred1 - gt1), 'secondary_abs_error': abs(pred2 - gt2), 'total_abs_error': abs(len(preds) - len(gt)), 'joint_count_exact': int(pred1 == gt1 and pred2 == gt2), 'primary_tp': cs[1][0], 'primary_fp': cs[1][1], 'primary_fn': cs[1][2], 'secondary_tp': cs[2][0], 'secondary_fp': cs[2][1], 'secondary_fn': cs[2][2]})
    n = len(per); tp = sum(x['tp'] for x in per); fp = sum(x['fp'] for x in per); fn = sum(x['fn'] for x in per); p, r, f = prf(tp, fp, fn); p1, r1, f1 = prf(sum(x['primary_tp'] for x in per), sum(x['primary_fp'] for x in per), sum(x['primary_fn'] for x in per)); p2, r2, f2 = prf(sum(x['secondary_tp'] for x in per), sum(x['secondary_fp'] for x in per), sum(x['secondary_fn'] for x in per)); result = {'split': 'test', 'threshold': args.threshold, 'n_wsi': n, 'gt_total': sum(x['gt_total'] for x in per), 'pred_total': sum(x['pred_total'] for x in per), 'tp': tp, 'fp': fp, 'fn': fn, 'precision': p, 'recall': r, 'f1': f, 'primary_precision': p1, 'primary_recall': r1, 'primary_f1': f1, 'secondary_precision': p2, 'secondary_recall': r2, 'secondary_f1': f2, 'primary_count_mae': sum(x['primary_abs_error'] for x in per) / max(n, 1), 'secondary_count_mae': sum(x['secondary_abs_error'] for x in per) / max(n, 1), 'total_count_mae': sum(x['total_abs_error'] for x in per) / max(n, 1), 'joint_count_exact_accuracy': sum(x['joint_count_exact'] for x in per) / max(n, 1), 'center_precision': p, 'center_recall': r, 'center_f1': f, 'fp_per_wsi': fp / max(n, 1)}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False); write_csv(out / 'test_per_slide.csv', per); (out / 'test_metrics.json').write_text(json.dumps({'selection_frozen_from_validation': True, 'selected_threshold': args.threshold, 'test': result}, ensure_ascii=False, indent=2), encoding='utf-8'); print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__': main()
