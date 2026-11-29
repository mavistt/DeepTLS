from __future__ import annotations

import csv
import json
from pathlib import Path


RUN = Path('/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/FCOS_Hard_TLS_Localization_V1_20261129')


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    seen = set()
    for row in rows:
        for k in row:
            if k not in seen:
                fields.append(k)
                seen.add(k)
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    history = json.loads((RUN / 'history.json').read_text(encoding='utf-8'))
    provenance = json.loads((RUN / 'provenance.json').read_text(encoding='utf-8'))
    status = json.loads((RUN / 'run_status.json').read_text(encoding='utf-8'))
    validations = [row for row in history if 'validation' in row]
    epoch0 = next(row for row in validations if int(row['epoch']) == 0)
    best_epoch = int(status.get('best_epoch', 0))
    last_epoch = int(status.get('last_completed_epoch', history[-1]['epoch']))
    best = next((row for row in validations if int(row['epoch']) == best_epoch), epoch0)
    last = next((row for row in validations if int(row['epoch']) == last_epoch), validations[-1])

    comparison = []
    for row in validations:
        v = row['validation']
        comparison.append({
            'epoch': row['epoch'],
            'role': 'epoch0_baseline' if row['epoch'] == 0 else ('best_checkpoint' if row['epoch'] == best_epoch else ('last_completed' if row['epoch'] == last_epoch else 'validation_checkpoint')),
            'center_recall': v['center_recall'],
            'iou50_recall': v['iou50_recall'],
            'fp_per_wsi': v['fp_per_wsi'],
            'average_candidates_per_wsi': v['average_candidates_per_wsi'],
            'ap_50': v['ap_50'],
            'medium_center_recall': v['breakdowns']['medium']['center_recall'],
            'medium_iou50_recall': v['breakdowns']['medium']['iou50_recall'],
            'large_center_recall': v['breakdowns']['large']['center_recall'],
            'large_iou50_recall': v['breakdowns']['large']['iou50_recall'],
            'primary_center_recall': v['breakdowns']['primary']['center_recall'],
            'secondary_center_recall': v['breakdowns']['secondary']['center_recall'],
        })
    write_csv(RUN / 'epoch_comparison.csv', comparison)

    stratified = []
    for row in (epoch0, best, last):
        v = row['validation']
        for group, metrics in v['breakdowns'].items():
            stratified.append({'epoch': row['epoch'], 'role': 'epoch0_baseline' if row['epoch'] == 0 else ('best_checkpoint' if row['epoch'] == best_epoch else 'last_completed'), 'group': group, **metrics})
    write_csv(RUN / 'hard_tls_stratified_metrics.csv', stratified)

    provenance['status'] = status
    provenance['best_epoch'] = best_epoch
    provenance['last_completed_epoch'] = last_epoch
    provenance['checkpoint_files'] = {str(p.relative_to(RUN)): p.stat().st_size for p in RUN.glob('checkpoints/*.pt')}
    (RUN / 'checkpoint_provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')
    (RUN / 'training_config.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf-8')

    b0 = epoch0['validation']
    bb = best['validation']
    bl = last['validation']
    summary = [
        '# FCOS Hard TLS Localization V1 — Experiment Summary', '',
        '## Decision', '',
        f'- The only formal pilot completed with early stopping at Epoch `{last_epoch}`; the selected best checkpoint is Epoch `{best_epoch}`.',
        '- Because Epoch 0 remains best under the predeclared selection priority, retain the original E11 checkpoint for downstream use. Do not promote the trained checkpoint.',
        '- No second training configuration was launched.',
        '', '## Fixed experimental boundary', '',
        '- Actual E11 SingleClassTLSFCOS architecture was used: single foreground class, grid_dim 128, stride-1 FPN, scale-conditioning channel, original assignment/mask/BoxCoder/GIoU/Centerness implementation.',
        '- Only `detector.head.regression_head` was trainable. This includes the Regression Tower, `bbox_reg`, and shared `bbox_ctrness`; Projection, Scatter, FPN, Classification Tower, and all other parameters were frozen.',
        '- Train-only hard WSI sampling: weight 2.0 for WSI containing Medium TLS or diagnosed Train low-IoU TLS; ordinary WSI weight 1.0. Fixed steps per Epoch. No Feature-level rotation/flip was used because the pilot prioritized coordinate safety.',
        '- Threshold/NMS/Top-k/Detection Cap stayed fixed. Test was not used.',
        '', '## Epoch 0 vs best vs last', '',
        '| Metric | Epoch 0 | Best | Last |', '|---|---:|---:|---:|',
        f"| Center Recall | {b0['center_recall']:.4f} | {bb['center_recall']:.4f} | {bl['center_recall']:.4f} |",
        f"| IoU50 Recall | {b0['iou50_recall']:.4f} | {bb['iou50_recall']:.4f} | {bl['iou50_recall']:.4f} |",
        f"| Medium Center Recall | {b0['breakdowns']['medium']['center_recall']:.4f} | {bb['breakdowns']['medium']['center_recall']:.4f} | {bl['breakdowns']['medium']['center_recall']:.4f} |",
        f"| Medium IoU50 Recall | {b0['breakdowns']['medium']['iou50_recall']:.4f} | {bb['breakdowns']['medium']['iou50_recall']:.4f} | {bl['breakdowns']['medium']['iou50_recall']:.4f} |",
        f"| Large Center Recall | {b0['breakdowns']['large']['center_recall']:.4f} | {bb['breakdowns']['large']['center_recall']:.4f} | {bl['breakdowns']['large']['center_recall']:.4f} |",
        f"| FP/WSI | {b0['fp_per_wsi']:.4f} | {bb['fp_per_wsi']:.4f} | {bl['fp_per_wsi']:.4f} |",
        f"| AP50 | {b0['ap_50']:.4f} | {bb['ap_50']:.4f} | {bl['ap_50']:.4f} |",
        '',
        '- The pilot reduced training loss, but did not improve the predeclared overall/Medium-centered selection key over Epoch 0. The last model increased IoU50 modestly only in the fixed post-processing view, without improving Center Recall or Medium IoU50 enough to be selected.',
        '- Small TLS remains n=2 and stays at zero in this evaluation; this pilot cannot establish a small-TLS conclusion.',
        '', '## Interpretation', '',
        '1. The current evidence does not justify promoting this regression-only hard-WSI sampling pilot.',
        '2. The failure is not evidence that 20× Feature is unusable; it shows that this specific low-cost regression-only update did not translate into better usable candidate recall under fixed post-processing.',
        '3. The next optimization, if pursued, should first use the saved raw-box geometry gap and a carefully audited regression target/loss design; do not launch another blind sampling or multi-configuration sweep.',
        '', '## Files', '',
        '- `epoch_comparison.csv` — Validation checkpoints and key metrics.',
        '- `hard_tls_stratified_metrics.csv` — Medium/Large/Primary/Secondary fixed-postprocessing metrics.',
        '- `training_config.json` and `checkpoint_provenance.json` — frozen scope, sampling, checkpoint and runtime provenance.',
        '- `history.json`, `epoch0_evaluation_val.json`, `best_evaluation_val.json`/`epoch0_evaluation_val.json`, and checkpoints remain on HPC.',
    ]
    (RUN / 'experiment_summary.md').write_text('\n'.join(summary) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'finalized', 'run_dir': str(RUN), 'best_epoch': best_epoch, 'last_epoch': last_epoch}, ensure_ascii=False))


if __name__ == '__main__':
    main()
