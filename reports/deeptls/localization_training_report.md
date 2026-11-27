# DeepTLS Stage 1 Localization and Training Report

## Scope

All experiments use the audited Split V2 positive-tile manifest and official torchvision Mask R-CNN ResNet50 FPN v2. E0/E1/E2 are exploratory localization diagnostics or positive-tile experiments; annotation completeness is not verified, so formal WSI-level sensitivity, specificity, and counting claims remain BLOCKED.

## E0 diagnosis

- RPN actual top-20 failure at IoU 0.5: `0`.
- RoI input failure at IoU 0.5: `1`.
- Classification/score failures: `2`.
- Mask-only failures: `0`.
- Corrected RPN post-NMS proposal recall at IoU 0.5 is 1.0 at top-20 on the 16-tile E0 overfit set; increasing proposal budget therefore does not explain the final misses.
- GT Box Oracle gives Box Recall@0.5 = 1.0 but dual-class accuracy = 0.625, with Secondary class accuracy 0.0 on the oracle subset; this isolates RoI classification as the dominant E0 bottleneck on this diagnostic set.

## Experiment table

See `localization_ablation_results.csv` for machine-readable metrics. Source class IDs are retained as Primary/Secondary metadata even in single-class experiments.

## Limitations and next gate

- Positive-tile metrics do not measure false positives on verified negative tissue because annotation completeness is UNKNOWN/BLOCKED.
- Actual WSI inference must use an independent grid/overlap tiler, not annotation-centered GT locations; formal WSI evaluation is not claimed in this report.
- Swin/SENet/Cell Mask R-CNN are intentionally not started; the current detector localization/classification gate must be resolved first.
