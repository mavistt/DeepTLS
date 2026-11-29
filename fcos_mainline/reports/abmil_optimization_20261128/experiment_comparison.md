# TLS Candidate-level Gated ABMIL Optimization

实验目录：`/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/abmil_optimization_20261128_v3`

## Scope and frozen components

- Frozen upstream detector: Single E11 FCOS, epoch 11.
- Candidate pool: score >= 0.20, FCOS internal NMS IoU 0.60, top-k 1000, maximum 100 candidates per WSI.
- MIL: unchanged Gated ABMIL, H-Optimus 1536 -> 256, attention 128, three classes `[Background, Primary, Secondary]`.
- Split: 195/57/29 WSI; Test was not used for training, early stopping, or threshold selection.

## Stage 0 audit

The reused historical candidate dataset passed the critical checks. Train contains 1047 safe Background, 1611 Primary, and 664 Secondary training Bags. Validation contains 510 safe Background, 306 Primary, 168 Secondary, and 72 Uncertain candidates. The 266 Train Uncertain candidates were excluded from negative training. No train/validation case overlap was found, and the historical builder verified non-empty Bags with the shared 0.5x ROI expansion and up-to-8-patch fallback rule.

## Candidate-level Validation comparison

Main candidate metric excludes Uncertain candidates (984 Val candidates); the compatibility metric including Uncertain is stored separately in each stage's `val_metrics.json`.

| Version | Best epoch | Macro F1 | Background F1 | Primary F1 | Secondary F1 |
|---|---:|---:|---:|---:|---:|
| Historical E11 + MIL v2 | 6 | 0.5782 | 0.5232 | 0.6494 | 0.5621 |
| Stage 1: Secondary oversampling | 19 | 0.6154 | 0.5661 | 0.6827 | 0.5974 |
| Stage 2: oversampling + Bag augmentation | 14 | **0.6235** | **0.5830** | **0.6888** | **0.5987** |

Stage 1 passed the predeclared gate: Macro F1 and Secondary F1 improved without Background or Primary F1 degradation. Stage 2 was therefore executed automatically. It used 3520 augmentation Bags, including ROI jitter, Patch dropout, 173 safe-background samples, and 25 GT-assisted Secondary samples; the GT-assisted component was capped below 10% of the original Train Bag count.

## System-level Validation after reconnecting to frozen E11 FCOS

The operating threshold was selected on Validation by minimum Total Count MAE with Overall F1 as tie-break.

| Version | Selected threshold | Primary Count MAE | Secondary Count MAE | Total Count MAE | Joint exact | Center F1 | FP/WSI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical E11 + MIL v2 | 0.20 | 3.263 | 2.544 | 4.965 | 0.140 | 0.493 | 5.263 |
| Stage 1 | 0.30 | 3.509 | **1.895** | 4.842 | 0.105 | 0.489 | **3.754** |
| Stage 2 | **0.25** | **3.105** | 2.246 | **4.544** | 0.105 | **0.497** | 5.070 |

Stage 2 is the final Validation-selected version because it gives the lowest Total Count MAE and the best Center F1 among the three versions. Stage 1 has the lowest Secondary Count MAE and FP/WSI, so it remains an important operating-point alternative if Secondary precision/false-positive budget is prioritized.

## Final frozen Test evaluation

After selecting Stage 2 and threshold 0.25 using Validation only, one Test-only evaluation was run:

| Metric | Test |
|---|---:|
| Primary Count MAE | 4.103 |
| Secondary Count MAE | 3.552 |
| Total Count MAE | 7.310 |
| Joint Count Exact Accuracy | 0.034 |
| Center Precision / Recall / F1 | 0.379 / 0.619 / 0.470 |
| FP/WSI | 9.828 |

These Test values are descriptive only; no model, checkpoint, or threshold was changed after observing Test.

## Conclusion

1. The candidate data audit did not reveal a critical split, label-policy, or Bag-construction failure.
2. Secondary oversampling materially improved candidate-level classification, especially Secondary recall/F1, while Background and Primary also improved.
3. Bag augmentation produced a further small candidate-level improvement and the best Validation system-level Total Count MAE.
4. The improvement does not remove the upstream FCOS candidate-pool limitation: MIL still cannot recover TLS not proposed by E11.
5. Final frozen choice: Stage 2 checkpoint, Validation-selected system threshold 0.25. Stage 1 remains the lower-FP alternative.
