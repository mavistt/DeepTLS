# Binary Gated ABMIL — TLS vs Background

## Scope and provenance

- Branch: `fcos/route-b-abmil-20261130`
- Split V2: 195 Train WSI; Validation was kept at 57 WSI / 1,964 real FCOS candidates / 549 GT.
- Frozen: Joint FCOS E4, H-Optimus 1536-D features, coordinates, and the Region-Augmented Stage-2 initialization.
- Test data: not read or used.
- Score fusion: not used; the binary model uses only the Feature Bag.
- Device: `cuda:6`; seeds: 42, 43, 44.

## Data repair and binary manifest

The original Region-Augmented manifest had 6,769 rows. The binary construction recomputed polygon support from Train coordinates and applied the existing support gate (target polygon patch count >= 3 and target polygon patch ratio >= 0.090909). Cross-class ambiguity was merged into TLS when the support gate passed; candidate-center-inside-polygon was not required. A Background row was excluded when any Bag patch center fell inside any annotated TLS polygon.

| Quantity | Result |
|---|---:|
| Binary training rows | 5,632 |
| TLS rows | 3,019 |
| Background rows | 2,613 |
| Ignore rows | 1,137 |
| Recovered cross-class positives | 87 |
| Contaminated Background excluded | 319 |
| Unique positive GT | 1,601 |

The effective binary dataset is therefore not the old 5,864-row three-class training set: 319 contaminated backgrounds were removed and 87 previously ambiguous positives were recovered. All training rows passed the loader/index audit; no Validation/Test row entered construction.

## Training protocol

- Binary `TLSCandidateMIL`: input 1536, hidden 256, attention 128, dropout 0.10, two outputs.
- Initialization: Region-Augmented best checkpoint, strict shared encoder/attention loading; binary classifier reinitialized.
- Balanced batches: 32 TLS + 32 Background; one positive contribution per unique GT group per epoch.
- AdamW, LR 1e-4 (Phase 1), 5e-5 (Phase 2), weight decay 1e-4, gradient clipping 10.
- Patch drop: 10% when K >= 16, minimum 4 patches.
- Phase 1: up to 10 epochs, patience 3. Phase 2: Train-only hard-negative mining, 25% hard negatives / 75% random background, up to 5 epochs, patience 2.
- No extra Secondary oversampling.

## Three-seed results

| Seed | Selected phase | WSI F1 | Precision | Recall | AUROC | AUPRC |
|---:|---|---:|---:|---:|---:|---:|
| 42 | Phase 2 | 0.4715 | 0.4047 | 0.5647 | 0.7637 | 0.6479 |
| 43 | Phase 1 | 0.4744 | 0.3629 | 0.6849 | 0.7733 | 0.6423 |
| 44 | Phase 2 | 0.4654 | 0.3461 | 0.7104 | 0.7708 | 0.6432 |

Across seeds, selected WSI F1 was 0.4703 +/- 0.0048 and AUROC was approximately 0.7674 +/- 0.0036. Recall varies more than F1 because the Validation threshold is selected by WSI F1. Phase 2 improved the selected F1 for seed 42, but Phase 1 remained better for seed 43; it should therefore be treated as an optional hard-negative refinement, not a universally superior phase.

## Ensemble and frozen-method comparison

The three-seed ensemble selected Validation threshold 0.37:

- 388 TP / 161 FN / 714 FP among 549 GT
- Recall 0.7067, precision 0.3521, F1 0.4700
- 12.53 FP/WSI, total count MAE 10.89
- Candidate-level AUROC 0.7766 and AUPRC 0.6532 on the fixed 1,964-candidate pool

| Method | Recall | Precision | F1 | FP/WSI | Total count MAE | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Binary Ensemble | 0.7067 | 0.3521 | 0.4700 | 12.53 | 10.89 | 0.7766 | 0.6532 |
| Region-Augmented 3-class | 0.6685 | 0.3420 | 0.4525 | 12.39 | 10.07 | 0.7270 | 0.5950 |
| Historical M1 | 0.6266 | 0.3461 | 0.4459 | 11.40 | 9.56 | 0.7005 | 0.5686 |

Relative to the frozen Region-Augmented 3-class model, Binary ABMIL adds about 3.8 percentage points recall and 1.75 points F1, with a small FP/WSI increase of about 0.14 and a higher total-count MAE. Relative to M1, recall increases by about 8.0 points and F1 by about 2.4 points, again at the cost of more false positives and count error.

## Cascade result

The frozen Region-Augmented subtype classifier was applied after binary TLS acceptance. Conditional Primary/Secondary accuracy was 0.8814. Primary count MAE was 7.21, Secondary count MAE 4.39, and total count MAE 10.89. This is a subtype-conditional result: the binary detector still determines whether a candidate enters the cascade, so missed TLS remain end-to-end errors.

## Conclusions and recommendation

1. The data repair was useful and evidence-based: 87 supported ambiguous positives were recovered and 319 polygon-contaminated backgrounds were removed.
2. Binary TLS-vs-Background learning improves candidate discrimination and Validation recall over both frozen three-class baselines on the same 1,964-candidate pool.
3. The gain is not free: precision remains low and total-count MAE is worse. The method is therefore a recall-oriented candidate gate, not yet a final counting model.
4. Three-seed F1 is stable, while recall is threshold-sensitive. Phase 2 should not be assumed to improve every seed.
5. The next justified step is a controlled Validation-only operating-point analysis of Binary Ensemble plus frozen subtype classification, followed by Test evaluation only after the threshold and reporting protocol are frozen. Do not start another FCOS or ABMIL architecture search from these results.

All detailed CSV/JSON artifacts, per-seed histories, threshold sweep, Validation predictions, provenance, and the executable training script are included in the corresponding diagnostics report directory. Checkpoint binaries remain on HPC and are not committed to GitHub.
