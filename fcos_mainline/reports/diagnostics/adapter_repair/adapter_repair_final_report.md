# TLS Detection — FCOS Adapter Repair v1 Final Report

## Final conclusion

- Mapping consolidation: **PASS**. The shared mapping preserves formal V1 behavior; the existing 281-slide audit reports 5,817,707 coordinate rows and zero mismatches.
- Empty-cell background masking: **PASS**. The independent implementation passes all seven unit tests and leaves official foreground supervision unchanged.
- One-slide learnability: **PASS**. `PA2021531-25-26` reached the fixed-threshold acceptance target for three consecutive evaluation cycles at epochs [85, 90, 95].
- Formal Baseline V1, its checkpoint, Feature/Coordinates/XML/Manifest/Split, and source training path were not overwritten.

## Experiment scope and architecture

- Input: H-Optimus-1 `[N,1536]` plus H5 Level-0 top-left Coordinates.
- Adapter: existing `Linear → LayerNorm → GELU → Scatter Mean → Feature Grid + Mask`.
- Backbone: existing single-level stride-1 FeatureGridFPN.
- Detector: Torchvision 0.18 FCOS Head, official target assignment, box coder, decode and NMS.
- New behavior: `classification_valid = valid_feature_cell OR official_foreground`; invalid background cells are omitted only from classification reduction. Regression and centerness use the complete official foreground set, including empty positive cells.
- Training: one Train WSI, no augmentation, FP32, seed 42, AdamW `lr=1e-4`, `weight_decay=1e-4`, max 300 epochs, evaluation every 5 epochs.

## GT context support audit

- Formal WSI: 281
- GT rows: 2878 (expected 2878)
- Direct Feature Support: 2744
- Contextual Feature Support: 108
- No Sufficient Feature Context: 18
- No Official Positive Assignment: 8

The historical 134 GTs without a valid positive Feature are not all equivalent: 108 have a valid Feature within the exact seven-cell Chebyshev receptive-field radius of an official positive anchor; 18 lack sufficient context; 8 have no official FCOS positive assignment. The categories in this report are disjoint; the older patch-uncovered/center-empty counts overlap and must not be added.

## Mapping and Assignment evidence

- Origin remains `(0,0)`.
- H5 coordinates remain absolute Level-0 patch top-left coordinates.
- Patch center is mapped to the nearest integer Torchvision anchor using the existing shared function.
- GT boxes use the same GridSpec and Level-0-to-grid conversion.
- The optimized context audit was compared against dense Torchvision 0.18 assignment on overlapping-GT cases and then compared row-by-row against all 2878 historical official/valid positive counts: mismatch 0.
- Existing mapping unit tests: synthetic equivalence PASS; Torchvision 0.18 anchor-center test PASS; GridSpec round trip PASS; formal 281-slide exact equivalence PASS.

## Mask unit-test evidence

- All-one mask equals official FCOS loss numerically.
- Empty background cells no longer contribute classification loss.
- Empty official-positive cells retain classification, regression and centerness supervision.
- All-empty/no-positive inputs produce finite losses and backward successfully.
- Mask dimensions are checked strictly and loss normalization matches Torchvision.

## One-slide overfit result

- Slide: `PA2021531-25-26`
- Ground truth: Primary 14, Secondary 16, Total 30.
- Best/accepted result at epoch 85 (fixed threshold 0.5): predicted Primary 14, Secondary 16, Total 30; Center Precision 1.0000, Recall 1.0000, F1 1.0000; FP 0, FN 0; Primary/Secondary/Total count absolute errors 0/0/0.
- Acceptance epochs: [85, 90, 95].
- Runtime grid: 180×331 = 59580 cells; 17418 valid cells (29.2346% occupancy).
- Runtime official positives: 355; valid-positive anchors: 353; empty-positive anchors: 2.

## Interpretation and next step

This experiment demonstrates that the repaired adapter plus the conservative Empty-Cell Background Loss mask can memorize a clean, fully supported two-class WSI while retaining the official FCOS core. It does not prove full-split generalization. The next controlled step is a 4-slide experiment using the same code and hyperparameters, followed by the 12-slide experiment only if the 4-slide result remains learnable. Do not jump directly to 195/57/29 full training based on this one-slide result.

## Independent artifacts

- Context CSV: `/data2/lyt/TLS_Detection_Starter/reports/diagnostics/adapter_repair/gt_context_support.csv`
- Context report: `/data2/lyt/TLS_Detection_Starter/reports/diagnostics/adapter_repair/gt_context_support_report.md`
- Mask tests: `/data2/lyt/TLS_Detection_Starter/reports/diagnostics/adapter_repair/loss_mask_tests.md`
- Training history: `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/round1_masked_background/overfit_training_history.csv`
- Overfit metrics: `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/round1_masked_background/overfit_metrics.json`
- Best checkpoint: `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/round1_masked_background/best.pt`
- Configuration: `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/round1_masked_background/config.json`

## Code SHA256

- `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/adapter_repair_model.py`: `0c3f077c719329630b82ddd76c9357f39835be8b260c1c724c826648fb752079`
- `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/masked_fcos.py`: `1bdc33831215aef61290542f5e60f5e98f9a9b5d39fdaa7769e2e5cc4932ef9f`
- `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/train_one_slide.py`: `c5050983dabf98c37b179a036f19edfe37cc470ab97bbc9e08bc80ff969ce3cf`
- `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/test_masked_fcos.py`: `395f717e030070b04f78f02fe04d115b053b19a5d2fe218cef969577925d8547`
- `/data2/lyt/TLS_Detection_Starter/src/tlsdet/model.py`: `601f49be530f6d12f07c3a6777bf534e2f6c02ab642d461d7ec8a61bc4d7d8d8`
- `/data2/lyt/TLS_Detection_Starter/src/tlsdet/dataset.py`: `ddd5f0faccbfbe5d4ef30430325a8cca2318c1a13dd36efbbb8997a728e8ef27`
- `/data2/lyt/TLS_Detection_Starter/src/tlsdet/feature_io.py`: `10683e4d915d4fd0bd748111b9e8fb682e114236df48504d8bc7a69b267bf466`
- `/data2/lyt/TLS_Detection_Starter/src/tlsdet/metrics.py`: `a6ff02055e38f66650d417d119f86e581802509ee2f3725c5eb095b83debcbea`
- `/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v2/mapping_consolidation.py`: `a729163c247b82054a71b533fe8ecb635c56f7925ef3c1d519075e2738dea37f`
- `/data2/lyt/TLS_Detection_Starter/.venv/lib/python3.10/site-packages/torchvision/models/detection/fcos.py`: `d76990dfb0f78695d0eee1811b258cb73c208c940fbba69dc2f8f307ec319f0d`
