# FCOS Head Diagnosis & High-Recall Optimization

## Scope and frozen boundary

- Frozen Single FCOS E11 checkpoint; no FCOS training, no new Feature extraction, no Test use, and no ABMIL modification.
- One shared Forward was run on 10 representative Train WSI and all 57 Validation WSI. All score/post-processing comparisons are offline.

## 1. Classification Head

- Validation official-positive vs reliable-background samples: AUROC `0.9884`, AUPRC `0.7876`; Train subset AUROC `0.9967`, AUPRC `0.9496`.
- The Train→Val AUPRC gap indicates generalization/calibration pressure, but the classification head is not globally unlearned.
- At fixed background FPR 5%, Validation TLS recall is `0.9619`; high-classification/low-centerness positive anchors count is `53/5200`.
- This evidence does not support immediately changing Projection, Scatter Mean, or replacing the Classification Head.

## 2. Regression Head

- Validation raw best-IoU error categories: `{'good_raw_localization': 429, 'no_raw_candidate_inside_polygon': 3, 'low_iou_or_shape': 111, 'center_offset': 6}`.
- Raw candidates reach IoU50 for `429/549` GT only when choosing the best raw box by IoU; this is an oracle localization diagnostic, not deployed recall.
- The gap between raw localization potential and final IoU50 coverage shows that ranking and post-processing remove or fail to retain useful boxes.
- The dominant regression evidence is low IoU/shape error; center-offset and no-raw-candidate cases are smaller subsets.

## 3. Centerness Head

- Validation centerness target/prediction MAE is `0.1370`, with correlation `0.6077`; it is imperfect but not a failed head.
- NMS-free top-100 Polygon Recall: F0 joint `0.6903460837887068`, F1 classification-only `0.5792349726775956`, F2 weighted `0.6265938069216758`.
- Removing Centerness from ranking is clearly worse at fixed budgets. Keep Centerness in the candidate-generator score; if needed, weaken rather than delete it.

## 4. Targeted offline post-processing

- Baseline F0 threshold 0.20: Polygon Recall `0.8069216757741348`, IoU50 `0.5846994535519126`, `33.49122807017544` candidates/WSI, `25.719298245614034` FP/WSI.
- F0 threshold 0.10: Polygon Recall `0.848816029143898`, IoU50 `0.6211293260473588`, `97.80701754385964` candidates/WSI, `89.63157894736842` FP/WSI.
- F2 threshold 0.10: Polygon Recall `0.8378870673952641`, IoU50 `0.6138433515482696`, `62.91228070175438` candidates/WSI, `54.8421052631579` FP/WSI.
- F1 threshold 0.10: Polygon Recall `0.8233151183970856`, IoU50 `0.5901639344262295`, `46.21052631578947` candidates/WSI, `38.280701754385966` FP/WSI.
- Raising cap 100→200 at threshold 0.20 improves Polygon Recall only from `0.8069216757741348` to `0.8142076502732241`; Top-k 1000→3000 makes no change (`0.8069216757741348`).
- Therefore the lowest-cost lever with measurable gain is score threshold / score calibration, not Top-k or Detection Cap.

## 5. Decision

- Centerness should remain in inference ranking.
- Keep the current 20× Feature, Projection, Scatter Mean and E11 checkpoint frozen for now.
- Do not start a FCOS training Pilot yet: a threshold-only change already improves candidate recall, while no evidence shows a catastrophic individual Head failure.
- Sensitivity-first Validation operating point: F0 joint score with threshold 0.10 (Recall 0.8488, but high FP/WSI 89.63).
- More conservative compromise: F2 `P_cls^0.75 P_ctr^0.25` with threshold 0.10 (Recall 0.8379, FP/WSI 54.84). Select between these only after an explicit FP/WSI budget is fixed; do not use Test for this choice.

## 6. Required outputs

- `per_gt_head_diagnosis.csv` — GT-level Classification / Regression / Centerness evidence.
- `per_candidate_head_diagnosis.csv` — shared raw candidate IDs and all three score components.
- `centerness_ablation.csv`, `centerness_ablation_summary.csv` and `candidate_recall_vs_budget.csv` — NMS-free fixed-budget comparison.
- `regression_error_analysis.csv` — raw localization categories.
- `postprocessing_comparison.csv` and `postprocessing_summary.csv` — targeted offline comparisons.
- `head_group_summary.csv` and `head_metric_summary.csv` — subgroup and head metrics.
- `final_recommendation.md` and `provenance.json`.
