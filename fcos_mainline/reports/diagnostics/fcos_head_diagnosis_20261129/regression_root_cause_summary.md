# FCOS Regression Root Cause Analysis

## Scope and evidence boundary

- This is a CPU/offline analysis of the existing E11 outputs. No new Forward, Feature extraction, FCOS training, ABMIL change, post-processing search, or Test use was performed.
- The GT-level table contains `706` instances: `157` representative Train GT and `549` Validation GT.
- Oracle regression means the best raw candidate by IoU before score selection. F0-selected regression means the candidate selected by the saved joint-score ranking. They must not be conflated.

## 1. Root-cause flags on Validation

| Flag | Definition | Count | Rate |
|---|---|---:|---:|
| A_support_or_assignment | No valid feature/positive support in the saved support fields. | 27/549 | 0.049 |
| B_oracle_regression_failure | Best raw candidate IoU < 0.50, before score/post-processing. | 120/549 | 0.219 |
| C_low_classification_response | Raw candidate exists but selected F0 classification probability < 0.20. | 148/549 | 0.270 |
| D_centerness_suppression | Classification ≥ 0.20, centerness < 0.20, and F0 joint score < 0.20. | 0/549 | 0.000 |
| E_postprocessing_loss | Raw Polygon Hit at 0.20 exists but final 0.20 candidate manifest does not cover the GT. | 86/549 | 0.157 |

- These flags are intentionally non-exclusive. Overlap counts are in `root_cause_summary.csv`; a GT can have regression and post-processing evidence simultaneously.
- The direct bottleneck signal is regression/localization: oracle IoU50 reaches `429/549`, while the score-selected F0 box reaches only `313/549`. The saved raw error categories are `{'good_raw_localization': 429, 'no_raw_candidate_inside_polygon': 3, 'low_iou_or_shape': 111, 'center_offset': 6}`.
- `117` Validation GT have a Polygon/center-hit style success while still missing oracle IoU50; these are boundary/shape/localization-quality cases, not pure feature absence.
- The previous stage summary reports Raw Polygon Hit `443/549` and final Candidate Manifest Coverage `371/549`; the paired GT flag in this report is `86/549` because the two saved fields use different matching stages. Their difference must not be assigned wholesale to NMS or Top-k.

## 2. Regression error decomposition

| Evidence category | Validation count | Interpretation |
|---|---:|---|
| Good raw localization | 429 | At least one raw candidate has acceptable localization under the previous rule. |
| Low IoU / shape or mixed | 111 | Main unresolved regression group; exact area/aspect subtype is not recoverable from saved raw boxes. |
| Center offset | 6 | Explicitly identified by the previous center-distance rule. |
| No raw candidate inside polygon | 3 | Small residual support/candidate-generation group. |
| Center hit but IoU50 fail | 117 | A center/nearby hit is not equivalent to a usable box. |

- Persisted F0-selected width/height ratios and center distances are retained in `per_gt_root_cause.csv`; the oracle candidate box coordinates and polygon-overlap list were not persisted, so oracle area ratio, aspect ratio, multi-TLS merge, ROI background fraction, and bag Patch coverage are `UNKNOWN` rather than inferred.
- Therefore the evidence supports “regression quality / shape or localization is the largest model-side bottleneck”, but does not prove whether the 111 low-IoU cases are predominantly too-large, too-small, aspect-ratio mismatch, or adjacent-TLS merging.

## 3. Stratified difficulty

- Secondary has higher raw IoU50 rate than Primary in the saved strata; this is not evidence that class identity is intrinsically easier because class and size/support distributions differ.
- The relative-to-patch size strata are underpowered for the smallest group: Validation small group n=`2`, medium n=`151`, large n=`396`. The small group is descriptive only; no strong small-TLS claim is made.
- Medium/large and class×size tables for the 549 Validation GT, support rates, head responses, and error-type counts are in `stratified_error_analysis.csv`.

## 4. Train/Validation generalization

- Train is the same 10-W​​SI representative subset used in the previous Head Diagnosis, not the complete training split. The comparison is valid for this diagnostic subset only.
- Classification remains strong on both subsets, with a Train→Val AUPRC drop; centerness MAE/correlation also worsen modestly. This supports a calibration/generalization component but not a catastrophic classification failure.
- The saved comparison is in `train_val_generalization_comparison.csv`; no Test result is used.

## 5. Evidence-based conclusion

1. Primary bottleneck: FCOS localization/box quality and the gap between raw candidate availability and score-selected usable boxes.
2. Secondary bottleneck: Validation calibration/generalization of classification and centerness, but neither head is individually failed.
3. Spatial support is not the dominant explanation for the majority of GT under the saved support fields; support failures are reported explicitly and may overlap with other flags.
4. Existing 20× Feature, Projection, and Scatter Mean remain worth keeping. This round provides no evidence that they must be replaced.
5. Post-processing loss is real for the raw-hit/final-uncovered subset, but post-processing is frozen in this round and should not be mixed into the regression root-cause claim.

## 6. Unknowns kept explicit

- Support-audit join coverage: `257/706` GT. Missing support joins: `449`.
- Oracle predicted-box area ratio, aspect ratio, multiple-TLS overlap, expanded MIL ROI background, and actual Bag Patch coverage are UNKNOWN because their raw box geometry was not saved in the existing cache.
