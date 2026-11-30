# TLS Binary ABMIL — Error Forensics and Spatial Deduplication

## Scope

This analysis uses the frozen Binary Ensemble predictions at threshold 0.37, the frozen Joint FCOS E4 candidate manifest, the previous candidate/Bags audit, and the Train-independent Validation GT polygons. No model, Feature, FCOS checkpoint, candidate pool, or training dataset was changed. GT was used only to score errors and select the reported worst-case visualizations; it was not used by any deduplication rule.

## 1. Main finding

The current error is mixed, but the largest directly removable component is spatial redundancy/ROI overlap rather than FCOS proposal miss alone.

Among 714 accepted-candidate FP:

| FP type | Count | Share |
|---|---:|---:|
| True-background FP: no nearby GT and no uncertainty/ROI-overlap flag | 278 | 38.9% |
| Duplicate or nearby an already matched GT | 200 | 28.0% |
| Expanded-ROI overlap without center hit | 130 | 18.2% |
| Uncertain/annotation-related | 106 | 14.8% |

The 200 duplicate/nearby cases plus 130 ROI-overlap cases account for 46.2% of FP, but the ROI-overlap group is a geometric proxy rather than proof of duplicate tissue. The 278 true-background FP are the clearest evidence of a Binary ABMIL calibration/training problem that spatial deduplication alone cannot solve.

The FP pattern is concentrated in a small number of WSI. The worst WSI were `PA2019820-09-10` (66 FP), `PA2021531-25-26` (48), `2027278-11-12` (42), `PA2347580,11+12,` (42), and `PA2115061,31+32,` (40). Coordinate overlays are in `visualizations/`; raw WSI pixels were not part of the frozen inputs, so these are polygon/box overlays rather than tissue-image panels.

## 2. FN forensics

The 161 FN decompose as follows:

| FN type | Count | Share |
|---|---:|---:|
| Candidate exists but Binary ABMIL rejects it (`p_tls < 0.37`) | 73 | 45.3% |
| No frozen FCOS candidate within the formal 2×patch matching radius | 54 | 33.5% |
| Candidate exists but target Polygon support is below the Train quality gate | 33 | 20.5% |
| Mixed/accepted-nearby residual | 1 | 0.6% |

Therefore, FCOS proposal miss is important but not dominant: 107/161 FN (66.5%) already have a nearby candidate or usable candidate-support issue. The immediate bottleneck is the Binary acceptance decision, followed by missing/insufficient spatial support.

Relative-size diagnostics are descriptive because MPP is unavailable. Of the FN, 97 were large-relative-to-patch, 63 medium-relative-to-patch, and only 1 small-relative-to-patch. Medium FN were especially support-limited (25/63), while large FN were more often Binary-rejected (55/97) or proposal-missed (34/97). The small group is too sparse for a conclusion.

## 3. Spatial deduplication ablation

All methods start from the same 1,102 candidates accepted at Binary threshold 0.37 and use the same center-distance one-to-one evaluation. Representatives are selected by Binary TLS probability only.

| Method | Candidates | TP | FP | Recall | Precision | F1 | FP/WSI | Total count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 1102 | 388 | 714 | 0.7067 | 0.3521 | 0.4700 | 12.53 | 10.89 |
| Box NMS IoU 0.50 | 830 | 378 | 452 | 0.6885 | 0.4554 | 0.5482 | 7.93 | 6.51 |
| Center cluster 0.5× patch | 1098 | 388 | 710 | 0.7067 | 0.3534 | 0.4712 | 12.46 | 10.86 |
| Center cluster 1.0× patch | 1006 | 386 | 620 | 0.7031 | 0.3837 | 0.4965 | 10.88 | 9.46 |
| Center cluster 1.5× patch | 789 | 360 | 429 | 0.6557 | 0.4563 | 0.5381 | 7.53 | 6.04 |
| Center cluster 2.0× patch | 636 | 322 | 314 | 0.5865 | 0.5063 | 0.5435 | 5.51 | 4.54 |

The best recall-preserving operating point is center clustering at 1.0× patch: recall decreases only 0.36 percentage points, while FP falls by 94 (13.2%), F1 rises from 0.4700 to 0.4965, and total-count MAE falls from 10.89 to 9.46. Box NMS 0.50 gives a larger precision/F1 gain, but loses 1.82 percentage points recall. More aggressive radii improve precision at the cost of clearly merging independent TLS.

Primary/Secondary count MAE in the table uses the frozen Region-Augmented subtype prediction after each dedup rule, not GT class labels. For the original system these are 7.21 and 4.39; for center 1.0× patch they are 6.07 and 4.05.

## 4. Answers and next action

1. **Main bottleneck:** accepted-side FP is split between true-background confusion (38.9%) and spatial/ROI redundancy (46.2% combined proxy). FN are led by Binary rejection (45.3%), then FCOS proposal miss (33.5%). No single stage explains all errors.
2. **Deduplication:** yes, it improves the system. Center 1.0× patch is the safest low-cost default when Recall must be preserved; Box NMS 0.50 is a higher-precision alternative if approximately 2 percentage points of Recall are acceptable.
3. **If true-background FP remains high:** build a Train-only hard-negative refresh from the 278 unambiguous true-background FP, balanced by WSI and separated from uncertain/ROI-overlap candidates. Keep positive GT groups and safe backgrounds unchanged; do not treat uncertain candidates as clean negatives. This targets the measured failure mode rather than adding generic negatives.
4. **If FN are support-limited:** 33 FN require candidate/Bag support analysis first. For these, candidate generation or local spatial sampling should be improved; increasing Binary loss weight alone cannot recover absent Polygon evidence. The 54 FCOS misses likewise require upstream candidate generation or denser spatial support, not only MIL retraining.

## Recommendation

Adopt center-distance clustering at 1.0× patch as the frozen inference ablation baseline, and make the next model experiment a single Train-only hard-negative refresh using the unambiguous true-background FP pool. Keep the original no-dedup result as the primary historical baseline, and do not use Test until the operating point and hard-negative definition are frozen.

Detailed evidence is in `fp_forensics.csv`, `fp_category_summary.csv`, `fn_forensics.csv`, `fn_category_summary.csv`, `deduplication_threshold_comparison.csv`, and `worst_wsi_summary.csv`.
