# TLS GT → Candidate → Patch → MIL End-to-End Failure Audit

## Scope and frozen inputs

- Validation only: **57 WSI / 549 GT / 1964 frozen real FCOS candidates**.
- Detector: Joint FCOS E4; B6 and WP50 are frozen inference outputs. Test was not read.
- Official WP50 workpoint: mean of three seeds, threshold **0.37**, Box NMS IoU **0.5**; final candidates **863**, TP **390**, FP **473**, FN **159**.
- All geometric labels below are diagnostic proxies, not pathologist-confirmed histological labels.

## Direct answer

The audit separates three losses that were previously mixed together: (1) the FCOS candidate interface has no usable center-near proposal for the GT; (2) a candidate exists but its Bag/Polygon footprint is weak or ambiguous; and (3) an adequately supported Bag is rejected by the frozen MIL. A fourth, smaller loss occurs when an accepted candidate is removed by NMS or loses the one-to-one match.

The exact stage counts at the WP50 operating point are:

| stage | GT count | interpretation |
|---|---:|---|
| proposal miss | 54 | no candidate within the official 2×patch center radius |
| binary rejection | 95 | a near candidate exists but every near WP50 score is below 0.37 |
| dedup/matching loss | 10 | an accepted near candidate exists but final NMS/greedy matching does not assign this GT |
| final TP | 390 | reproduced by the frozen WP50 workpoint |

The binary-rejection count is the reproducibility bucket requested by the prior analysis. Within it, the report additionally marks whether the best candidate passes the historical geometric support proxy; support failure is not treated as proof that MIL is wrong.

## FN geometric decomposition

| category | count | meaning |
|---|---:|---|
| C_adequate_geometry_but_mil_rejects | 77 | diagnostic geometric interpretation only |
| B_candidate_exists_insufficient_spatial_or_polygon_support | 37 | diagnostic geometric interpretation only |
| A_no_usable_fcos_candidate | 35 | diagnostic geometric interpretation only |
| D_mil_accepts_but_nms_or_matching_removes | 10 | diagnostic geometric interpretation only |

## FP geometric decomposition

| category | count | meaning |
|---|---:|---|
| A_no_nearby_annotated_gt | 247 | unmatched candidate; not a confirmed biological negative |
| D_multi_gt_or_spatial_ambiguity | 103 | unmatched candidate; not a confirmed biological negative |
| C_roi_or_bag_overlaps_gt_without_center_match | 89 | unmatched candidate; not a confirmed biological negative |
| B_duplicate_or_nearby_already_matched_gt | 34 | unmatched candidate; not a confirmed biological negative |

## Key evidence

- The historical Strong-support FN cohort contains **73** GTs; **60** remain current FN rows at the WP50 workpoint. The cohort is retained explicitly, not relabeled as Weak Positive.
- **83** current FN GTs have at least one near candidate satisfying the historical center-count/support proxy; these are the cleanest candidates for a MIL/instance-supervision follow-up, but the proxy still does not prove tissue purity.
- Candidate-level audit rows: **1964**; GT summaries: **549**; relation-level rows are in `gt_candidate_relations.csv` and `patch_support_audit.csv`.
- Bag support uses H5 upper-left coordinates and physical patch rectangles. Union coverage is used, so overlapping patches cannot inflate coverage by simple summation.

## FCOS inference-only sensitivity

The frozen E4 model was rerun on cached Validation features only. These settings are exploratory and were not promoted:

| setting | threshold | top-k | cap | center recall | IoU50 recall | IoU75 recall | candidates/WSI | newly recovered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| external_threshold_0.10 | 0.10 | 1000 | 100 | 0.9199 | 0.6831 | 0.1658 | 96.54 | 14 |
| external_threshold_0.15 | 0.15 | 1000 | 100 | 0.9107 | 0.6685 | 0.1603 | 55.81 | 9 |
| official_threshold_0.20 | 0.20 | 1000 | 100 | 0.8944 | 0.6393 | 0.1512 | 34.46 | 0 |
| cap_100 | 0.20 | 1000 | 100 | 0.8944 | 0.6393 | 0.1512 | 34.46 | 0 |
| cap_150 | 0.20 | 1000 | 150 | 0.8980 | 0.6430 | 0.1530 | 34.95 | 2 |
| cap_200 | 0.20 | 1000 | 200 | 0.8980 | 0.6430 | 0.1530 | 34.95 | 2 |
| topk_1000 | 0.20 | 1000 | 100 | 0.8944 | 0.6393 | 0.1512 | 34.46 | 0 |
| topk_2000 | 0.20 | 2000 | 100 | 0.8944 | 0.6393 | 0.1512 | 34.46 | 0 |

## Pathology review package

- Review manifest: `pathology_review_manifest.csv`; coordinate panels are under `pathology_review_panels/`.
- Original WSI pixel files found for Validation IDs: **29**. Panels use genuine WSI crops where the corresponding SVS is available; otherwise they use Level-0 coordinates, GT polygons, FCOS boxes, Bag patches and candidate status. No tissue pixels are fabricated.
- The review sheet includes True TLS / Non-TLS / Uncertain / Incomplete annotation / coverage adequate / coverage insufficient / histological mimic fields.

## Evidence boundaries and next experiment

Verified: the counts, frozen prediction alignment, NMS/matching states, candidate geometry, Bag patch indices, and union-based Polygon support. Not verified: histological truth of unmatched predictions, whether a Bag contains visually diagnostic TLS morphology, or whether a low MIL score is caused by feature semantics versus label noise.

The single most informative next experiment is a Train-only matched comparison using instance-level auxiliary supervision on the same frozen WP50 candidate Bags: retain Bag-level TLS loss, add soft/ignored Patch labels from Polygon footprint support, and control the update budget against WP50. Do not use Validation FN/FP labels for training until the pathology review resolves their status. The audit does not start that training.

## Files

- `gt_summary.csv`, `gt_candidate_relations.csv`
- `candidate_prediction_audit.csv`, `patch_support_audit.csv`
- `fn_audit.csv`, `fp_audit.csv`, `failure_category_summary.csv`
- `pathology_review_manifest.csv`, `pathology_review_panels/`
- `fcos_inference_sensitivity.csv`, `fcos_sensitivity_gt_recovery.csv`
- `provenance.json`, `audit_report.md`
