# Final Dataset Readiness Audit — Region-Augmented Gated ABMIL

## Decision: **PASS WITH WARNINGS**

- PASS: 6; WARN: 3; FAIL: 0.
- Scope: Train only, Split V2; no Validation/Test labels or Feature extraction; no optimizer.step and no checkpoint saved.

## Reproduced manifest statistics

- Total rows=6769; training-use rows=5864; positives=2932; backgrounds=2932.
- Training Real FCOS=1474; GT-derived=1458; Uncertain=178.
- Unique GT=2048; GT without Real FCOS=259; Hard Negative=733; Random Background=2199.
- Primary=2066; Secondary=866; Background=2932.

## Check results

- **PASS** `manifest_statistics` — {"expected": {"total": 6769, "training": 5864, "pos": 2932, "bg": 2932, "real": 1474, "derived": 1458, "uncertain": 178, "gt": 2048, "no_real": 259, "hard": 733, "random": 2199}, "actual": {"total": 6769, "training": 5864, "pos": 2932, "bg": 2932, "real": 1474, "derived": 1458, "uncertain": 178, "gt": 2048, "no_real": 259, "hard": 733, "random": 2199}}
- **PASS** `feature_coordinate_integrity` — WSI=195, feature_errors=0, coord_errors=0, invalid_used_indices=0
- **PASS** `bag_label_integrity` — empty=0, bag_size_mismatch=0, label_source_mismatch=0, max_positive_per_gt=2, uncertain_in_train=0
- **PASS** `gt_derived_quality_gate` — accepted_failures=0, min_count=3, min_ratio=0.090909
- **PASS** `split_isolation` — split_error=, train_wsi=195, manifest_outside_train=0, slide_overlap=0, case_overlap=0
- **PASS** `gated_abmil_smoke` — {"status": "PASS", "loader_interface": "record_based_load_bag_requires_feature_path_coords_path", "forward_shape": "[6, 3]", "loss": 0.4900146424770355, "loss_finite": true, "backward_ok": true, "gradient_nan_inf_count": 0, "parameter_changed": false, "error": ""}
- **WARN** `small_tls_coverage` — unique_gt_small=19, gt_derived_small_training=0
- **WARN** `patch_reuse` — positive_shared_ratio_median=0.9333, background_with_gt_polygon_support=319
- **WARN** `loader_interface` — Current ABMIL code is record-based and requires feature_path/coords_path; new CSV stores slide_id and bag_indices. Audit restored paths from frozen Train raw cache; smoke check used the actual model/forward_ragged path.

## Bag grain and exclusions

- Each unique GT has at most two positive proposal rows; maximum training contributions per GT=2; GT contribution distribution={0: 481, 1: 202, 2: 1365}.
- Excluded manifest rows=905; Uncertain excluded from ordinary supervision=178; Uncertain rows entering training=0; cross-class ambiguity across all rows=497.
- GT-derived quality failures among training-use rows=0; applied threshold count>=3, ratio>=0.090909.
- Background rows with any target/other GT polygon patch support=319; this is a geometric contamination warning, not a histological purity claim.

## Diversity and limitations

- Unique GT size/class distribution={('Primary', 'Large'): 1007, ('Primary', 'Medium'): 529, ('Primary', 'Small'): 19, ('Secondary', 'Large'): 465, ('Secondary', 'Medium'): 28}.
- There are 19 unique Small GTs, but all 19 GT-derived Small proposals fail the current Train p10 support gate; GT-derived Small training count is 0. The smoke test therefore cannot establish Small-TLS performance.
- Shared Patch Ratio is audited but not changed; high reuse reflects overlapping Bags and context, not duplicate unique GT labels.
- Primary/Secondary balance must be read at both grains: unique-GT counts preserve the natural distribution, while two-proposal retention changes Bag-level counts.

## Gated ABMIL smoke check

- The actual current loader is the record-based `load_bag` path used by the existing optimization script; it requires `feature_path` and `coords_path` in each record.
- The new Manifest stores `slide_id` and `bag_indices`, so the audit restored frozen paths from the Train raw cache without modifying the Manifest.
- Smoke result: PASS; logits shape=[6, 3]; finite loss=True; backward=True; gradient NaN/Inf=0; parameter changed=False.

## Most important findings

1. Manifest counts independently reproduce the expected 6769 total / 5864 training-use rows and preserve the unique-GT grain.
2. All 195 Train WSI Feature/Coordinates checks completed; invalid used indices=0, NaN/Inf or read errors=0.
3. Actual Gated ABMIL forward/loss/backward smoke check status=PASS; optimizer.step was not called and parameter_changed=False.
4. Small TLS coverage is absent under the current size-bin definition; this limits conclusions for Small TLS but does not invalidate the Large/Medium smoke test.
5. Patch reuse remains intentionally visible and high; the audit does not alter Bags or attempt deduplication.
6. The current loader has no direct CSV-manifest Dataset interface; the frozen raw-cache path adapter is required for training integration.

## Recommendation

**PASS WITH WARNINGS**. The dataset is safe to enter a Gated ABMIL Smoke Test under the current frozen Train-only setup. The first smoke-test readout must separately report Medium/Large results, treat Small TLS as uncovered, and preserve the current geometric-contamination and Patch-reuse warnings.

Outputs: `final_readiness_audit_20261130.json`, `feature_coordinate_integrity.csv`, `excluded_samples_breakdown.csv`, `bag_diversity_audit.csv`.
