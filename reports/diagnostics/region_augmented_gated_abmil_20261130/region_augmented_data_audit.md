# Region-Augmented Gated ABMIL 数据构造审计

## Frozen conditions

- Train only, Split V2: 195 WSI; Validation/Test not used for construction.
- FCOS E4, H-Optimus Feature and current M1 checkpoint are frozen; no model training and no Feature extraction.
- Unique GT is the sampling unit. Each GT contributes at most one real FCOS proposal and one GT-derived proposal.

## Construction result

- Manifest rows: 6769; ordinary training rows: 5864; ordinary positive Bags: 2932; Background Bags: 2932.
- Real FCOS positive rows: 1474; GT-derived rows: 1458.
- GT without a real FCOS positive proposal: 259; these receive GT-derived rescue when quality passes.
- Uncertain rows are retained for audit but excluded from ordinary three-class supervision: 178.

## Quality gates

Train real-FCOS support reference: n=3060, target Polygon patch count p10=3.00, target Polygon ratio p10=0.0909. Applied minimums: count >= 3, ratio >= 0.0909.

Cross-class ambiguity is marked Uncertain only when another class has patch support at least as large as the target. BBox intersection alone is not used to delete a sample. All polygon/BBox support values are geometric proxies, not histological purity.

## Diversity and error coverage

GT-derived jitter is sampled from real Train FCOS center/size errors, conditioned on size when the size pool has at least 20 examples, then clipped to the configured smoke-test bounds. Real FCOS proposals are selected from quality-passing candidates with the lowest IoU, preserving detector localization error rather than duplicating the highest-overlap boxes.

Shared Patch Ratio is computed over all selected Bags within each WSI. Duplicate patch reuse remains visible in the manifest; it is not silently removed because overlapping context can be part of the detector error distribution.

## Class and background balance

True Train GT counts: Primary=1555, Secondary=493, P:S=3.154. The constructed manifest preserves this natural GT-level ratio; it does not oversample Secondary. Background target was Positive:Background=1.0:1, with requested Hard Negative target 25%; actual counts are in `region_augmented_class_distribution.csv`.

M1 baseline train manifest: rows=5012, Primary=1965, Secondary=733, Background=2314. The new ordinary set changes these to Primary=2066, Secondary=866, Background=2932; the increase is driven by unique-GT derived proposals and explicit 1:1 background balancing, not by counting a GT twice as an independent target.

## Checks

- Empty Bag: no selected Bag has zero patch indices.
- Invalid indices: 0.
- Existing Feature rows were read only for selected Bags to check finite values; NaN/Inf count: 0.
- Split leakage: all records are Train and marked PASS.
- GT accounting: each GT has at most two positive proposal rows; multiple Bags are not counted as independent GTs.

## Decision

The dataset is suitable for review as a Gated ABMIL smoke-test input if the reviewer accepts the explicit geometric proxy gate and the empirical jitter clipping. This script does not start training. The next experiment should compare this manifest with the frozen M1 manifest under the same model and validation workpoint, but that comparison is intentionally not run here.
