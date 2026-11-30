# TLS Binary ABMIL Error Forensics and Spatial Deduplication

- Frozen Validation: 57 WSI / 1,964 candidates / 549 GT; Binary threshold `0.37`.
- No model training, Feature extraction, FCOS modification, or Test data.
- Deduplication was applied after the frozen Binary score threshold; GT was used only for evaluation.

## FP diagnosis
- Accepted candidates: 1102; FP: 714.
- Category definitions are mutually exclusive in `fp_category_summary.csv`; nearest-GT and overlap evidence remain in `fp_forensics.csv`.

## FN diagnosis
- FN: 161. Categories distinguish no nearby frozen proposal, insufficient polygon support, and Binary rejection.

## Deduplication result
The comparison table uses the same accepted score set and the same center-distance matching rule for every method. Box NMS and center clustering select representatives by Binary TLS probability only.

## Visualization limitation
The frozen inputs contain coordinates and XML polygons but no raw WSI image in this worktree. PNGs are therefore coordinate overlays, not tissue-image overlays.

See `deduplication_threshold_comparison.csv`, `fp_category_summary.csv`, `fn_category_summary.csv`, and `worst_wsi_summary.csv` for the quantitative decision evidence.
