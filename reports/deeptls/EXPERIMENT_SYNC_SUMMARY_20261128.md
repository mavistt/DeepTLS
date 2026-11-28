# DeepTLS Experiment Sync Summary

Date: 2026-11-28  
Branch: `reproduction/phase1-manifest`

## Scope

This sync records the DeepTLS systematic experiments and the current evidence. Large model checkpoints, raw WSI/H5/feature data, caches, and per-WSI grid prediction directories are intentionally excluded from GitHub. Their locations and metadata remain referenced by the checkpoint index and reports.

## Main findings so far

- The WSI-balanced candidate had the best previously observed validation tile Box Recall (approximately 0.941).
- Size-aware was the more balanced tile-level comparator (validation F1 approximately 0.903).
- The 4096-to-1024 pilot was stopped early and is recorded as incomplete; its observed Box Recall was approximately 0.769 and F1 approximately 0.406. It must not be treated as a fully trained scale conclusion.
- The current full-WSI deployment check uses 1024 tiles, stride 768, score threshold 0.01, and global deduplication IoU 0.5.

## Provisional WSI-level gate

Five completed validation WSI outputs were evaluated provisionally. Annotation completeness is still `UNVERIFIED`, so these numbers are diagnostic rather than final paper metrics.

- XML GT count: 51
- Predictions after global deduplication: 373,129
- Box TP at IoU 0.5: 6
- Provisional recall: 11.8%
- Provisional precision: 0.0016%
- Provisional FP/WSI: 74,624.6
- FROC: not valid/generated because the evaluation is blocked by annotation completeness

The result shows that score threshold 0.01 is not an acceptable WSI operating point: full-WSI inference produces a large low-confidence candidate burden and the tile-level recall does not translate into reliable WSI-level detection. It does not, by itself, prove that the Mask R-CNN architecture cannot detect TLS, because the XML annotation completeness and score calibration remain unresolved.

## Current interpretation

The main risks are:

1. Tile-level recall is not a sufficient proxy for WSI instance-level recall.
2. The current WSI score threshold is too permissive or poorly calibrated.
3. IoU-based global deduplication alone does not remove the low-confidence candidate explosion.
4. XML annotation completeness is not verified, so unannotated TLS must not be counted as ordinary false positives and final Recall/FROC remain provisional.

The final model must not be selected or reported from the provisional subset alone. A threshold sweep and annotation-completeness resolution are required before final Test claims.

## Included evidence

- Tile-scale, sampling, augmentation, threshold, error-diagnosis and multi-seed result tables.
- Stage summaries and early-stop/precondition reports.
- Candidate stability summaries, checkpoint index, model card and training report.
- `provisional_subset_wsi_evaluation.csv` for the current five-WSI diagnostic gate.
- The vectorized global NMS/deduplication implementation in `scripts/deeptls/infer_wsi_grid.py`.

## Explicit exclusions

- Checkpoint binaries (`*.pt`), caches, raw WSI/H5/feature files.
- Full per-WSI prediction JSON directories and runtime-only PID/log artifacts.
- Test data and Test-derived model-selection artifacts.

## Status

The repository contains a reproducible record of the experiments completed so far, but the end-to-end optimization is not marked complete. Final independent Test evaluation and final model selection remain pending.
