# DeepTLS Research Questions and Evidence

## 1. Are XML/WSI annotations complete?

BLOCKED / UNVERIFIED: the audit records empty XML files but does not establish them as verified negatives; expert confirmation is required.

## 2. Is the split and leakage control auditable?

Split V2 is used; Test remains excluded from all pilot selection and threshold calibration.

## 3. Which tile scale is best?

Evidence is in `tile_scale_ablation.csv`; current pilot winner: `NOT_SELECTED`.

## 4. Which sampling policy is best?

Evidence is in `sampling_ablation_results.csv`; no policy is promoted without a completed Val summary.

## 5. Which augmentation policy is best?

Evidence is in `augmentation_ablation_results.csv`; geometric and mild color policies are recorded separately.

## 6. Does hard-example mining improve recall?

Train-only diagnosis is the source for Hard-example weights; the result is accepted only if its Val summary exists.

## 7. Where do missed TLS instances fail?

The per-instance diagnosis separates anchor/RPN capacity, RoI proposal, regression, score/classification, and mask failure modes.

## 8. Is the score threshold selected without Test?

`Val max F1 threshold=0.3 from `score_threshold_analysis.csv`; Test untouched`; any final threshold must come from the selected configuration's Val sweep.

## 9. Is FROC available?

Only rows produced by `compute_wsi_froc.py` are quantitative; until then it remains pending. WSI completeness still limits interpretation.

## 10. Is full WSI inference independent of annotations?

The grid inference path does not read annotation coordinates and records tissue filtering, global coordinates, and deduplication.

## 11. Does global deduplication alter counts?

The WSI JSON records detections before/after deduplication and suppressed count for every WSI.

## 12. Is the final configuration reproducible across seeds?

`multi_seed_summary.json` currently reports `NOT_RUN` with `0` seed summaries.

## 13. Is the final Test/WSI claim definitive?

No until annotation completeness is confirmed; otherwise the report must retain PROVISIONAL/BLOCKED labels.
