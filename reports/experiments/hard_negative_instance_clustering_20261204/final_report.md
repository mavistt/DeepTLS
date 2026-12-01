# Hard Negative Mining + Instance-aware Clustering — Seed-42 Screening

## Decision

The experiment was intentionally stopped after Seed 42. Seed 43/44 were not started because the matched Hard Negative arm did not improve the overall fixed-workpoint detection objective over WP50.

## Fixed Validation workpoint (0.37 + Box NMS 0.50)

| Model | Recall | Precision | F1 | FP/WSI | Count MAE |
|---|---:|---:|---:|---:|---:|
| WP50 ensemble | 0.7104 | 0.4519 | 0.5524 | 8.30 | 6.91 |
| Control continuation, Seed 42 | 0.6812 | 0.4395 | 0.5343 | 8.37 | 6.63 |
| Hard Negative, Seed 42 | 0.6430 | 0.4732 | 0.5452 | 6.89 | 5.32 |

Hard Negative reduced FP/WSI and Count MAE at this fixed threshold, but also reduced center recall enough that overall F1 remained below WP50. This is a trade-off signal, not a validated replacement.

## Additional evidence

- Train-only hard-negative pool and quarantine completed; see `hard_negative_summary.json` (2613 eligible rows; 0 quarantined).
- Pair-affinity model was fit on Train WSI only; complete-link clustering and unit tests: `PASS`.
- FCOS, H-Optimus features, candidate manifests and historical checkpoints were frozen.
- Validation FP/FN were not used for training; Test was not read.
- Only Seed 42 completed for the new arms; no claim of multi-seed stability is made, and no additional training was started after the screening decision.
- Polygon-IoU matching and polygon-based AP were not computed in this stopped screening run; Center, Box-IoU and Box AP are available in `final_comparison.csv`.

## Recommendation

Do not promote Hard Negative mining or Bag-aware clustering to the main pipeline on the current 57-WSI validation set. Preserve the artifacts as a screening result and revisit after additional WSI are annotated; if revisited, use the same matched Control/Hard design and evaluate the recall-preserving workpoint before optimizing FP.

## Artifacts

- `final_comparison.csv`, `matching_metrics.csv`, `per_wsi_metrics.csv`, `clustering_predictions.csv`
- `offline_screening_summary.json`, `seed_summary.csv`
- `hard_negative_manifest.csv`, `pair_affinity_model.json`, `unit_test_results.json`
