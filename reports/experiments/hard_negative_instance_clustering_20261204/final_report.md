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

## Spatial post-processing ablation

The same frozen WP50 predictions were also evaluated with Bag-aware clustering. It improves precision, F1 and counting error, but does not preserve the recall-first objective:

| Frozen predictions / method | Recall | Precision | F1 | FP/WSI | Count MAE |
|---|---:|---:|---:|---:|---:|
| WP50 + hard NMS (baseline) | 0.7104 | 0.4519 | 0.5524 | 8.30 | 6.91 |
| WP50 + Bag-aware clustering | 0.6120 | 0.5724 | 0.5915 | 4.40 | 3.44 |
| Hard Negative + Bag-aware clustering | 0.5519 | 0.5941 | 0.5722 | 3.63 | 3.35 |

WP50 + Bag-aware clustering is therefore retained as an optional precision/counting-oriented analysis point, not adopted as the recall-first mainline. No further threshold or clustering search was started.

## Additional evidence

- Train-only hard-negative pool and quarantine completed; see `hard_negative_summary.json` (2613 eligible rows; 0 quarantined).
- Pair-affinity model was fit on Train WSI only; complete-link clustering and unit tests: `PASS`.
- FCOS, H-Optimus features, candidate manifests and historical checkpoints were frozen.
- Validation FP/FN were not used for training; Test was not read.
- Only Seed 42 completed for the new arms; no claim of multi-seed stability is made, and no additional training was started after the screening decision.
- Polygon-IoU matching and polygon-based AP were not computed in this stopped screening run; Center, Box-IoU and Box AP are available in `final_comparison.csv`.

## Recommendation

Do not promote Hard Negative mining to the main pipeline on the current 57-WSI validation set. Keep WP50 hard-NMS as the recall-first mainline. Preserve Bag-aware clustering as an optional precision/counting-oriented workpoint only if a later project decision accepts the recall loss; revisit both directions after additional WSI are annotated.

## Artifacts

- `final_comparison.csv`, `matching_metrics.csv`, `per_wsi_metrics.csv`, `clustering_predictions.csv`
- `offline_screening_summary.json`, `seed_summary.csv`
- `hard_negative_manifest.csv`, `pair_affinity_model.json`, `unit_test_results.json`
