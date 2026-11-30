# Final Candidate Pool + ABMIL Optimization

## Frozen upstream

All formal downstream results use `route_a_candidate_finalization_20261130_v7`: Joint FCOS Epoch 4, native internal score 0.0, internal NMS IoU 0.60, external score 0.20, Top100, bag expansion 0.5. Validation contains 1,964 candidates for 57 WSI and 549 GT; upstream one-to-one recall is 89.44%, with 25.84 FP/WSI. No RPN, Hybrid, FCOS retraining, Feature extraction, or Test data was used.

The old Route B Top100 cache was reused only after an exact Val audit: all 57 slides, 1,964 boxes, native scores, ranks, and bag indices matched the frozen manifest.

## Candidate-pool audit

Train uses 5,012 selected training records: 4,753 real final-pool candidates and 259 GT-assisted positives with an explicit missing-score flag. Hard/easy strata were defined from Train score quartiles. Val contains 779 reliable positive candidates, 906 reliable background candidates, and 279 duplicate/ROI-overlap candidates excluded from ordinary candidate classification metrics rather than mislabeled as background.

## Candidate-level results

| Model | Macro-F1 | Background Recall | Conditional P/S accuracy |
|---|---:|---:|---:|
| M0 frozen Stage2 | 0.568 | 0.360 | 0.807 |
| M1 final-pool ABMIL | 0.599 | 0.552 | 0.688 |
| M2 train-only score fusion | 0.599 | 0.552 | 0.688 |
| M3 confidence-aware ABMIL | **0.621** | 0.509 | 0.760 |
| M4 Core+Context | 0.612 | 0.549 | 0.716 |

At fixed TLS retention, M2 has the best Background Recall at 85% TLS retention (51.99%); M3 is best at 90% (44.48%); M2 and M3 tie at 95% (33.89%). M0 is lower at all three operating points. Thus final-pool adaptation is clearly useful, while confidence-aware modeling adds the strongest candidate-level discrimination.

## True system-level results

These rows are based on independent GT matching, not candidate-level classification alone. The threshold is selected on Validation to maximize system F1.

| Model | Recall | Precision | F1 | FP/WSI | Total Count MAE |
|---|---:|---:|---:|---:|---:|
| M0 | 0.628 | 0.289 | 0.396 | 14.91 | 11.82 |
| M1 | 0.566 | 0.313 | 0.403 | 11.98 | 9.56 |
| M2 | **0.501** | **0.456** | **0.477** | **5.75** | **5.37** |
| M3 | 0.570 | 0.316 | 0.407 | 11.86 | 9.82 |
| M4 | 0.561 | 0.334 | 0.419 | 10.75 | 8.28 |

The system Pareto trade-off is the important result: M2 gives the cleanest final system and best count accuracy, while M3 retains more TLS than M2 at a substantially higher FP cost. None of M0–M4 reaches the desired approximately 85% final independent-GT recall after ABMIL filtering; the upstream 89.44% candidate recall is therefore not preserved by the current downstream classifier.

## Conclusions and recommendation

1. The final candidate pool and hard-example adaptation improve Background/TLS separation over frozen Stage2; this is a real downstream gain, not an artifact of the old raw Top100 pool.
2. Detection confidence is useful. M3 improves candidate Macro-F1 to 0.621 and is the best confidence-aware model, but M2 is better when the objective is precision, FP/WSI, and counting.
3. Core+Context is promising at candidate level and improves count error relative to M1, but it does not beat M3 in discrimination or M2 in final precision/counting. It should not replace M2 as the first frozen deployment choice.
4. M5 cascade was not launched: M2 and M3 already provide the two relevant confidence uses, and a separate cascade would require another validation-only routing experiment without evidence that it would recover the missing recall.
5. Recommended frozen downstream pair for the next integrated evaluation: keep M3 as the high-recall candidate-scoring option and retain M2 as the precision/counting operating point. Do not claim the overall 85% recall target is achieved yet; the next experiment should focus on recovering ABMIL-rejected true TLS, especially low-confidence positives, rather than changing FCOS.

## Reproducibility

Outputs are in `final_abmil_optimization_20261130`, with M1/M3/M4 checkpoints, candidate distribution, hard-example analysis, fixed-recall table, true system trade-off, per-GT retention, WSI count metrics, provenance, and the final manifest. Test was not used.
