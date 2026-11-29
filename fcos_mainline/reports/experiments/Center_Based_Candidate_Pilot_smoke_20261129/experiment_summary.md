# Center-based Candidate Generation Pilot — Summary

## Decision

- Compared exactly three validation candidate generators: A=original E11 FCOS regression boxes, B=Epoch 6 FCOS regression boxes, C=E11 classification/centerness response-map centers with fixed spatial deduplication and fixed-size physical Level-0 ROI.
- No model was trained, no Feature was re-extracted, ABMIL remained frozen, and Test was not used.
- Candidate recall is reported separately from frozen ABMIL system metrics; Center-based Oracle/Center Hit is not treated as deployment recall.

## Fixed center configuration

- Joint response: `sqrt(P_cls * P_ctr)`; response threshold for the primary comparison: `0.20`.
- ROI side: `2608.5` Level-0 units; dedup distance: `1956.4` Level-0 units.
- Local maxima use a 3×3 grid neighborhood; ties are deterministically resolved by score then flat cell index; candidates are capped at 100.
- The ROI scale was determined from Train annotations only. MPP was unavailable, so Level-0 coordinates and per-WSI patch-size metadata were used.

## Candidate comparison at threshold 0.20

| Method | Center Recall | Precision | F1 | FP/WSI | Candidate/WSI | Duplicate | Merge ROI |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_E11_FCOS | 0.9091 | 0.2000 | 0.3279 | 20.00 | 25.00 | 5 | 4 |
| B_Epoch6_FCOS | 0.9091 | 0.2041 | 0.3333 | 19.50 | 24.50 | 7 | 4 |
| C_E11_Center | 0.7273 | 0.2222 | 0.3404 | 14.00 | 18.00 | 0 | 1 |

## Medium TLS

| Method | Center Recall | IoU50 TP | FP/WSI |
|---|---:|---:|---:|
| A_E11_FCOS | 0.8000 | 4 | 23.00 |
| B_Epoch6_FCOS | 0.8000 | 4 | 22.50 |
| C_E11_Center | 0.6000 | 0 | 16.50 |

## Raw oracle comparison

The raw oracle uses all decoded grid cells before score threshold, Top-k, NMS, and detection cap. It is diagnostic only.
- E11: Center Hit `1.0000`, IoU50 `0.9091`, IoU75 `0.4545`.
- Epoch6: Center Hit `1.0000`, IoU50 `0.8182`, IoU75 `0.3636`.

## Frozen ABMIL

- Stage 2 Gated ABMIL was loaded from the historical best checkpoint and evaluated once on the A/B/C candidate Bags. The CSV contains both fixed foreground-score and legacy FCOS×MIL joint-score diagnostic points.

- A_E11_FCOS at frozen ABMIL foreground threshold 0.50: overall Precision `0.2963`, Recall `0.7273`, F1 `0.4211`, Total Count MAE `8.0000`.
- B_Epoch6_FCOS at frozen ABMIL foreground threshold 0.50: overall Precision `0.2759`, Recall `0.7273`, F1 `0.4000`, Total Count MAE `9.0000`.
- C_E11_Center at frozen ABMIL foreground threshold 0.50: overall Precision `0.4615`, Recall `0.5455`, F1 `0.5000`, Total Count MAE `1.0000`.

## Interpretation

- A Center-based improvement is meaningful only if it survives the candidate budget, duplicate/merge audit, and frozen ABMIL evaluation.
- If C improves Center Recall but increases FP/WSI, duplicate candidates, merge ROIs, or Count MAE, it is a diagnostic signal rather than a direct replacement for Regression.
- The next experiment should follow the observed bottleneck in the tables; this pilot does not launch it automatically.

## Visualizations

- `center_merge_2020361-19-20_gt0.png`
