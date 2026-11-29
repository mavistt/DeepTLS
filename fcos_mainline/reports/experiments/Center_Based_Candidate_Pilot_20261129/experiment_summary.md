# Center-based Candidate Generation Pilot — Final Summary

## Decision

- Center-based generation is useful as a low-FP diagnostic candidate source, but it does **not** replace FCOS Regression for the current 20× system under the fixed candidate budget.
- Epoch 6 has a real raw geometry gain over E11, but the gain is mostly IoU/shape quality rather than additional independent TLS center discovery.
- Keep E11 as the original FCOS baseline and keep Epoch 6 as an analysis checkpoint only. Do not promote Center-based candidates or launch another training experiment from this pilot alone.

## Fixed evaluation boundary

- Split V2 Validation only: 57 WSI and 549 GT; Test was not used.
- A/B use the historical E11 FCOS implementation with score threshold sweep, Top-k=1000, NMS IoU=0.60 and cap=100.
- C uses only E11 valid Feature Grid cells, `sqrt(P_cls × P_ctr)`, a 3×3 local-max rule, deterministic plateau handling, one fixed Train-derived dedup distance, and one fixed Train-derived Level-0 ROI size.
- Stage 2 Gated ABMIL is frozen; no Feature extraction, FCOS training, or ABMIL training was performed.

## A/B/C at the primary response threshold 0.20

| Method | Center Recall | Precision | F1 | FP/WSI | Candidate/WSI | Duplicates | Merge ROIs |
|---|---:|---:|---:|---:|---:|---:|---:|
| A — E11 FCOS | 0.8506 | 0.2446 | 0.3800 | 25.30 | 33.49 | 205 | 171 |
| B — Epoch 6 FCOS | 0.8470 | 0.2612 | 0.3993 | 23.07 | 31.23 | 177 | 155 |
| C — E11 Center | 0.7923 | 0.3554 | 0.4907 | 13.84 | 21.47 | 0 | 55 |

| Method | Medium Center Recall | Medium IoU50 TP |
|---|---:|---:|
| A — E11 FCOS | 0.7815 | 43 |
| B — Epoch 6 FCOS | 0.7682 | 57 |
| C — E11 Center | 0.7351 | 5 |

Interpretation: C reduces candidates from 33.49/WSI to 21.47/WSI and FP from 25.30/WSI to 13.84/WSI, but Center Recall falls from 0.8506/0.8470 to 0.7923. The reduction in duplicates is real, while 55 Center ROIs still overlap more than one GT and therefore remain a merge risk.

## Raw oracle: geometry versus independent center discovery

| Checkpoint | Raw Center Hit | Raw IoU50 | Raw IoU75 | Mean Best IoU |
|---|---:|---:|---:|---:|
| E11 | 1.0000 | 0.7905 | 0.3115 | 0.6441 |
| Epoch6 | 1.0000 | 0.8652 | 0.3588 | 0.6782 |

The raw Center Hit is an intentionally permissive diagnostic using all decoded cells and the existing 2×patch tolerance; it is not deployment recall. The useful signal is that Epoch 6 raises raw IoU50 from 0.7905 to 0.8652 and mean best IoU from 0.6441 to 0.6782, while both checkpoints remain at raw Center Hit 1.0. This supports “Regression geometry improved” more strongly than “new TLS centers were found.”

## Frozen ABMIL system check

| Method | ABMIL fg threshold | Precision | Recall | F1 | Total Count MAE |
|---|---:|---:|---:|---:|---:|
| A — E11 FCOS | 0.50 | 0.2824 | 0.6940 | 0.4015 | 14.3509 |
| B — Epoch 6 FCOS | 0.50 | 0.2998 | 0.7067 | 0.4211 | 13.4912 |
| C — E11 Center | 0.50 | 0.4245 | 0.6248 | 0.5055 | 5.8772 |

C produces cleaner and more count-stable Bags with the frozen ABMIL (F1 0.5055, Total Count MAE 5.8772), but its Recall is lower (0.6248). This is a precision/counting benefit, not evidence that C solves the missing-TLS problem. The CSV also includes the small legacy FCOS×MIL joint-score check; its ranking remains broadly compatible but does not reverse the candidate-recall conclusion.

## Answers to the five requested questions

1. **Can current 20× Features support reliable TLS center localization?** Yes, conditionally: raw grid responses contain a nearby high-response location for the permissive diagnostic criterion, but the fixed local-max/dedup candidate set reaches only 0.7923 Center Recall at 13.84 FP/WSI. Reliable enough for a diagnostic/precision-oriented proposal source, not yet reliable enough to replace Regression.
2. **Is Regression limiting actual detection?** It limits box geometry and ROI quality: Epoch 6 improves raw IoU50 substantially. However, it is not the only bottleneck, because Center-based removal of Regression lowers candidate Center Recall.
3. **Does reducing Regression dependence help?** It helps precision, duplicates, FP/WSI and frozen-ABMIL count stability, but not independent TLS Recall. Therefore it is not a direct replacement.
4. **Does Epoch 6 have a useful retained gain?** Yes for localization geometry and IoU, especially Medium IoU50 TP (57 versus 43 at threshold 0.20), but not for Center Recall (0.8470 versus 0.8506). Retain it for geometry analysis, not as a promoted deployment checkpoint.
5. **Most worthwhile next experiment?** A single low-cost hybrid candidate experiment: keep Epoch 6 Regression boxes, but add only Center peaks that are not covered by the fixed FCOS candidate pool, then evaluate at one predeclared equal-FP/WSI operating point with frozen ABMIL. This directly tests whether Center responses recover complementary TLS without paying the full duplicate/merge cost.

## Evidence limits

- The Center Hit tolerance is inherited from the prior diagnostic convention and is deliberately looser than IoU50/IoU75.
- C ROI size and dedup distance are one Train-derived configuration, not a search result; no Validation GT was used to generate centers.
- The frozen ABMIL comparison tests downstream compatibility, not a re-optimized final fusion threshold.

## Visualizations

- `center_success_PA2116058_19_20__gt3.png`
- `center_merge_2020361-19-20_gt0.png`
