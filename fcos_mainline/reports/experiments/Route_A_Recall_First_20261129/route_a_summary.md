# Route A — Recall-first FCOS offline evaluation

- Validation: 57 WSI, 549 GT.
- E11/Epoch6 use saved Raw Head Cache; no Feature re-extraction.
- CenterRescue A/B use one validation forward only when --center-rescue-forward is supplied.

## Best finite operating points

| Method | mode | threshold | budget | Recall | Precision | FP/WSI |
|---|---:|---:|---:|---:|---:|---:|
| E11_FCOS | soft_nms | 0.05 | 100 | 0.8452 | 0.0814 | 91.86 |
| Epoch6_FCOS | soft_nms | 0.05 | 100 | 0.8470 | 0.0816 | 91.84 |

## Interpretation

- Recall values are one-to-one Polygon Center Hit at tolerance 2× patch size; they are candidate-generation metrics, not final ABMIL system recall.
- Raw-cache threshold and budget rows are finite operating points; no Test data or threshold tuning beyond Validation is used.
- A single best row must not be used alone: inspect `candidate_recall_vs_budget.csv` and per-GT complementarity before training.
