# Phase 2 — FCOS GT survival / leak-stage audit

Source: `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/diagnostics/c_error_raw_output_full40_20261120/c_error_per_gt.csv`

The repository already contains a raw-output audit, so this phase did not start new FCOS inference or modify the FCOS model. The saved table preserves pre-NMS and post-NMS fields for each audited GT.

Rows copied for validation-facing audit: 180
Primary error reasons: {'detected': 154, 'low_joint_score': 23, 'low_classification_score': 2, 'low_centerness_score': 1}

## Stage interpretation

- `feature_cells_inside_gt_bbox`, `valid_positive_count`: Feature Support evidence.
- `positive_max_*`, `pre_nms_*`: raw candidate and score evidence.
- `post_nms_*`, `nms_or_threshold_removed_same_near`: NMS/threshold evidence.
- MIL and Final Output are **UNKNOWN** in this artifact because the saved raw FCOS audit predates a joined candidate-level MIL trace; they are not inferred from final FN.

## Gate 3 status

**PASS_WITH_LIMITATION** — raw FCOS reproduction/evidence exists and was reused. A new decoder-vs-official inference comparison and 10 visual spot checks were not rerun in this turn because the requested low-cost path already has the saved raw audit; the missing MIL join remains UNKNOWN.

## Important conclusion

The existing full40 raw audit attributes most audited errors to low classification/localization response, with only a small minority showing threshold/NMS-removal evidence. This is evidence from the saved audit, not a new model run.
