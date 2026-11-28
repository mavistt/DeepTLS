# Single-class TLS per-instance error diagnosis

- Status: **PASS_WITH_LIMITATION**
- Checkpoint: `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/stage1_checkpoints/stage1_natural_epoch_baseline_s1024_i512_best.pt`
- Val tiles / GT instances: `2047` / `2087`
- Box Recall@0.5: `0.9363`; Mask Recall@0.5: `0.5779`

## Non-exclusive failure flags

```json
{
  "rpn_actual_top20_failure": 66,
  "rpn_capacity_failure_at1000": 6,
  "roi_input_failure": 58,
  "roi_regression_failure": 31,
  "classification_or_score_failure": 55,
  "mask_only_failure": 778
}
```

These are stage-associated observations, not mutually exclusive causal labels.

## Artifacts

- Per-instance CSV: `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/train_per_instance_error_diagnosis.csv`
- RPN recall: `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/single_tls_rpn_proposal_recall.json`
- Visuals: `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/single_tls_diagnostics`

Formal WSI-level interpretation remains limited by annotation completeness.
