# Stage 1 E0 — TLS localization error diagnosis

Status: **PASS_WITH_LIMITATION**
Checkpoint: `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/stage1_checkpoints/e0_dual_baseline_s1024_i512.pt`; rebuilt this run: `False`.
Diagnostic set: `16` tiles / `16` GT instances; input `512`.

## Directly observed final metrics

- Class-agnostic Box Recall@0.5: **0.8125**
- Class-aware Box Recall@0.5: **0.8125**
- Mask Recall@0.5: **0.8125**
- Box Recall@0.3 / @0.75: **0.8125 / 0.6875**

## Stage failure flags (not mutually exclusive)

```json
{
  "rpn_actual_top20_failure_at_0_5": 0,
  "rpn_capacity_failure_at_1000": 0,
  "roi_input_failure_at_0_5": 1,
  "roi_regression_failure_at_0_5": 0,
  "classification_or_score_failure": 2,
  "mask_only_failure": 0
}
```

The stage flags are observations tied to thresholds and can co-occur; they are not a claim of a single causal root.
RPN raw/post-NMS recall is in `rpn_proposal_recall.json`; per-instance traces are in `per_instance_diagnostics.csv`.

## Artifacts

- `per_instance_diagnostics.csv`
- `rpn_proposal_recall.json`
- `stage1_e0_score_threshold_sensitivity.csv`
- `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/stage1_e0_diagnostics`

No Swin/SENet/Cell branch was started.
