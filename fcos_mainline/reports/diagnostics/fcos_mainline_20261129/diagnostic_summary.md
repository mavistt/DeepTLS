# FCOS Mainline TLS Diagnostic Summary

## Scope and provenance

- Frozen E11 FCOS checkpoint; no FCOS retraining, checkpoint modification, full feature extraction, or Test use.
- Validation scope: 549 GT across 57 WSI (Split V2).
- B-stage raw output and candidate pool were reused from the saved E11 audit/cache; support and assignment were recomputed with the formal E11 mapping.
- Physical MPP was unavailable; Small/Medium/Large labels in `small_tls_analysis.csv` are relative-to-patch diagnostic bins only.

## Main findings

- Feature support inside the GT bbox: 0.967 (531/549).
- Valid positive supervision after E11 support mask: 0.964; official positive assignment before mask: 1.000.
- Raw local candidate after the saved top-k stage: 0.995.
- Saved raw-output Polygon-hit coverage at score 0.20: 0.807; candidate-manifest coverage at score 0.20: 0.676.
- Final IoU@0.50 / IoU@0.75 coverage from saved post-NMS/cap predictions: 0.623 / 0.160.
- WSI reaching the 100-candidate cap at score 0.20: 1/57.

## Failure-stage distribution

- `B7_final_candidate_covered`: 371 GT (0.676).
- `B5_or_B6_candidate_pool_removed`: 86 GT (0.157).
- `B3_score_threshold_or_low_response`: 60 GT (0.109).
- `B0_no_feature_support`: 18 GT (0.033).
- `B2_raw_localization_or_matching`: 12 GT (0.022).
- `B2_no_raw_local_candidate`: 2 GT (0.004).

## Probe interpretation

- `adapter_probe_results.csv` uses the same sampled spatial locations for raw H-Optimus, frozen E11 Projection, and Scatter Mean representations.
- Probe performance is a diagnostic of linear separability, not proof that information is irrecoverably lost.
- The probe is a representative Train/Val subset because the full 5.8M-row feature matrix is intentionally not materialized.

## Post-processing limitations

- The saved E11 raw audit contains local raw score summaries and saved post-NMS/cap predictions. Exact suppressed-box identities are not present for every WSI; B5/B6 are therefore reported as risk/evidence flags, not causal proof.
- Threshold/budget scans are offline over the saved internal-threshold-0.0, NMS-0.6, cap-100 prediction table; they do not re-run FCOS.

## Recommended next experiment

Run one low-cost, single-variable FCOS control: keep the E11 architecture and split fixed, add an explicit loss-level validity mask for empty Feature Cells, and compare against the current E11 checkpoint on a small representative Train/Val subset before any full retraining.

## Files

- `adapter_probe_results.csv`
- `gt_survival.csv`
- `stage_recall_summary.csv`
- `small_tls_analysis.csv`
- `candidate_recall_vs_budget.csv`
- `visualizations/`
- `provenance.json`
