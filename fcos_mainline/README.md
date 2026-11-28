# TLS Detection — FCOS mainline snapshot

This branch is the current FCOS-focused handoff for the TLS Detection project.
The RGB/Mask R-CNN reproduction work and DeepTLS Stage 7 are intentionally out
of scope for this branch.

## Scope

- H-Optimus 1536-D features and coordinate-aware FCOS detection.
- FCOS training/evaluation scripts, configuration, model and dataset code.
- Existing FCOS diagnostics for Feature Support, raw predictions, score,
  Top-k, NMS and candidate-level MIL.
- The first-round WSI-level Secondary MIL screen and FCOS GT-survival summary.

## Current evidence

- The authoritative Split V2 remains Train/Val/Test = 195/57/29.
- The saved FCOS raw-output audit is reused; no FCOS retraining or full WSI
  inference is included in this snapshot.
- The main diagnostic conclusion is that low classification/localization
  response dominates the audited misses; NMS removal is not the main explanation.
- The WSI-level screen found Mean Pooling A0 had the best validation AUPRC
  (0.928), while weighted ABMIL did not improve the first-round result.

## Reproducibility boundaries

Raw WSI, H5/Feature files, prediction caches, checkpoints, generated images,
and other large artifacts are deliberately excluded. Paths in the scripts are
cluster-local and must be configured for the target environment.

See `reports/wsi_secondary_mil/` for the current FCOS-oriented reports and
`experiments/` for the saved diagnostic tables.
