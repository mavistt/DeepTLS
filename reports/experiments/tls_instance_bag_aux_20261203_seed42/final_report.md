# TLS Instance + Candidate Bag Joint Supervision — Seed 42

## Decision

**Seed 42 completed for both matched arms. Seed 43/44 and ensemble were not started.**

- Synchronized stop: epoch **6**, reason: `both_arms_patience_2`.
- Both arms used identical epoch sampling and augmentation plans; total optimizer updates are recorded in `experiment_comparison.csv`.

## Fixed Validation workpoint

- 57 WSI / 549 GT / 1964 real FCOS candidate Bags.
- Probability threshold 0.37, Box NMS IoU 0.50, greedy center matching <= 2*patch_size.

## Results

| Arm | Best epoch | TP | FP | FN | Recall | Precision | F1 | FP/WSI | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BAG_ONLY_CONTROL | 4 | 387 | 469 | 162 | 0.7049 | 0.4521 | 0.5509 | 8.23 | 6.7895 |
| BAG_PLUS_INSTANCE | 4 | 388 | 470 | 161 | 0.7067 | 0.4522 | 0.5515 | 8.25 | 6.7895 |

## Diagnostics

- `gt_bucket_recovery.csv` reports recovery of the historical 77 geometry-adequate FN bucket and the 83 adequate-support reference bucket.
- Patch AUROC/AUPRC are explicitly geometric-proxy metrics, not histological instance labels.
- `attention_diagnostics.csv` reports attention mass on Polygon-supporting patches.
- The 228 Train-GT coverage warning from Stage A remains unchanged; no Validation FN/FP was used for training.
- Checkpoints remain on HPC and are indexed by hash in `model_index.json`; they are not published to public GitHub.
