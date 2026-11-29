# FCOS Hard TLS Localization V1 — Experiment Summary

## Decision

- The only formal pilot completed with early stopping at Epoch `6`; the selected best checkpoint is Epoch `0`.
- Because Epoch 0 remains best under the predeclared selection priority, retain the original E11 checkpoint for downstream use. Do not promote the trained checkpoint.
- No second training configuration was launched.

## Fixed experimental boundary

- Actual E11 SingleClassTLSFCOS architecture was used: single foreground class, grid_dim 128, stride-1 FPN, scale-conditioning channel, original assignment/mask/BoxCoder/GIoU/Centerness implementation.
- Only `detector.head.regression_head` was trainable. This includes the Regression Tower, `bbox_reg`, and shared `bbox_ctrness`; Projection, Scatter, FPN, Classification Tower, and all other parameters were frozen.
- Train-only hard WSI sampling: weight 2.0 for WSI containing Medium TLS or diagnosed Train low-IoU TLS; ordinary WSI weight 1.0. Fixed steps per Epoch. No Feature-level rotation/flip was used because the pilot prioritized coordinate safety.
- Threshold/NMS/Top-k/Detection Cap stayed fixed. Test was not used.

## Epoch 0 vs best vs last

| Metric | Epoch 0 | Best | Last |
|---|---:|---:|---:|
| Center Recall | 0.6230 | 0.6230 | 0.6175 |
| IoU50 Recall | 0.4645 | 0.4645 | 0.4863 |
| Medium Center Recall | 0.5099 | 0.5099 | 0.4702 |
| Medium IoU50 Recall | 0.2318 | 0.2318 | 0.2715 |
| Large Center Recall | 0.6717 | 0.6717 | 0.6793 |
| FP/WSI | 4.9474 | 4.9474 | 4.8421 |
| AP50 | 0.3301 | 0.3301 | 0.3535 |

- The pilot reduced training loss, but did not improve the predeclared overall/Medium-centered selection key over Epoch 0. The last model increased IoU50 modestly only in the fixed post-processing view, without improving Center Recall or Medium IoU50 enough to be selected.
- Small TLS remains n=2 and stays at zero in this evaluation; this pilot cannot establish a small-TLS conclusion.

## Interpretation

1. The current evidence does not justify promoting this regression-only hard-WSI sampling pilot.
2. The failure is not evidence that 20× Feature is unusable; it shows that this specific low-cost regression-only update did not translate into better usable candidate recall under fixed post-processing.
3. The next optimization, if pursued, should first use the saved raw-box geometry gap and a carefully audited regression target/loss design; do not launch another blind sampling or multi-configuration sweep.

## Files

- `epoch_comparison.csv` — Validation checkpoints and key metrics.
- `hard_tls_stratified_metrics.csv` — Medium/Large/Primary/Secondary fixed-postprocessing metrics.
- `training_config.json` and `checkpoint_provenance.json` — frozen scope, sampling, checkpoint and runtime provenance.
- `history.json`, `epoch0_evaluation_val.json`, `best_evaluation_val.json`/`epoch0_evaluation_val.json`, and checkpoints remain on HPC.
