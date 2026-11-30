# Region-Augmented Gated ABMIL — Formal Training Summary

## Run

- Branch: `fcos/route-b-abmil-20261130`
- Training device: `cuda:6`
- Seed: `42`
- Training data: 5,864 manifest bags from 195 Train WSIs
- Validation data: 1,964 real Joint FCOS Epoch 4 candidates from 57 Validation WSIs
- Test data: not used
- FCOS / H-Optimus / Coordinates: frozen
- Score fusion: not used

## Configuration

- Model: Gated ABMIL, input 1536, hidden 256, attention 128, 3 classes, dropout 0.10
- Initialization: Stage2 `best.pt`, loaded with `strict=True`
- Optimizer: AdamW, learning rate `1e-4`, weight decay `1e-4`
- Class weights: `[0.5, 1.0, 1.0]`
- Gradient clipping: `10`
- Batch size: `64`
- Epoch budget: `4096` sampled bags per epoch
- Maximum epochs: `6`; patience: `2`
- Sampling: M1 hard-positive/hard-negative weight `1.5`; other and GT-derived rows `1.0`; no Secondary oversampling

## Training trajectory

| Epoch | Train loss | Val Macro-F1 | Val system F1 | Selected threshold |
|---:|---:|---:|---:|---:|
| 1 | 0.3678 | 0.5518 | 0.4047 | 0.55 |
| 2 | 0.3124 | 0.5559 | 0.3974 | 0.10 |
| 3 | 0.2872 | 0.5566 | 0.4152 | 0.65 |
| 4 | 0.2702 | **0.5810** | 0.4020 | 0.10 |
| 5 | 0.2648 | 0.5662 | 0.3949 | 0.10 |
| 6 | 0.2637 | 0.5732 | 0.3995 | 0.70 |

The selected model is Epoch 4 by Validation candidate Macro-F1. The final Validation pass explicitly reloads `best.pt` with `strict=True` before writing predictions and metrics.

## Final Validation result (reloaded Best, Epoch 4)

Candidate-level:

- Macro-F1: `0.5810`
- TLS vs Background AUROC: `0.7270`
- TLS vs Background AUPRC: `0.5950`
- Conditional Primary/Secondary accuracy: `0.8695`
- Background: precision `0.7842`, recall `0.5797`, F1 `0.6667`
- Primary: precision `0.4811`, recall `0.7063`, F1 `0.5723`
- Secondary: precision `0.4511`, recall `0.5709`, F1 `0.5040`

System-level (Validation-selected threshold `0.10`):

- TP / FP / FN: `329 / 759 / 220`
- Precision / Recall / F1: `0.3024 / 0.5993 / 0.4020`
- FP per WSI: `13.32`
- Primary count MAE: `6.72`
- Secondary count MAE: `4.42`
- Total count MAE: `10.26`

## Interpretation

The training pipeline completed successfully and produced a usable Region-Augmented Gated ABMIL checkpoint. The model learned a meaningful candidate-level TLS/background signal, but the end-to-end system remains limited by false positives and missed candidates at the selected operating point. Therefore this run validates the training/data path; it does not yet establish an improved final system over the historical M1 baseline. Any such claim requires a same-candidate, same-threshold comparison against the preserved M1 outputs.

The principal next analysis is a direct M1-versus-Epoch-4 comparison using the same 1,964 Validation candidates and the same system evaluation code. Do not tune on Test.

## Provenance and exclusions

- Manifest, Stage2 checkpoint, and final Validation manifest hashes are recorded in `provenance.json`.
- No Test data, Feature extraction, FCOS modification, or score fusion was used.
- Checkpoint binaries remain on HPC and are intentionally not committed to GitHub.
