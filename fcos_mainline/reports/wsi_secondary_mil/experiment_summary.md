# TLS first-round experiment summary

## Completed

- Stage 7 stability/WSI inference was explicitly stopped before this round; existing outputs were preserved.
- Gate 0 data audit and Gate 1 model/sampling checks were run.
- A0/A1/A2 WSI-level Secondary experiments were trained once with seed 42.
- Existing FCOS raw-output audit was reused without FCOS retraining or full WSI inference.

## Decision

The current best validation configuration is `A0_mean_natural` by AUPRC/AUROC. This is a screening result, not a Test result and not proof of localization ability.

## Next single experiment

Only if the selected ABMIL configuration improves AUPRC and Secondary sensitivity over A0 should it receive a small 3-seed confirmation. Otherwise, prioritize the FCOS survival bottleneck or inspect local feature dilution before adding model complexity.
