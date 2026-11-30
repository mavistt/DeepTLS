# Region-Augmented Gated ABMIL — Manifest-aware Trainer Preflight

## Decision: **PASS**

- Training Manifest rows actually loaded: 5864.
- Class counts: {'Primary': 2066, 'Secondary': 866, 'Background': 2932}.
- Raw Train WSI: 195; Feature cache loaded once per WSI: 195.
- Validation candidates restored: 1964/1964; Validation WSI: 57; raw Validation GT: 549.

## Checks

- **PASS** Manifest filter: training_use=1 and uncertain=0.
- **PASS** Train Feature/Coordinates and Bag index audit.
- **PASS** Stage2 checkpoint strict=True load.
- **PASS** Validation candidate restore.
- **PASS** Dry-run safety: no optimizer.step, no formal Epoch, no checkpoint saved, no Test read.

## Sampling rule

- Real FCOS hard positives and hard negatives retain the old M1 sample weight 1.5 rule based on detector-score quartiles.
- GT-derived proposals and all non-hard samples use weight 1.0.
- Secondary is not oversampled.

## Errors
- ERROR: none

## Warnings
- WARN: dry-run requested: formal training intentionally skipped
- WARN: no Validation labels enter gradient updates

Formal training was not started. The existing M1 optimization script is not used because it rebuilds the historical candidate pool rather than reading the Region-Augmented Manifest directly.