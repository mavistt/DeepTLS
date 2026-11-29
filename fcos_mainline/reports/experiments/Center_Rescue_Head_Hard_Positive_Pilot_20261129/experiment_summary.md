# TLS Center Rescue Head + Hard Positive Learning Pilot

## Decision summary

- Phase 0 found no broad FCOS assignment failure: 6/2048 Train GT had no official positive, 102/2048 had official positives removed because every assigned cell was unobserved, and 3 GTs had assignment-cell conflicts.
- Experiment A (Frozen FPN + CenterRescueHead) and Experiment B (low-learning-rate trainable FPN + CenterRescueHead) both used 195 Train WSI and 57 Validation WSI, with Train-only hard-positive weighting.
- Both pilots early-stopped after Epoch 3. At the predeclared fixed Center score threshold 0.20, both trained heads produced 0 Validation candidates from Epoch 1 onward. Epoch 0 random initialization produced 164/549 Center Hits but 81.98 FP/WSI and is not a usable model.
- Frozen ABMIL was not run because the new head did not yet demonstrate an independent valid candidate pool at the fixed operating point.

## Interpretation

The training result is a negative result at the selected operating point, not proof that the FPN contains no center information. The head's score calibration collapsed below 0.20 after training, so a raw-score/low-threshold analysis is required before making a final spatial-representation conclusion. No additional threshold search or training was launched in this turn.

## Recommended next step

Use the saved A/B checkpoints to produce an offline score-distribution and Recall–FP/WSI curve. If correct-center ranking remains absent at low thresholds, stop pursuing this Center head and prioritize dense spatial support; if ranking is present but scores are miscalibrated, calibrate the head before considering ABMIL integration.
