# Recommended Next Experiment

## Recommendation

Run exactly one small regression-focused FCOS pilot from the E11 checkpoint, after first verifying BoxLinearCoder encode/decode and target-coordinate consistency on the saved GT examples.

- Keep the existing H-Optimus 20× Feature, Projection, Scatter Mean, FeatureGridFPN, split, and candidate settings unchanged.
- Freeze the Adapter and the Classification/Centerness outputs; update only the regression path or its regression target/loss implementation implicated by the BoxCoder audit.
- Budget: 5–10 epochs, Patience 3, with Epoch 0 recorded; no multiple configurations or seeds.
- Evaluate the same 57 Validation WSI with the unchanged threshold/Top-k/NMS/Cap and report oracle IoU50, F0-selected IoU50, Polygon Hit, center-hit-but-low-IoU count, and FP/WSI.

## Why this is the single best next test

- Classification Val AUROC is 0.9884 and fixed-FPR recall is high, so replacing the Classification Head is not justified.
- Centerness improves fixed-budget ranking over Classification-only, so deleting or retraining it is not the first move.
- The largest direct failure group is low IoU/shape or mixed regression error (111/549), while 429/549 have an oracle raw IoU50 candidate. This makes target/decoder/regression supervision the most informative model-side test.
- The pilot should be stopped if the BoxCoder audit finds a mismatch or if Epoch 0/early epochs do not improve localization without harming classification/centerness.

## Not recommended yet

- Do not change Projection, Scatter Mean, or extract 40× Feature in this round.
- Do not launch broad augmentation, multi-seed, threshold search, or another ABMIL run before the regression pilot is evaluated.
- Do not claim that the 111 cases are specifically too-large, too-small, or adjacent-TLS merges until raw oracle box geometry is persisted in a future diagnostic run.
