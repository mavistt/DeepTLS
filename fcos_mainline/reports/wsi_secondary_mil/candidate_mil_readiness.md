# Candidate-level MIL readiness

## Reuse

The old project contains `experiments/stage2_mil_v2_hard_background/train_mil_v2.py` and the documented `TLSCandidateMIL` implementation. Its feature path is raw H-Optimus 1536-D, and its gated attention is the same conceptual Ilse-style gated pooling family used by this WSI-level experiment.

## Current readiness

- Existing candidate-level MIL training and checkpoints are available.
- Existing documentation distinguishes FCOS candidate coverage from MIL Background rejection.
- This turn did not start GT-assisted Bag retraining.
- Before the next training round, GT-assisted bags still need an explicit audit for safe Background versus Uncertain regions and a no-empty-bag check.

## Recommendation

Do not launch a large GT-assisted MIL run until the WSI-level result and the FCOS survival table identify whether the limiting factor is global feature separability, candidate coverage, or candidate classification. If WSI-level ABMIL is useful and FCOS candidates exist for missed GTs, a small GT-assisted candidate Bag pilot becomes justified.
