# Region-Augmented Gated ABMIL — Training-pipeline Smoke Test

## Final decision: **PASS**

- Training-use rows: 5864; excluded rows: 905.
- Actual participating classes: {'Primary': 2066, 'Secondary': 866, 'Background': 2932}.
- Training smoke batches: 3; optimizer.step called: 3.
- Validation inference candidates: 6; GT-derived used: 0; score fusion: False.

## Loader audit

- `slide_id` was resolved through the frozen Train raw cache to existing `feature_path` and `coords_path`.
- Manifest `bag_indices` were used directly; no candidate box or Bag was regenerated.
- `training_use=0` and Uncertain records were excluded; no Secondary oversampling was added.
- Feature cache slides loaded once per WSI: 195.
- Loader audit errors: 0.

## Training smoke results

- Batch 1: logits=[4, 3], loss=0.261248, finite=1, grad_nan_inf=0, optimizer_step=1, parameter_changed=1.
- Batch 2: logits=[4, 3], loss=1.370231, finite=1, grad_nan_inf=0, optimizer_step=1, parameter_changed=1.
- Batch 3: logits=[4, 3], loss=0.722337, finite=1, grad_nan_inf=0, optimizer_step=1, parameter_changed=1.

## Validation inference

- Inference used a separately initialized frozen Stage2 model and only real FCOS Validation raw-cache candidates.
- Status=PASS; candidates=6; slides=3; GT-derived=0.
- Outputs include Background, Primary, Secondary probabilities and `P(TLS)=P(Primary)+P(Secondary)`; no score fusion was applied.

## Errors and warnings

- ERROR: none
- WARN: No formal multi-epoch training or performance evaluation was run.
- WARN: No smoke checkpoint was saved.

## Recommendation

The pipeline is ready for a later formal training run only if this smoke result remains the accepted integration gate. This run intentionally did not train for an epoch, evaluate Validation performance, save a checkpoint, or use Test data.
