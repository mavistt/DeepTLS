# TLS Full-Run Training Loop Audit

Status: read-only audit of the frozen `scale_conditioned_frozen_v1` full run. No model, data, split, checkpoint, or training code was changed.

## Controlling run

- Project: `/data2/lyt/TLS_Detection_Starter`
- Frozen implementation: `experiments/fcos_adapter_repair_v1/scale_conditioned_frozen_v1/`
- Full-run script: `full_scale_conditioned_train040.py`
- Run: `full_run_20261120/`
- Best checkpoint: `full_run_20261120/checkpoints/best.pt`, epoch 15
- Split: 195 train / 57 validation / 29 test
- Feature root: `outputs/prepath/full/features/pt_files/h-optimus-1`
- Coordinate root: `outputs/prepath/full/coords/patches`
- Torch / torchvision: 2.3.0+cu121 / 0.18.0+cu121
- Seed: 42; precision: FP32; optimizer: AdamW, lr `1e-4`, weight decay `1e-4`

## Batch and update semantics

The actual loop does not use a DataLoader batch. It iterates over one `FeatureSlideDataset` index at a time:

1. One WSI is loaded as one `[N,1536]` feature table plus `[N,2]` coordinates.
2. The adapter scatters it into one `[C,H,W]` Feature Grid.
3. The FCOS call receives `images=[image]` and `targets=[target]`; both lists have length one.
4. One forward, one backward, gradient clipping, and one `optimizer.step()` are executed for that WSI.

Therefore, the effective batch size is one WSI and the full run performs 195 optimizer updates per epoch. The WSI order is regenerated with `torch.randperm(len(train_ds))` at the start of every epoch. There is no gradient accumulation and no learning-rate scheduler. The stopped run reached 15 epochs, or 2,925 WSI-level optimizer steps.

Batch size one is an engineering choice compatible with variable and very large WSI Feature Grid shapes; it is not required by the torchvision FCOS list interface. It also means every WSI has equal outer-loop weight, regardless of its number of TLS instances or Feature cells.

## Official FCOS boundary

| Module | Frozen implementation | Status |
|---|---|---|
| Backbone input | Precomputed H-Optimus-1 `[N,1536]` features plus H5 coordinates | External data / custom adapter input |
| Feature Projection | `Linear(1536→128) → LayerNorm → GELU` | Custom |
| Feature Grid | Patch-center nearest-anchor mapping, Scatter Mean, validity mask | Custom |
| Feature Pyramid | One stride-1 `FeatureGridFPN` level, hidden width 64 | Custom |
| Target Assignment | Torchvision FCOS formula reproduced in `MaskedFCOS.compute_loss` | Custom wrapper with official semantics |
| Classification head | Torchvision `FCOSClassificationHead` inherited through `FCOSHead` | Official structure, custom loss reduction |
| Regression head | Torchvision `FCOSRegressionHead` inherited through `FCOSHead` | Official structure |
| Centerness | Torchvision FCOS regression head and target formula | Official structure, custom masked reduction |
| Loss mask | `SupportAwareMaskedFCOSHead.compute_loss_masked` | Custom |
| Decode | Base torchvision `FCOS.postprocess_detections` | Official |
| NMS | Base torchvision batched NMS path | Official |
| Transform | `_NoResizeTransform`, identity mean/std, `size_divisible=1` | Custom wrapper; no extra resize |
| Anchors | Official `AnchorGenerator`, one size-2 square anchor per grid point | Official generator, task-specific configuration |

The scale-conditioned frozen version adds one constant channel, `log2(patch_size_level0/512)`, after the grid and validity channels. Thus the actual first FPN input has 130 channels: 128 projected channels + 1 validity channel + 1 scale channel.

## Interface-contract checks

### Spatial coordinates

The frozen adapter calls the shared `patch_center_to_anchor_indices` function. H5 coordinates are interpreted as Level-0 patch top-left coordinates; the patch extent is the current Grid stride; the patch center is mapped to the nearest integer FCOS anchor index with origin `(0,0)`. GT boxes use the same `GridSpec` through `boxes_level0_to_grid`. Prediction boxes are decoded in grid units and multiplied back by the same stride. This is the actual frozen path, not the stale floor-mapping helper in `src/tlsdet/model.py`.

### Transform and stride

`_NoResizeTransform.resize()` returns the image and target unchanged. Mean is zero and standard deviation is one, so the projected Feature Grid is not altered by normalization. `size_divisible=1` prevents padding-induced grid quantization for a one-image batch. The one-level FPN preserves H/W. Torchvision's `AnchorGenerator` derives the one-level stride as image size divided by feature-map size, which is 1 in Grid coordinates; anchors are centered at integer grid positions and have width/height 2. The adapter's mapping therefore targets the actual anchor centers.

Training and inference both call `_grid_image_and_valid`; training converts raw Level-0 boxes to Grid coordinates, and inference converts decoded Grid boxes back to Level-0. There is no hidden resize or normalization mismatch in this path.

Runtime check on `PA2021531-25-26` confirmed the contract numerically: the input was `(130,180,331)`, the batched input was `(1,130,180,331)`, the one Feature Map was `(1,64,180,331)`, and the head outputs were `(1,59580,2)`, `(1,59580,4)`, and `(1,59580,1)`. The derived FCOS stride was `(1,1)`. The first anchors were `[-1,-1,1,1]`, `[0,-1,2,1]`, `[1,-1,3,1]`, with centers `(0,0)`, `(1,0)`, `(2,0)` and width/height 2. This directly matches the frozen nearest-integer mapping.

### Images and targets

The FCOS contract is satisfied at the call boundary: each image is `[C,H,W]`, each target has `[N,4]` boxes and `[N]` integer labels, and the two lists have matching length one. Primary is label 0 and Secondary is label 1 throughout the frozen provenance.

## Loss and weighting behavior

The support-aware head omits invalid Feature cells from ordinary background classification and omits invalid positive cells from all three losses. Valid cells receive classification supervision; valid official foreground cells receive classification, box regression, and centerness supervision. Losses are divided by the number of valid foreground anchors within the current WSI, then the trainer averages the scalar losses equally across 195 WSI updates.

This is a valid, intentional support-aware training rule, but it is not a count-aware objective. A slide with one valid TLS and a slide with many TLS each contribute one outer-loop loss value. The checkpoint score is selected using validation mean per-class Count MAE minus `0.1 × Center F1` at threshold 0.4; it does not directly optimize Total Count MAE or Primary/Secondary Joint Exact Accuracy.

The training code clips the gradient norm at 5.0. The logged value returned by `clip_grad_norm_` is the pre-clipping norm, so large `grad_max` values in the history indicate clipping pressure rather than post-clip gradients. The run has no scheduler and was stopped at epoch 15 while training loss was still falling; this is evidence of incomplete full-data fitting, not evidence of a nonfinite optimization failure.

## Classification of findings

### A. Confirmed correct

- The frozen model uses the shared nearest-anchor mapping, not the old floor mapping.
- Feature, GT, and decoded boxes use one GridSpec and one Level-0/grid conversion.
- FCOS receives correctly paired one-image/one-target lists.
- Transform does not resize or normalize the custom Feature Grid beyond identity operations.
- One-level stride and anchor centers are consistent with the frozen mapping.

### B. Confirmed code-level defects

No universal interface-contract defect was found in the frozen path during this audit. The old floor mapping remains in an unused legacy helper, but the frozen run does not call it.

### C. Correct implementation with non-native FCOS assumptions

- The input is not an RGB image; it is a custom spatial Feature Grid.
- The backbone/FPN is a one-level custom adapter rather than the standard multi-level ResNet-FPN.
- Target assignment is maintained in a custom subclass so support masks can be applied.
- A size-2 anchor is deliberately used to avoid the zero-width/height effect of size 1.

These differences are design choices, not automatically errors. They do reduce the extent to which the experiment is a literal COCO/RGB FCOS reproduction.

### D. Design choices that can limit full-data performance

- Equal WSI-level update weighting can underweight high-count slides and over-weight low-count slides.
- The full run was only 15 epochs when selected, while the 1/4/12 memory tests were allowed to run much longer.
- The checkpoint criterion is not the exact final counting objective.
- A sparse, single-level Grid with Scatter Mean can lose information when multiple observations share a cell or when TLS sizes are below the Grid stride; the full-data statistics determine how often this occurs.
- The scale channel fixes a known 512/1024 conditioning issue, but it does not make a 1024-pixel patch feature spatially equivalent to a 512-pixel patch feature.

## Provisional conclusion

The current system is best described as a technically coherent FCOS migration with a custom H-Optimus-to-Grid adapter and support-aware loss, not as a broken torchvision interface. The formal run's `epochs=40` was not actually completed: `history.json` has 15 epochs, the log has no `FULL_TRAIN_FINISHED`, and both formal checkpoints contain only `model/config/epoch` (no optimizer or scheduler state). The surviving evidence supports an external/interrupted termination, but does not identify its exact external cause.

The isolated E1 repeat reached the same Epoch 15 but did not improve Test after each model's Validation-selected threshold was locked. Therefore incomplete training is confirmed as an execution fact, but extending it is not yet proven to be the solution. The remaining full-data gap is best localized to high-density/support/collision distribution and sparse single-level representation before changing the adapter or FCOS core.
