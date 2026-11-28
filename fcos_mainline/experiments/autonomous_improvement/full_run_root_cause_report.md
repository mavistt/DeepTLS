# TLS Full-Run Root-Cause Report

## Executive conclusion

The frozen FCOS migration does not show a universal coordinate or torchvision interface error. The runtime path is internally consistent: H-Optimus coordinates are mapped to the same integer FCOS anchor points used by the installed torchvision 0.18 code, the Transform performs no resize, the Feature Map remains stride 1, and the GT uses the same GridSpec.

The full-data failure is therefore not evidence that H-Optimus extraction or FCOS is broken. The strongest explanation is a combination of:

1. **The 12-slide memory set is not representative of the hardest full-data cases.** All 12 selected slides have complete valid support and zero Feature-cell collisions; the full train split contains 124 GT without valid positive support and 79 slides with collisions. The 12 slides also contain only 3/12 1024-pixel slides, while validation and test are predominantly 1024-pixel.
2. **The full run is not fully fitted at the stopping point.** At epoch 15, Train Center F1 is only 0.791 and the loss is still decreasing. High-density slides are not memorized even on Train, so the Val gap cannot be attributed to generalization alone.
3. **The FCOS postprocessor is visibly saturated.** With internal score threshold 0, all 281 slides return exactly 100 post-NMS detections because `detections_per_image=100`. This is a confirmed active bottleneck, although its causal contribution must be isolated with a no-cap validation-only inference.
4. **Partial-support GTs are genuinely harder, but are too few to explain the whole failure.** At threshold 0.4, partial-support slides have mean total count error 3.94 versus 2.31 for full-support slides; fully supported high-density slides still fail badly.

No change was made to formal data, XML, coordinates, split, frozen code, or checkpoint during this audit.

## Controlling version and evidence

- Frozen implementation: `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/scale_conditioned_frozen_v1/`
- Full run: `full_run_20261120/`
- Best checkpoint: `checkpoints/best.pt`, epoch 15
- Formal split: 195 Train / 57 Val / 29 Test
- Feature root: `outputs/prepath/full/features/pt_files/h-optimus-1`
- Coordinate root: `outputs/prepath/full/coords/patches`
- Torch / torchvision: 2.3.0+cu121 / 0.18.0+cu121
- Audit checkpoint SHA256: `7a8cd854beddf68d170cf5e60ae5f292e1b00cf6802522c7a27288722f46b33e`
- Full distribution scan: all 281 WSI loaded successfully; no Feature/coordinate row mismatch was raised.

## What the current system actually is

`[N,1536] H-Optimus Feature + H5 top-left Level-0 coordinates`

→ shared patch-center to nearest integer FCOS-anchor mapping, Origin `(0,0)`

→ `Linear(1536→128) → LayerNorm → GELU`

→ Scatter Mean into a `[128,H,W]` grid plus validity mask

→ one constant patch-scale channel (`0` for 512, `1` for 1024)

→ one custom stride-1 FPN level with hidden width 64

→ torchvision 0.18 FCOS head and postprocessor, with a support-aware loss reduction.

This is a technically coherent FCOS migration, but not a literal RGB/ResNet-FPN FCOS reproduction. The custom portions are the H-Optimus adapter, grid construction, one-level FPN, validity mask, and loss wrapper. Decode and NMS remain the torchvision implementation.

## Full-data distribution

| Split | WSI | Primary / Secondary / Total GT | 512 / 1024 WSI | 512 / 1024 Feature fraction | Valid-support GT | Collision slides | Median occupancy | GT total median / p95 / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 195 | 1839 / 525 / 2364 | 116 / 79 | 46.2% / 53.8% | 2240/2364 (94.8%) | 79 | 0.298 | 8 / 34 / 84 |
| Val | 57 | 286 / 126 / 412 | 20 / 37 | 27.9% / 72.1% | 403/412 (97.8%) | 14 | 0.270 | 5 / 21.6 / 25 |
| Test | 29 | 54 / 48 / 102 | 5 / 24 | 10.4% / 89.6% | 101/102 (99.0%) | 5 | 0.295 | 3 / 7.6 / 8 |

The feature value statistics do not show a gross numerical split failure: mean per-slide Feature norm is approximately 31.58 Train, 31.47 Val, and 31.15 Test; mean per-slide Feature standard deviation is 0.809, 0.806, and 0.798 respectively.

### 12-slide representativeness

The passed 12-slide set contains 147 Primary and 62 Secondary GT, 209 total, with an average of 17.4 GT per WSI. It contains 9/12 512-pixel and 3/12 1024-pixel slides. Every one of its 209 GT has valid positive support, and none of the 12 slides has a Feature-cell collision.

This is a clean memory-test subset, not a sufficient proxy for the full training distribution:

- 7/12 slides have at least 15 GT, but their maximum is 30; the full Train split reaches 84 GT and has 66/195 slides at or above 15 GT.
- The 12-slide set has 25% 1024-pixel slides by WSI count, versus 40.5% in Train, 64.9% in Val, and 82.8% in Test.
- The 12-slide set has no partial-support slide and no collision slide, while these occur in the full splits.

Therefore, passing 1/4/12 proves the shared model can memorize a carefully selected, well-supported subset. It does not prove full-distribution counting generalization.

## Full-run counting results

The table uses the true total count error `abs((Primary+Secondary)_pred - (Primary+Secondary)_gt)` and the same class-aware center matching used by the frozen run.

| Split | Threshold | Primary MAE | Secondary MAE | True Total MAE | Joint P/S exact | Total exact | Center F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 0.4 | 1.85 | 0.92 | 2.43 | 34.9% (68/195) | 37.4% (73/195) | 0.791 |
| Val | 0.4 | 3.32 | 1.44 | 3.95 | 22.8% (13/57) | 26.3% (15/57) | 0.486 |
| Test | 0.4 | 0.79 | 1.24 | 1.90 | 17.2% (5/29) | 17.2% (5/29) | 0.530 |
| Train | 0.5 | 3.19 | 0.75 | 3.88 | 29.2% (57/195) | 30.3% (59/195) | 0.761 |
| Val | 0.5 | 3.28 | 1.37 | 4.33 | 15.8% (9/57) | 17.5% (10/57) | 0.436 |
| Test | 0.5 | 1.28 | 0.59 | 1.72 | 34.5% (10/29) | 34.5% (10/29) | 0.530 |

The Test numbers are reported only; they were not used for threshold selection. The unusual fact that Test count error is lower than Val does not mean the model is reliable: Test contains only 102 GT and is heavily 1024-pixel, low-count per WSI, so its per-WSI metric has a different difficulty mix.

## Where errors concentrate

At threshold 0.4:

- Slides with at least 15 GT: mean total count error 5.27 and Joint Exact 10.6%.
- Slides with 6–14 GT: mean total count error 2.54 and Joint Exact 13.1%.
- Slides with at most 5 GT: mean total count error 1.47 and Joint Exact 51.9%.
- The slide-level correlation between GT count and total count error is 0.558. This is an association, not proof of causality, but it is the strongest simple error concentration found.
- Partial-support slides: mean total error 3.94 and Joint Exact 7.7%.
- Full-support slides: mean total error 2.31 and Joint Exact 37.5%.

At threshold 0.5, the high-density group becomes worse: mean total error 10.0 and Joint Exact 0%. This is consistent with high-density slides losing many lower-scoring instances under the stricter threshold.

Representative worst cases include fully supported high-density Train slides such as `PA2235921-13-14` (84 GT, total error 57 at threshold 0.5), `PA2235921-15` (72 GT, error 46), and `PA2022038-19-20` (71 GT, error 45). These cases show that missing support is not the only failure mode.

## Postprocessing audit

The frozen run uses internal score threshold 0, NMS threshold 0.6, `topk_candidates=1000`, and `detections_per_image=100`. The audit found exactly 100 post-NMS detections before the external metric threshold for all 281 WSI, so the cap is active in the implementation. However, the isolated Val E0 rerun with cap=500 produced exactly the same count and Center metrics as cap=100; only one Val WSI reached the larger cap and its thresholded count was already correct. The cap is therefore active but not a demonstrated main cause.

Validation-only class threshold scanning gives only a modest recovery:

| Primary threshold | Secondary threshold | Primary MAE | Secondary MAE | Total MAE | Joint Exact |
|---:|---:|---:|---:|---:|---:|
| 0.40 | 0.40 | 3.316 | 1.439 | 3.947 | 22.8% |
| 0.42 | 0.42 | 3.211 | 1.386 | 3.825 | 24.6% |
| 0.40 | 0.48 | 3.316 | 1.333 | 3.772 | 19.3% |

Threshold calibration is useful, but it does not recover the high-density counting gap by itself. E0 rules out the candidate cap as the main explanation; E1 further showed that a Validation threshold improvement did not transfer to Test. Test remains locked for selection.

## Training-loop findings

The actual full training loop performs one optimizer update per WSI, 195 updates per epoch, with a fresh random slide order each epoch. Each WSI has equal outer-loop weight. Losses are divided by the number of valid foreground anchors within that WSI, then averaged over slides. There is no scheduler. The run stopped at epoch 15, after 2,925 WSI-level updates, while train loss was still falling.

This creates two confirmed strategy risks:

1. High-count slides do not automatically receive proportionally more gradient contribution than low-count slides.
2. The checkpoint criterion uses validation mean class Count MAE minus a Center-F1 term, not Total Count MAE or Joint/Total Exact Accuracy.

These are training-strategy limitations, not evidence that Batch Size=1 violates the FCOS interface. Batch Size=1 is consistent with variable and very large WSI grids; the code correctly passes `images=[image]` and `targets=[target]` of matching length one.

## FCOS interface and coordinate audit

The runtime check on `PA2021531-25-26` produced:

- Input `[C,H,W] = (130,180,331)`;
- Batched input `(1,130,180,331)`;
- Feature Map `(1,64,180,331)`;
- Head outputs `(1,59580,2)`, `(1,59580,4)`, `(1,59580,1)`;
- Derived FCOS stride `(1,1)`;
- First Anchor centers `(0,0)`, `(1,0)`, `(2,0)`;
- Anchor width/height 2.

The Transform is the custom `_NoResizeTransform`; it uses zero mean and unit standard deviation. The mapping helper uses patch center plus nearest integer anchor index. GT conversion and prediction decoding use the same `GridSpec` and stride. No global offset, hidden resize, or train/inference coordinate mismatch was found.

The stale floor helper in `src/tlsdet/model.py` is not the formal path used by this frozen run; the formal Adapter imports `mapping_consolidation.py`.

## Root-cause classification

### A. Confirmed engineering implementation errors

No active universal mapping or FCOS tensor-interface error was found in the frozen path. The old floor implementation is legacy code, not the code used by the full run.

### B. Confirmed training/postprocessing problems

- The full Train split is not fully fitted at the selected epoch.
- The loop gives equal outer weight to each WSI and has no scheduler.
- The 100-detection post-NMS cap is saturated on every slide.
- The selected checkpoint metric is not identical to the primary total-count objective.

The causal effect of each item is not yet isolated; they should not be conflated.

### C. Evidence-supported Feature/Adapter limitations

- Full Train has 79 collision slides; the 12-slide memory set has none.
- The one-level sparse Grid plus Scatter Mean is a lossy representation when multiple observations share a cell or when many TLS compete for one dense feature map.
- High-density error is much stronger than simple 512/1024 grouping, so the limitation is more likely density/candidate capacity/optimization than a single patch-size bug.

These limitations are supported by the audit but are not yet a proof that Scatter Mean or the adapter must be redesigned.

### D. Data support limitations

- 124 Train GT, 9 Val GT, and 1 Test GT have no valid positive Feature support.
- 8 Train GT have no official FCOS positive anchor under the frozen target-assignment rule.
- These instances cannot receive ordinary positive supervision under the current support-aware loss. They require a separate ignore/coverage decision, not silent treatment as ordinary background.

The numbers are too small to explain all high-density errors, because many fully supported high-density slides also fail.

## Answers to the core questions

1. **Is the full-run problem mainly data, training, Feature representation, or Loss?** It is not one isolated bug. The dominant observed pattern is a full-distribution learnability/generalization problem concentrated in high-count WSIs, amplified by non-representative 12-slide selection, equal WSI-level training weight, incomplete full-run fitting, and sparse single-level representation. The detection cap was tested and did not change Validation results, so it is not treated as a main cause.
2. **Can training flow fix some of it?** Yes: a controlled change to training duration/checkpoint selection or WSI weighting is plausible, but only after isolating the postprocessing cap and only one factor at a time.
3. **Does the adapter need immediate modification?** No. The interface and mapping are currently coherent. Adapter redesign should wait until the cap and training-schedule hypotheses are tested.
4. **Does Feature extraction need to be redone?** No evidence supports re-extraction. Feature/coordinate rows loaded successfully and split-level Feature norms are close.
5. **What single experiment is most valuable next?** A single high-density/collision-aware representation or supervision experiment, keeping Feature extraction, Mapping, FCOS Head and data fixed. It should be run only after a clear implementation is selected and must pass 1/4/12 regression. Threshold-only calibration is not enough: E1 improved Validation after class-specific threshold selection but was worse on locked Test.

## Status and stopping decision

The detection-cap experiment E0 is complete and negative. The isolated same-configuration E1 repeat was stopped at Epoch 15 after fixed-threshold non-improvement; its Validation-selected threshold result did not transfer to Test. Therefore the frozen Baseline V1 remains the reference, E1 is not promoted, and this autonomous round stops without a second model modification. The remaining limitation is most consistent with high-density/collision/support and sparse representation issues requiring a carefully isolated next design or human data-coverage decision.
