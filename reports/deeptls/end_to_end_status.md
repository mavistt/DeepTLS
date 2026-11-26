# DeepTLS End-to-End Pipeline Completion Status

Date: 2026-11-26 (Asia/Shanghai)

## Overall conclusion

**BLOCKED before Pilot/full training.** The repository/data plumbing, target
geometry, sampler simulation, official Mask R-CNN compatibility, and inference
geometry tests are complete and verified. The mandatory multi-WSI overfit gate
did not reach the per-class recovery threshold, so no Pilot or formal WSI-level
counting result is claimed.

## Confirmed data and target state

- Frozen Split V2: 281 WSI; train/val/test = 195/57/29.
- Current PASS XML: 2,878 TLS polygons (Primary 2,179; Secondary 699).
- XML inventory: 562 XML files, including 167 empty XML files; empty XML is not
  promoted to a verified-negative label.
- Complete v2 target map: 2,877 tiles and 2,928 tile-instance exposures.
- Independent polygon-intersection audit: PASS; missing 0, extra 0, split errors
  0, invalid clipped geometries 0.
- Annotation completeness audit: **BLOCKED_REQUIRES_PATHOLOGIST_REVIEW**;
  verified-negative WSI/regions = 0, and 30 review samples remain UNLABELED.

## Resolution and sampling

PASS_WITH_LIMITATION resolution analysis reports level-0 shortest-side P10/P25/
median/P75/P90 = 832/1123/1736/2948/4524 px. Centered candidate whole-bbox
coverage is 4.83% at 1024 and 95.62% at 8192; these are grid simulations, not
the final inference grid. MPP/objective metadata is known for 276/281 WSI and
UNKNOWN for 5 WSI; no unknown value was imputed.

On the 2,047 train positive tiles, Natural produces 2,087 instance exposures
with 24.15% Secondary exposure; Balanced-40 produces 40.16%; Balanced-50
produces 50.23%. Unique WSI counts and repeated tile/instance exposure counts
are recorded separately in the sampler JSON/CSV report.

## Model and gate results

- Official torchvision `maskrcnn_resnet50_fpn_v2`, COCO checkpoint
  `maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth`, with only TLS box/mask heads
  newly initialized; `num_classes=3` (background/Primary/Secondary).
- GPU benchmark: FP32 and AMP passed at model inputs 512, 768, 1024, 1280;
  no optimizer step or checkpoint was written.
- Multi-WSI overfit gate, 16 train-only tiles from 14 WSI, 128 steps: FAIL;
  Primary 11/12 (91.7%), Secondary 0/4 (0%).
- Class-balanced diagnostic, 16 train-only tiles with 8 class-targeted tiles per
  class: FAIL; Primary 7/9 (77.8%), Secondary 5/8 (62.5%).
- `pilot_allowed=false`; no Pilot/full training was started.

## Reusable implementation and tests

- Complete target builder/audits preserve source XML/object index, original and
  clipped polygon/bbox, visible fraction, truncation, and mask area.
- `deeptls.sampler` implements deterministic Natural/Balanced-40/Balanced-50
  exposure sampling on train only.
- `deeptls.inference` maps model-input boxes to level-0 WSI coordinates and
  applies class-aware NMS before WSI aggregation.
- Remote DeepTLS unit tests: **10/10 PASS**.

## Remaining blockers

1. Investigate Secondary-class learning in the overfit gate with additional
   controlled diagnostics before any Pilot.
2. Obtain pathologist-verified negative/complete regions before formal WSI-level
   detection/counting claims.
3. Patient IDs remain unavailable; historical filename-prefix grouping remains
   the documented split limitation.

All current work remains isolated under `/data2/lyt/TLS_Detection_Starter/DeepTLS`;
the legacy project was not modified and no GitHub push was made.

