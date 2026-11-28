# TLS Detection — 1/4/12 Joint Overfit Diagnosis

## Scope

This report compares the completed 1-slide and 4-slide controls with the 12-slide joint overfit. Formal Baseline V1, XML, Features, Coordinates, Manifest, Split and historical checkpoints were not modified.

## Results at fixed threshold 0.5

| Stage | Result | Key metrics | Conclusion |
|---|---|---|---|
| 1 slide: `PA2021531-25-26` | PASS | Primary 14/14, Secondary 16/16, Total 30/30; Center P/R/F1 1.0; passed at epochs 85/90/95 | The adapter and FCOS path can memorize a clean WSI. |
| 4 slides | PASS | Primary 44/44, Secondary 29/29, Total 73/73; macro/micro Center P/R/F1 1.0; acceptance epochs 55/65/75 | One shared model can memorize four WSI simultaneously. |
| 12 slides, round1 | FAIL under strict criterion | At epoch 300: Primary 143/147, Secondary 62/62, Total 205/209; micro Center F1 0.9903; 11/12 slides pass, but `PA2019155-23-24` fails | The pipeline is broadly learnable, but the strict 12-slide pass is blocked by one low-resolution/small-target WSI. |

The best all-slide count was 11/12 (epoch 115). No three consecutive evaluations satisfied the all-slide criterion.

## What is ruled out

For `PA2019155-23-24`:

- all 18 GT have direct Feature support;
- all 18 have valid official positive anchors;
- no patch-uncovered GT, center-cell-empty GT, or Feature collision was found;
- mapping and Feature/Coordinate row alignment are unchanged;
- Secondary is learned correctly (2/2) in the single-slide probe.

Therefore this is not evidence of a global H-Optimus extraction failure, XML offset, or global mapping error.

## Confirmed bottleneck

The failing WSI contains smaller and closer Primary targets than the successful controls:

- median GT size is about 2.51 × 2.79 Grid Cells;
- several Primary GT have only 2–4 official positive anchors;
- GT 5 and GT 6 map to the same FCOS center Cell `(row=107, col=100)` and have only 2 and 3 official positives respectively;
- with one FCOS anchor per Cell, the standard FCOS target assignment cannot emit two independent center predictions from that same Cell.

The raw single-slide probe confirms this is not merely multi-slide interference: after 300 epochs it remains around Primary 13–14/16, Secondary 2/2, Center F1 0.848–0.882.

## Controlled probes

### Probe A: minimum training target size 2×2 Cells

Only the training target geometry was changed; original XML boxes and evaluation remained unchanged. It recovered the count to Primary 16/16 and Secondary 2/2, but Center P/R/F1 stayed at 0.944 because the shared-cell pair still cannot be represented as two independent FCOS centers. This is evidence that small-target geometry is part of the problem, but not the whole solution.

### Probe B: Grid stride = half the Patch extent

Only the FCOS representation stride was changed, while Patch extent remained 512 Level-0 pixels. The duplicate center Cell disappeared and every GT retained at least one valid positive, but occupancy fell from 40.9% to 10.3%. The probe rapidly produced roughly 80–99 Primary predictions for 16 GT at threshold 0.5, so it was stopped and rejected as an unacceptable minimal repair.

## Final diagnosis

The current 512-Grid / one-anchor-per-cell representation is correct for the majority of selected WSI and is validated by the 1-slide and 4-slide passes. It is not expressive enough for every close, small TLS arrangement in the 12-slide set. The remaining issue is a local representation/target-capacity limitation, not a global coordinate or Feature-file failure.

Do not start full 195/57/29 training from this 12-slide result. Do not apply the finer Grid globally without a new design and validation. A future repair must explicitly address multiple TLS centers falling into one FCOS Cell, or exclude such cases from an overfit acceptance test with a documented data-resolution rationale; it must not be solved by changing the evaluation threshold.

## Artifacts

- 1-slide pass: `experiments/fcos_adapter_repair_v1/round1_masked_background/`
- 4-slide pass: `experiments/fcos_adapter_repair_v1/four_slide_overfit_20261119/round1_initial_r2/`
- 12-slide round1: `experiments/fcos_adapter_repair_v1/twelve_slide_overfit_20261119/round1_initial/`
- single-slide raw probe: `experiments/fcos_adapter_repair_v1/twelve_slide_overfit_20261119/single_slide_probe_PA2019155-23-24/`
- minimum-target probe: `experiments/fcos_adapter_repair_v1/twelve_slide_overfit_20261119/single_slide_probe_target2_PA2019155-23-24/`
- finer-grid probe: `experiments/fcos_adapter_repair_v1/twelve_slide_overfit_20261119/single_slide_probe_finer_grid_PA2019155-23-24/`
