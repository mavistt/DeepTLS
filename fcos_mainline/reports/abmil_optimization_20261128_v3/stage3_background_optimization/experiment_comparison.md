# TLS Candidate-level ABMIL Stage 3 comparison

This report continues the FCOS mainline with frozen Single E11 FCOS and unchanged Gated ABMIL architecture.

## Validation comparison (Uncertain excluded)

| Model | Macro F1 | BG Recall | BG F1 | Primary Recall | Secondary Recall | Best Epoch |
|---|---:|---:|---:|---:|---:|---:|
| Stage 1 | 0.6154 | 0.4196 | 0.5661 | 0.8366 | 0.8214 | 19 |
| Stage 2 | 0.6235 | 0.4373 | 0.5830 | 0.8464 | 0.8036 | 14 |
| Stage 3A | 0.6272 | 0.4804 | 0.6064 | 0.8039 | 0.7738 | 2 |
| Stage 3B | 0.6235 | 0.4373 | 0.5830 | 0.8464 | 0.8036 | 0 |

Final model selected: **Stage 2**.

## Stage 3B hard-negative audit

- `stage2_checkpoint`: `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/abmil_optimization_20261128_v3/stage2_bag_augmentation/checkpoints/best.pt`
- `stage2_epoch`: `14`
- `train_background_records`: `1047`
- `misclassified_background_before_roi_audit`: `170`
- `roi_contamination_excluded`: `55`
- `hard_negative_pool`: `115`
- `target_fraction_of_background_budget`: `0.25`
- `per_slide_cap`: `8`
- `selected_slide_count`: `60`

## Final Test candidate-level ABMIL

- Test is the fixed historical 29-WSI test split reused from the previous FCOS/ABMIL evaluation; it is not a new independent cohort.
- Selected model: `Stage 2`
- Macro F1: `0.5544`
- Accuracy: `0.5549`
- Balanced Accuracy: `0.7036`
- True TLS typing accuracy: `0.8439`
- Conditional Primary/Secondary typing accuracy after excluding predicted Background: `0.9331`
- Confusion matrix BG/Primary/Secondary: `[[261, 238, 135], [26, 163, 8], [4, 11, 102]]`

## Final Test full FCOS + ABMIL system

- `threshold`: `0.25`
- `tp`: `174`
- `fp`: `285`
- `fn`: `107`
- `precision`: `0.3790849673202614`
- `recall`: `0.6192170818505338`
- `f1`: `0.47027027027027024`
- `primary_f1`: `0.49504950495049505`
- `secondary_f1`: `0.4170212765957446`
- `primary_count_mae`: `4.103448275862069`
- `secondary_count_mae`: `3.5517241379310347`
- `total_count_mae`: `7.310344827586207`
- `joint_count_exact_accuracy`: `0.034482758620689655`
- `fp_per_wsi`: `9.827586206896552`

## Decision

- Stage 3A and Stage 3B were initialized independently from Stage 2 best Epoch 14.
- Selection used Validation only. Test was opened once after the final model and threshold were frozen.
- If Stage 3 does not improve background rejection without materially reducing TLS recalls, retain Stage 2 and move on to FCOS high-recall optimization.
