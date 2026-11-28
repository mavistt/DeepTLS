# Pilot Configuration Selection

- Status: **PILOT_SELECTION_ONLY**
- Rule: maximize Val Box Recall@0.5, then Mask Recall@0.5, Precision@0.5, F1; Test untouched

1. `stage3_sampling_wsi_balanced_s1024_i512_pilot`: Box Recall `0.9406`; Mask Recall `0.6313`; Precision `0.3932`
2. `stage1_natural_epoch_baseline_s1024_i512`: Box Recall `0.9155`; Mask Recall `0.5989`; Precision `0.6445`
3. `stage4_aug_flip_rotate_color_s1024_i512_pilot`: Box Recall `0.8993`; Mask Recall `0.6367`; Precision `0.8757`
4. `stage3_sampling_size_aware_s1024_i512_pilot`: Box Recall `0.8975`; Mask Recall `0.6295`; Precision `0.9089`
5. `stage3_sampling_hard_example_s1024_i512_pilot`: Box Recall `0.8040`; Mask Recall `0.6313`; Precision `0.8947`
6. `stage2_scale_s2048_i1024_natural_pilot`: Box Recall `0.7273`; Mask Recall `0.5673`; Precision `0.4911`

This is a pilot gate, not a final model selection. Test remains frozen.
