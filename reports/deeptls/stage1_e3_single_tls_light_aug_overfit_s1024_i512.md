# stage1_e3_single_tls_light_aug_overfit_s1024_i512

- Status: **PASS_WITH_LIMITATION**
- Mode/sampling: `overfit` / `Natural`
- Augmentation: `light` (synchronized flips + mild color jitter only)
- num_classes: `2` (background/TLS); source Primary/Secondary metadata preserved
- Loss: `1.793078` → `0.482998`
- Box Recall@0.5: `0.8125`; Mask Recall@0.5: `0.8125`
- Precision/F1/AP50/AP75: `0.8667` / `0.8387` / `0.8125` / `0.5676`
- Checkpoint: `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/stage1_checkpoints/stage1_e3_single_tls_light_aug_overfit_s1024_i512.pt`
