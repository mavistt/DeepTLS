# stage1_e2_single_tls_balanced40_pilot_s1024_i512

- Status: **PASS_WITH_LIMITATION**
- Mode/sampling: `pilot` / `Balanced-40`
- Augmentation: `none` (synchronized flips + mild color jitter only)
- num_classes: `2` (background/TLS); source Primary/Secondary metadata preserved
- Loss: `3.331593` → `0.950100`
- Box Recall@0.5: `0.6421`; Mask Recall@0.5: `0.6079`
- Precision/F1/AP50/AP75: `0.8460` / `0.7301` / `0.6317` / `0.4883`
- Checkpoint: `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/stage1_checkpoints/stage1_e2_single_tls_balanced40_pilot_s1024_i512.pt`
