# stage2_scale_s2048_i1024_natural_pilot

- Status: **PASS_WITH_LIMITATION**
- Model: `Mask R-CNN ResNet50-FPN v2`; task mode: `single_tls` (background/TLS)
- Sampling: `Natural`; augmentation: `none`; epochs: `2`; input: `1024`
- Train/Val tiles: `2047` / `549`; train exposure rows: `2047`
- Best epoch: `1`; best Box Recall@0.5: `0.7273`
- Final Box/Mask Recall@0.5: `0.6987` / `0.5673`
- Final Precision/F1/AP50/AP75: `0.4911` / `0.5768` / `0.5363` / `0.2151`
- Cache: `/data2/lyt/TLS_Detection_Starter/DeepTLS/data/cache/rgb_s2048_v2`; cache required: `True`
- Epoch metrics: `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/stage2_scale_s2048_i1024_natural_pilot_epoch_metrics.csv`

## Limitations

- Current audited manifest is annotation-bearing positive tiles; unlabeled regions are not verified negatives.
- Validation and test remain original V2 pools; no test tuning was performed.
- Formal WSI-level precision/counting remains restricted by annotation completeness.
- This experiment does not start Swin/SENet or Cell Mask R-CNN.
