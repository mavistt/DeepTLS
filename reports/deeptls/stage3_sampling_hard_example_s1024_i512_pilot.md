# stage3_sampling_hard_example_s1024_i512_pilot

- Status: **PASS_WITH_LIMITATION**
- Model: `Mask R-CNN ResNet50-FPN v2`; task mode: `single_tls` (background/TLS)
- Sampling: `Hard-example`; augmentation: `none`; epochs: `2`; input: `512`
- Train/Val tiles: `2047` / `549`; train exposure rows: `2047`
- Best epoch: `1`; best Box Recall@0.5: `0.8040`
- Final Box/Mask Recall@0.5: `0.7338` / `0.6313`
- Final Precision/F1/AP50/AP75: `0.8947` / `0.8063` / `0.7101` / `0.4880`
- Cache: `/data2/lyt/TLS_Detection_Starter/DeepTLS/data/cache/rgb_s1024_v2`; cache required: `True`
- Epoch metrics: `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/stage3_sampling_hard_example_s1024_i512_pilot_epoch_metrics.csv`

## Limitations

- Current audited manifest is annotation-bearing positive tiles; unlabeled regions are not verified negatives.
- Validation and test remain original V2 pools; no test tuning was performed.
- Formal WSI-level precision/counting remains restricted by annotation completeness.
- This experiment does not start Swin/SENet or Cell Mask R-CNN.
