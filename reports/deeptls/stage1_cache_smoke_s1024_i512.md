# stage1_cache_smoke_s1024_i512

- Status: **PASS_WITH_LIMITATION**
- Model: `Mask R-CNN ResNet50-FPN v2`; task mode: `single_tls` (background/TLS)
- Sampling: `Natural`; epochs: `1`; input: `512`
- Train/Val tiles: `4` / `4`; train exposure rows: `4`
- Best epoch: `1`; best Box Recall@0.5: `1.0000`
- Final Box/Mask Recall@0.5: `1.0000` / `0.5000`
- Final Precision/F1/AP50/AP75: `0.0952` / `0.1739` / `1.0000` / `0.7500`
- Cache: `/data2/lyt/TLS_Detection_Starter/DeepTLS/data/cache/rgb_s1024_v2`; cache required: `True`
- Epoch metrics: `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/stage1_cache_smoke_s1024_i512_epoch_metrics.csv`

## Limitations

- Current audited manifest is annotation-bearing positive tiles; unlabeled regions are not verified negatives.
- Validation and test remain original V2 pools; no test tuning was performed.
- Formal WSI-level precision/counting remains restricted by annotation completeness.
- This experiment does not start Swin/SENet or Cell Mask R-CNN.
