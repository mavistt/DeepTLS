# DeepTLS Phase 4 - Polygon Clip / Mask Target Audit

Audit time (UTC): 2026-11-27T15:52:42.703799+00:00
Status: **PASS_WITH_LIMITATION**

## Results

- Input tile-to-instance rows: **3139**; output target rows: **3139**.
- Target status counts: **{'FULLY_INSIDE': 1142, 'CLIPPED': 1997}**.
- Sample instance masks: **10/10** non-empty.
- Original polygon points are preserved alongside clipped tile-local points.
- Visible boxes are derived from clipped polygons only as Mask R-CNN target metadata; they do not replace the mask.

## Limitations

- This validates target geometry and on-demand rasterization, not detector training or model accuracy.
- Cell-level ground truth remains NOT FOUND.

## Outputs

- /data2/lyt/TLS_Detection_Starter/DeepTLS/data/manifests/deeptls/deeptls_rgb_tile_s2048_target_map.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase4_s2048_mask_target_summary.json
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase4_s2048_mask_target_exceptions.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase4_s2048_mask_samples

## Conclusion

**PASS_WITH_LIMITATION** - polygon clipping and mask rasterization are validated for the raw-WSI positive tile plan.
