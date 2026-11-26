# DeepTLS Phase 4 - Polygon Clip / Mask Target Audit

Audit time (UTC): 2026-11-26T10:41:34.062193+00:00
Status: **PASS_WITH_LIMITATION**

## Results

- Input tile-to-instance rows: **2878**; output target rows: **2878**.
- Target status counts: **{'CLIPPED': 2739, 'FULLY_INSIDE': 139}**.
- Sample instance masks: **24/24** non-empty.
- Original polygon points are preserved alongside clipped tile-local points.
- Visible boxes are derived from clipped polygons only as Mask R-CNN target metadata; they do not replace the mask.

## Limitations

- This validates target geometry and on-demand rasterization, not detector training or model accuracy.
- Cell-level ground truth remains NOT FOUND.

## Outputs

- /data2/lyt/TLS_Detection_Starter/DeepTLS/data/manifests/deeptls/deeptls_rgb_tile_target_map.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase4_mask_target_summary.json
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase4_mask_target_exceptions.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase4_mask_samples

## Conclusion

**PASS_WITH_LIMITATION** - polygon clipping and mask rasterization are validated for the raw-WSI positive tile plan.
