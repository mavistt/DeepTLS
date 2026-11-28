# DeepTLS Phase 4 - Polygon Clip / Mask Target Audit

Audit time (UTC): 2026-11-27T16:48:16.068675+00:00
Status: **PASS_WITH_LIMITATION**

## Results

- Input tile-to-instance rows: **3798**; output target rows: **3798**.
- Target status counts: **{'FULLY_INSIDE': 2252, 'CLIPPED': 1546}**.
- Sample instance masks: **18/18** non-empty.
- Original polygon points are preserved alongside clipped tile-local points.
- Visible boxes are derived from clipped polygons only as Mask R-CNN target metadata; they do not replace the mask.

## Limitations

- This validates target geometry and on-demand rasterization, not detector training or model accuracy.
- Cell-level ground truth remains NOT FOUND.

## Outputs

- /data2/lyt/TLS_Detection_Starter/DeepTLS/data/manifests/deeptls/deeptls_rgb_tile_s4096_target_map.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase4_s4096_mask_target_summary.json
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase4_s4096_mask_target_exceptions.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase4_s4096_mask_samples

## Conclusion

**PASS_WITH_LIMITATION** - polygon clipping and mask rasterization are validated for the raw-WSI positive tile plan.
