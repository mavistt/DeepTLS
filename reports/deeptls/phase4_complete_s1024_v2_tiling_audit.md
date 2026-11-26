# DeepTLS Phase 4 - Raw WSI RGB Tile Plan Audit

Audit time (UTC): 2026-11-26T15:03:19.210809+00:00
Status: **PASS_WITH_LIMITATION**

## Scope

Old project was read only: /data2/lyt/TLS_Detection_Starter. The tile manifest and samples are written only below /data2/lyt/TLS_Detection_Starter/DeepTLS.
This phase creates a raw-WSI annotation-centered RGB tile plan. It does not reuse the legacy H5 tissue grid, H-Optimus embeddings, or silent all-white read fallback.

## Results

- WSI: **281**; TLS annotations: **2878**.
- Unique positive-centered RGB tiles: **2877**; tile-to-instance map rows: **2928**.
- Instance set coverage: **2878/2878** (1.000000).
- Split tile counts: **{'train': 2047, 'val': 549, 'test': 281}**; split instance counts: **{'train': 2087, 'val': 556, 'test': 285}**.
- Tile anchor policies: **{'bbox_center': 1879, 'polygon_vertex_fallback': 998}**.
- Polygons crossing a tile boundary: **2789** annotations; original points remain preserved and translated.
- RGB sample reads: **32/32**.

## Explicit reader policy

The reader clips every request to the WSI intersection, reads that intersection with Aslide, then pastes it into a fixed RGB canvas with the configured pad value. A read failure raises an error; it is never silently replaced by an all-white tile.

## Limitations

- This is a positive/annotation-centered plan, not yet a full detector sampler with validated negatives.
- Tile size and padding are explicit experiment settings, not paper-recovered parameters.
- Polygon clipping and instance-mask rasterization are the next target-building gate.
- Cell-level ground truth remains NOT FOUND.

## Outputs

- /data2/lyt/TLS_Detection_Starter/DeepTLS/data/manifests/deeptls/deeptls_rgb_tile_complete_s1024_v2_manifest.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/data/manifests/deeptls/deeptls_rgb_tile_complete_s1024_v2_annotation_map.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase4_complete_s1024_v2_summary.json
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase4_complete_s1024_v2_rgb_tile_samples.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase4_complete_s1024_v2_rgb_tile_samples

## Conclusion

**PASS_WITH_LIMITATION** - raw-WSI RGB positive tile planning and instance coverage are validated; negative sampling and mask-target clipping remain later gates.
