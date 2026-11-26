# DeepTLS Phase 3 - WSI / Coordinate / Feature Alignment Audit

Audit time (UTC): 2026-11-26T09:55:23.820184+00:00
Status: **PASS_WITH_LIMITATION**

## Scope

Old project was read only: /data2/lyt/TLS_Detection_Starter. Outputs are below /data2/lyt/TLS_Detection_Starter/DeepTLS.
This phase checks raw WSI links, H5 coordinate semantics, PT/H5 row alignment, WSI dimensions, and RGB patch reads. PT features are not used as RGB input.

## Confirmed old implementation paths

- WSI reader: /data2/lyt/TLS_Detection_Starter/third_party/PrePATH/wsi_core/WholeSlideImage.py; it wraps Aslide.Slide and read_region.
- H5 patch reader: /data2/lyt/TLS_Detection_Starter/third_party/PrePATH/datasets/dataset_h5.py; it reads coords, patch_level, patch_size and calls read_region.
- Feature loader: /data2/lyt/TLS_Detection_Starter/src/tlsdet/feature_io.py; it documents level-0 upper-left coordinates and checks PT/H5 row equality.

## Results

- Authoritative WSI count: **281**; split V2: {'train': 195, 'val': 57, 'test': 29}.
- Aslide import: **PASS**; raw WSI opened: **281/281**.
- Raw WSI dimensions matched Phase 1: **281/281**.
- H5 level dimensions matched raw WSI: **281/281**.
- PT feature rows matched H5 coordinate rows: **281/281**; feature dims: {'1536': 281}.
- Strict full-patch bounds: **223/281**; among 58 edge-overflow slides, 22 read fixed-size directly and 36 require explicit crop-and-pad.
- H5 patch levels: {'0': 281}; patch sizes: {'1024': 140, '512': 141}; downsample: {'(1, 1)': 281}.
- Annotation centers inside at least one sampled patch: **2720/2878** (0.9451007644197359).
- RGB patch samples rendered via Aslide: **20/20**.

## RGB input gate

The direct RGB route is structurally supported for the Phase 1 snapshot when reading the linked raw WSI with the existing Aslide reader. The H5/PT artifacts remain legacy feature artifacts and are used here only for alignment checks.
The Phase 3 patch PNGs draw Phase 2 TLS contours in the same level-0 coordinate frame used by read_region. This validates coordinate-frame compatibility for the sampled RGB patches, not model correctness or cell-level supervision.

## Limitations

- Cell-level ground truth is still NOT FOUND, so Cell Mask R-CNN supervision is incomplete.
- Patient metadata is unavailable; the historical filename-prefix split grouping remains provisional.
- Proprietary WSI reading depends on the existing Aslide installation; no dependency was installed.

## Outputs

- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase3_slide_alignment.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase3_alignment_exceptions.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase3_patch_samples.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase3_patch_sample_exceptions.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase3_summary.json
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase3_patch_samples

## Conclusion

**PASS_WITH_LIMITATION** - RGB WSI access and coordinate-frame alignment are verified for the authoritative snapshot; model and cell-label gates remain later work.

## Follow-up resolution

Strict full-patch bounds identified 58 edge-overflow slides. The follow-up tested one overflow coordinate per slide: 22 returned the requested fixed size directly, while 36 required an in-WSI clipped read that succeeded. All tested origins remained inside the WSI. DeepTLS must make the crop-and-pad policy explicit; it must not inherit the old all-white exception fallback.

The legacy H5 tissue grid covers 2720/2878 annotation centers. The 158 uncovered centers are preserved in phase3_uncovered_annotation_centers.csv; RGB tiling must use raw WSI coverage rather than silently inheriting this old feature-grid omission.
