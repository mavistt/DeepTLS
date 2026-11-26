# DeepTLS Phase 3 Follow-up - Edge Padding and Legacy Grid Coverage

Status: **PASS_WITH_LIMITATION**

- Strict full-patch bounds: 223/281 slides.
- Edge-overflow slides: 58; fixed-size reads: 22; clip-required reads: 36; unrecoverable: 0.
- Legacy H5 tissue-grid center coverage: 0.945101; uncovered TLS centers: 158 across 75 slides.

Interpretation: all edge origins remain in bounds. Twenty-two slides return the requested shape directly; thirty-six DYQX slides require an in-WSI clipped read followed by an explicit DeepTLS padding policy. The 158 uncovered centers are a real limitation of the old H-Optimus tissue grid. DeepTLS RGB tiling must cover raw WSI annotations explicitly and must not silently reuse the old feature grid as the only sampling universe.

Outputs:
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase3_uncovered_annotation_centers.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase3_edge_padding_audit.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase3_uncovered_rgb_samples.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase3_uncovered_rgb_samples
