# DeepTLS

Independent reproduction workspace for the TLS architecture described in the
provided manuscript and reproduction specification.

The repository is intentionally isolated from the legacy project. The old
project is used as a read-only source of the authoritative Split V2 manifest,
raw WSI links, XML annotations, and historical feature artifacts.

Current branch: `reproduction/phase1-manifest`

Completed gates:

- Phase 0: repository/environment audit.
- Phase 1: authoritative 281-WSI Split V2 and artifact manifest.
- Phase 2: raw XML polygon/schema audit; TLS polygons found, cell-level GT not found.
- Phase 3: raw WSI / H5 coordinate / PT row alignment audit. RGB reads use the
  existing Aslide backend; legacy H5 tissue-grid coverage is 2720/2878 TLS
  centers, so it is not reused as the RGB sampling universe.
- Phase 4: raw-WSI RGB tile manifest and explicit crop/pad reader. Tile size and
  padding are experimental settings, not paper claims.
- Phase 4 follow-up: candidate tile-size coverage shows 1024-level0 tiles keep
  only 4.83% of TLS bboxes whole, while 8192-level0 keeps 95.62%. An isolated
  8192 manifest/target map is generated without overwriting the 1024 baseline.
- Complete-target follow-up: `deeptls_rgb_tile_complete_s1024_v2` assigns every
  PASS XML polygon whose actual clipped area intersects each tile. It contains
  2,928 tile-instance exposures across 2,877 tiles; an independent audit has
  zero missing, extra, split, or empty-geometry errors. This is completeness
  relative to current PASS XML, not pathologist-verified WSI completeness.
- Resolution/sampling audits: object geometry, physical metadata, and
  train-only Natural/Balanced-40/Balanced-50 exposure reports are generated.
- Phase 5: official torchvision `maskrcnn_resnet50_fpn_v2` smoke and GPU
  benchmark pass. FP32 and AMP pass at model inputs 512/768/1024/1280 on the
  audited tile. The multi-WSI overfit gate fails: the unbalanced diagnostic
  recovers Primary 11/12 and Secondary 0/4; a strictly class-balanced
  diagnostic improves to Primary 7/9 and Secondary 5/8, but remains below the
  95% per-class gate.

Phase 4 entry point:

```text
scripts/deeptls/build_rgb_tile_manifest.py
```

Generated reports and manifests are under `reports/deeptls/` and
`data/manifests/deeptls/`. Cell Mask R-CNN supervision remains incomplete until
an independently verified cell-level annotation source is found.

Phase 5 entry point:

```text
scripts/deeptls/smoke_maskrcnn.py
```

The smoke report is `reports/deeptls/phase5_maskrcnn_smoke.md` and its machine-
readable companion is `reports/deeptls/phase5_maskrcnn_smoke.json`. This does
not establish the paper's undisclosed training recipe, Swin/SENet fusion, or
reported accuracy. The official COCO checkpoint used in the overfit diagnostic
is recorded with URL and SHA256 in the corresponding `phase5_overfit_*` report;
only the TLS box/mask heads were newly initialized.

Phase 6 has not started: Pilot/full training and formal WSI-level counting are
blocked by the failed multi-WSI overfit gate and the absence of pathologist-
verified negative/completeness labels. Cell-level GT is still `NOT FOUND`, so
Cell Mask R-CNN remains blocked. No optimizer checkpoint or GitHub push was
created by the current completion pass.

