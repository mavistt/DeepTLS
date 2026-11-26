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
- Phase 4: annotation-centered raw-WSI RGB tile manifest and explicit crop/pad
  reader. Tile size and padding are experimental settings, not paper claims.
- Phase 4 follow-up: candidate tile-size coverage shows 1024-level0 tiles keep
  only 4.83% of TLS bboxes whole, while 8192-level0 keeps 95.62%. An isolated
  8192 manifest/target map is generated without overwriting the 1024 baseline.
- Phase 5: official torchvision `maskrcnn_resnet50_fpn_v2` smoke passes on both
  1024 and 8192 raw RGB inputs. The optimizer/data-loader overfit gate is not
  fully passed yet: a single Secondary TLS tile recovers, but the 16-tile
  multi-instance run still misses all Secondary instances. This is recorded as
  a diagnostic failure, not silently promoted to a pilot result.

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

Phase 6 has not started: the full pilot remains gated on a stable multi-tile
overfit and a finalized positive/negative sampling policy. Cell-level GT is
still `NOT FOUND`, so Cell Mask R-CNN remains blocked.

