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

Phase 4 entry point:

```text
scripts/deeptls/build_rgb_tile_manifest.py
```

Generated reports and manifests are under `reports/deeptls/` and
`data/manifests/deeptls/`. Cell Mask R-CNN supervision remains incomplete until
an independently verified cell-level annotation source is found.

