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

Stage 1 localization work is now recorded under `reports/deeptls/`:

- E0 stage-trace diagnosis and GT Box Oracle isolate RoI classification/score
  behavior as the dominant failure on the 16-tile diagnostic set; RPN
  post-NMS proposal recall at IoU 0.5 is already 1.0 at top-20.
- E1 single-class TLS (`num_classes=2`) Natural overfit and full-train
  exploratory Pilot are complete. E2 Natural/Balanced-40/Balanced-50
  comparisons and E3 light synchronized augmentation are complete at the
  recorded exploratory budgets.
- The machine-readable comparison is
  `reports/deeptls/localization_ablation_results.csv`; the consolidated
  interpretation is `reports/deeptls/localization_training_report.md`.
- An independent fixed-grid WSI inference path has passed a 2-tile smoke test;
  it does not use annotation-centered coordinates. Global WSI evaluation and
  counting remain `BLOCKED` because annotation completeness and verified
  negatives are not established.

Swin/SENet and Cell Mask R-CNN remain intentionally unstarted. Stage 1
checkpoints are indexed in `reports/deeptls/stage1_checkpoint_index.md`.
Changes are committed on this isolated branch only; no GitHub push was made.
