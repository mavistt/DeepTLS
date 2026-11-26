# DeepTLS Phase 5 — Overfit sanity gate

Status: **FAIL_WITH_DIAGNOSTIC_LIMITATION**

The official torchvision `maskrcnn_resnet50_fpn_v2` model can execute the
raw-WSI/DataLoader/Polygon-target/optimizer loop. A single Secondary TLS tile
overfit recovered its instance at mask-IoU 0.9605. However, the required
multi-tile sanity remains incomplete:

- 16 train-only 1024-level0 tiles with random initialization: loss 3.3435 →
  final-window mean 1.2525, but only 1/16 instances recovered at mask-IoU≥0.5;
  Secondary was 0/7.
- 16 train-only tiles with the official COCO checkpoint and new 3-class TLS
  box/mask heads: loss 3.5324 → 2.3507, Primary 8/9 recovered, Secondary 0/7.
- The single-tile Secondary diagnostic passed, so the current evidence does
  not implicate the XML class mapping or Polygon rasterization alone.

The 1024 tile policy is also unsuitable as the default whole-instance plan:
only 139/2878 original bboxes fit inside the centered tile. The 8192 candidate
raises this planning coverage to 2752/2878 and passes its target geometry and
model smoke gates, but it has not yet passed a multi-tile overfit.

This gate is not promoted to Phase 6. See the machine-readable
`phase5_overfit_16tile_random_sgd_summary.json`,
`phase5_overfit_16tile_pretrained_summary.json`, and
`phase5_overfit_single_secondary_summary.json` reports for exact per-instance
evidence. Official COCO weight URL and SHA256 are recorded in the pretrained
report; no paper-matched DeepTLS weights are claimed.
