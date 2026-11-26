# DeepTLS Phase 5 — Overfit sanity

- Status: **FAIL_OVERFIT_SANITY**
- Train-only WSI: `PA2235921-13-14`; positive tiles: 16; steps: 64
- Loss: `3.532381` → `2.350729`; drop ratio: `0.335`
- Mask-IoU≥0.5 recovery: 8/16; by class: {'1': {'instance_count': 9, 'recovered_count': 8}, '2': {'instance_count': 7, 'recovered_count': 0}}
- Device: `cuda:0`; weights requested: **True**; weights SHA256: `73cbd0190fcbe3ba339921fbce2c3a0b6bb9126c9a133c85e43a2a8e060a109e`

This test validates the optimizer/data/model loop on a small train-only positive subset. It does not establish paper-matched architecture, pretraining, or test performance.
