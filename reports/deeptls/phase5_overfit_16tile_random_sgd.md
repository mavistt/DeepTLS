# DeepTLS Phase 5 — Overfit sanity

- Status: **FAIL_OVERFIT_SANITY**
- Train-only WSI: `PA2235921-13-14`; positive tiles: 16; tile size: 1024; steps: 64
- Loss: `3.343473` → `1.252525`; drop ratio: `0.625`
- Mask-IoU≥0.5 recovery: 1/16; by class: {'1': {'instance_count': 9, 'recovered_count': 1}, '2': {'instance_count': 7, 'recovered_count': 0}}
- Device: `cuda:0`; weights requested: **False**; weights SHA256: `None`

This test validates the optimizer/data/model loop on a small train-only positive subset. It does not establish paper-matched architecture, pretraining, or test performance.
