# DeepTLS Phase 5 — Overfit sanity

- Status: **FAIL_OVERFIT_SANITY**
- Train-only WSI: `PA2235921-13-14`; positive tiles: 16; steps: 128
- Loss: `3.343473` → `2.208277`; drop ratio: `0.340`
- Mask-IoU≥0.5 recovery: 0/16; by class: {'1': {'instance_count': 9, 'recovered_count': 0}, '2': {'instance_count': 7, 'recovered_count': 0}}
- Device: `cuda:0`; weights downloaded: **False**

This test validates the optimizer/data/model loop on a small train-only positive subset. It does not establish paper-matched architecture, pretraining, or test performance.
