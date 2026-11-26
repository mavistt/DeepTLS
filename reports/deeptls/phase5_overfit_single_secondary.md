# DeepTLS Phase 5 — Overfit sanity

- Status: **PASS_WITH_LIMITATION**
- Train-only WSI: `1`; positive tiles: 1; steps: 128
- Loss: `4.961216` → `0.106589`; drop ratio: `0.979`
- Mask-IoU≥0.5 recovery: 1/1; by class: {'2': {'instance_count': 1, 'recovered_count': 1}}
- Device: `cuda:0`; weights downloaded: **False**

This test validates the optimizer/data/model loop on a small train-only positive subset. It does not establish paper-matched architecture, pretraining, or test performance.
