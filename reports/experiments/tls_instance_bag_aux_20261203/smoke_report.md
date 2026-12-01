# Stage B — Matched optimizer-step smoke test

- Decision: **PASS**
- Same WP50 sampled rows used by both arms: **yes**; signature `bf31179a25d0dab3a924ee238eb8885f1a225f61907c6434fbee90fe669a5c61`.
- Batch: **64 Bags**, **3127 Patch rows**.
- BAG_ONLY_CONTROL: Bag loss finite, encoder/classifier updated, instance head unchanged as expected.
- BAG_PLUS_INSTANCE: Bag loss and instance loss finite, encoder/classifier/instance head updated.
- No optimizer checkpoint was written; the step was discarded after the audit.
- Validation/Test data were not loaded.

The exact tensor shapes, losses, gradient checks, parameter deltas, and sampled rows are in `smoke_results.json` and `smoke_sampling.csv`.
