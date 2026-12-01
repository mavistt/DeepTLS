# Stage B — Corrected matched optimizer-step smoke test

- Decision: **PASS**
- Same WP50 row and augmentation signatures: `92be9d74a673bb1cb513b1aca361dbf796385245a2777ea011fee718900684af` / `5e848c6bfe4a3546dced757289a5de983b5b0d397f99652bbef8ad34e87f22cc`.
- Batch: **64 Bags**, **2833 Patch rows**, weak Bags: **1**.
- Corrected Instance denominator: supervised Patch count; safe-negative weight 0.25 is not cancelled.
- Features, targets, weights and masks use the same selected Patch positions.
- Control instance head stayed unchanged; treatment instance head updated.
- No checkpoint was written and Validation/Test was not loaded.
