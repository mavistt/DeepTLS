# Hard Negative + Instance Clustering Input Audit

- Branch: `experiments/hard-negative-instance-clustering-20261204`
- Train: 195 WSI; Validation: 57 WSI / 1964 candidates / 549 GT.
- Binary training rows: 5632; TLS: 3019; Background: 2613.
- WP50 conservative real weak rows: 395.
- Validation precondition: **PASS**.
- Input status: **PASS**.

## Frozen scope

FCOS, Features, Coordinates, candidate manifests and historical checkpoints are read-only. Test was not read. Validation predictions are evaluation-only and are never used for mining or training.

## Existing implementation finding

The historical `mine_hard_negatives()` only selected a Top-20% pool and mixed it at 25%; it did not implement the required 50/25/25 WSI-balanced stratified sampler, quarantine audit, or train-only pair-affinity clustering.
