# TLS Instance + Candidate Bag Auxiliary Supervision — Stage A/B Preflight

## Decision

**PASS WITH WARNINGS.** The target construction is geometrically and structurally valid, and both matched arms completed a real optimizer step. No full training was started and no checkpoint was written.

## Stage A: Train-only target audit

- Binary training rows: 5,632 (3,019 TLS / 2,613 Background).
- Historical WP50 conservative real-FCOS weak pool: 395 Bags covering 323 GT.
- Combined unique audited Bags: 6,027.
- Train GT total: 2,048; GT covered by the combined positive pool: 1,820; uncovered: 228.
- Supported positive Bags: 3,188; multi-GT ambiguous positive Bags excluded from instance loss: 226.
- Clean Background Bags: 2,526; Polygon-overlapping Background Bags ignored for instance loss: 87.
- Supervised positive Patch targets: 46,114; safe negative Patch targets: 144,868; ignored Patch rows: 190,811.
- No invalid Bag indices, missing target polygons, or support-threshold errors were found.

The 228 uncovered Train GT are a coverage limitation inherited from the current candidate pool, not a coordinate/index failure. They should not be silently treated as negative instances. The 358 GT-derived weak rows remain excluded from the matched WP50 pool, as required for this comparison.

## Stage B: Matched smoke

Both arms used the same deterministic WP50 sample signature, 64 Bags (32 TLS / 32 Background), 3,127 Patch rows, and one weak Bag.

| Arm | Instance weight | Bag loss | Instance loss | Total loss | Encoder/classifier updated | Instance head updated |
|---|---:|---:|---:|---:|---|---|
| BAG_ONLY_CONTROL | 0.0 | 0.6174 | 0.7383 (not included) | 0.6174 | Yes | No, expected |
| BAG_PLUS_INSTANCE | 0.1 | 0.6174 | 0.7383 | 0.6912 | Yes | Yes |

Both outputs were finite. Bag logits were `[64, 2]`; instance logits were `[3127]`; gradients were finite; gradient clipping at 10 succeeded. Features were loaded from the Train cache only, with one cached tensor per WSI in the process.

## Isolation

Split V2 checks passed for 195 Train and 57 Validation WSI: slide, case, and patient groups are disjoint. Validation/Test Features, GT, candidates, and predictions were not loaded. The Region checkpoint was used only to restore Encoder/Attention; its 3-class classifier was not transplanted into the binary model.

## Next step

The pipeline is ready for a Seed-42 matched training screen, but the 228-GT coverage warning must remain in the provenance. The next training comparison should be exactly the two arms above, with the same WP50 sampler and no additional Secondary oversampling. Do not use Validation FN/FP to fill the 228-GT gap.
