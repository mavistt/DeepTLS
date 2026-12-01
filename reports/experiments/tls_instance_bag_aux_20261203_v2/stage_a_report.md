# Stage A — Train-only instance target audit

- Decision: **PASS_WITH_WARNINGS**
- Binary training rows: **5632**; positive/background = **3019 / 2613**.
- WP50 conservative real-FCOS weak pool: **395 rows**, **323 unique GT**.
- Combined audited unique Bags: **6027**.
- Train GT total / covered by the combined positive pool: **2048 / 1820**; uncovered GT: **228** (coverage limitation, not an index error).
- Supported positive Bags / ambiguous positive Bags: **3188 / 226**.
- Supervised positive Patch targets: **46114**; safe negative Patch targets: **144868**; ignored: **190811**.

## Rules

- Positive Patch coverage >= 0.25 uses the physical Polygon coverage as a soft target.
- Partial overlap, positive Bags without target overlap, and ambiguous multi-GT positive Bags do not receive instance loss.
- Clean Background Patches are negative with instance weight 0.25; Polygon-overlapping Background Bags are ignored for instance loss.
- The 0.50 dominance rule is preserved: if the largest other-GT footprint area is at least 0.50 of the target area, the positive Bag is instance-ambiguous.

## Data-quality decision

- All audited Bag indices are checked against Train H5 coordinate rows.
- Split V2 checks use only Train/Validation metadata; Validation/Test Features, GT, and candidates are not loaded.
- This is a geometric proxy audit, not a histological purity claim.
