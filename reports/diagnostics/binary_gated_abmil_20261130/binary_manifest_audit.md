# Binary Gated ABMIL Manifest Audit

## Frozen scope

- Train-only Split V2 construction; Validation and Test were not used to build labels.
- FCOS, H-Optimus Features, Coordinates and the original Region-Augmented Manifest remain unchanged.
- Candidate center location was not required to be inside a Polygon for cross-class Positive recovery.

## Counts

- Original rows: **6769**
- Binary training rows: **5632**
- TLS: **3019**; Background: **2613**; Ignore: **1137**
- Recovered cross-class ambiguous Positive: **87**
- Contaminated Background excluded: **319**
- Unique Positive GT: **1601**

## Rules

- Positive support gate: target polygon patch count >= 3 and target polygon patch ratio >= 0.090909.
- Cross-class ambiguity is ignored for Binary TLS/Background when the Positive support gate passes.
- Background is excluded if any Bag patch center lies inside any annotated TLS Polygon; center-outside alone is insufficient.
- Uncertain backgrounds and support-failing Positives remain in the manifest as Ignore and do not enter supervision.

## Decision

- **PASS WITH WARNINGS**: the binary manifest is structurally ready if all downstream Bag index checks pass. The recovered positives and contaminated-background counts must be included in the training provenance.
