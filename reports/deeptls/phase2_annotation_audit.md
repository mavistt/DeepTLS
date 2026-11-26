# DeepTLS Phase 2 — Raw XML Schema / Polygon Geometry Audit

Audit time (UTC): 2026-11-26T09:26:37.584145+00:00
Status: **PASS_WITH_LIMITATION**

## Scope

Old project was read only: `/data2/lyt/TLS_Detection_Starter`.
Independent outputs were written only below: `/data2/lyt/TLS_Detection_Starter/DeepTLS`.
The parser keeps each XML point contour and derives bbox extrema only for diagnostics; it does not create rectangular pseudo-masks or cell labels.

## Confirmed XML schema

- XML files: **562**; empty XML files: **167**.
- Root tags: `{'annotation': 562}`.
- Object structure: `object -> name + bndbox -> point -> x/y`.
- Raw object records: **2878**; valid polygon records: **2878**.
- Raw labels: `{'Primary TLS': 2179, 'Secondary TLS': 699}`.
- Object attribute names: `NOT FOUND`.
- Explicit instance identifier fields: `NOT FOUND`.

## Reconciliation

- Phase 1 WSI class-count mismatches: **0**.
- Independent parser vs old annotation manifest canonical point multiset: **MATCH**.
- The independent fingerprint includes a documented label+point payload and is not required to equal the old project's opaque `Fingerprint` hash: **different / not used as a failure**.
- Exact duplicate fingerprint groups: **0** groups / **0** records.
- Positive bbox-overlap pairs: **150**; bbox IoU >= 0.5 pairs: **6** (diagnostic only; not a claim that polygons overlap).
- Records with any bbox side <=64 px: **0**; both sides <=64 px: **0**.
- Records touching or outside known WSI bounds: **0**.

## Ground-truth availability

- TLS-level polygon-like contours: **FOUND** for the parsed Primary/Secondary TLS objects.
- Cell-level labels for tumor cells / lymphocytes / other cells: **NOT FOUND** in the raw XML audit. Cell Mask R-CNN training cannot be declared reproducible from these files alone.
- Explicit TLS instance IDs: **NOT FOUND**; source XML, object index, and polygon fingerprint are kept for traceability.

## Visual audit

- Requested overlays: 20; selected: 20; successfully rendered: 20; failures: 0.
- Overlay directory: `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase2_overlays`.

## Limitations / next gate

- The XML wrapper is named `bndbox`, but its child points form polygon-like contours; rectangular bbox conversion is explicitly not used as a replacement mask.
- Cell-level GT is absent from the discovered XML labels. The next implementation gate may proceed with TLS-level geometry and RGB/WSI alignment, but Cell Mask R-CNN must remain marked incomplete unless an independently verified cell annotation source is found.
- Patient metadata is unavailable, so the historical filename-prefix split grouping remains provisional as recorded in Phase 1.

## Outputs

- `/data2/lyt/TLS_Detection_Starter/DeepTLS/data/manifests/deeptls/deeptls_annotation_records.csv`
- `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/annotation_exceptions.csv`
- `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase2_overlap_pairs.csv`
- `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase2_summary.json`
- `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase2_overlays`

## Conclusion

**PASS_WITH_LIMITATION** — raw TLS contour parsing and reconciliation are complete, with the cell-level supervision limitation explicitly preserved.
