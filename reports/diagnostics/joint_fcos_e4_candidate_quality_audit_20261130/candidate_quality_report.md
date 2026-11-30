# Joint FCOS E4 Candidate Quality Audit Extension

## Scope and controls

- Validation only: 57 WSI, 549 GT, frozen Joint FCOS E4, no training, no Test, no Feature extraction.
- Reused the previous E4 audit candidate table, raw candidate cache, H5 coordinates and the actual M1 training candidate manifest.
- Size bins reuse the historical relative-to-patch rule: Small `<1.5`, Medium `1.5–3.0`, Large `>3.0` for `max(GT width,height)/patch_size`. Small has only 2 GT, so it is descriptive only.
- Formal IoU is computed only from the official greedy one-to-one matched candidate. The nearby high-score candidate is reported separately.

## Q1 — Center hit versus true box localization

Formal one-to-one FCOS match: 491/549 = 0.8944.

Among all 549 GT, formal IoU50 = 336/549 = 0.6120; formal IoU75 = 80/549 = 0.1457.

Conditioned on formal center matches, IoU50 = 0.6843; IoU75 = 0.1629. Mean formal center distance = 441.06 Level-0 pixels, mean normalized by GT diagonal = 0.128.

Formal localization by size: `{"Small": {"n": 2, "iou50": 0.0, "iou75": 0.0, "match": 0.5}, "Medium": {"n": 151, "iou50": 0.4503311258278146, "iou75": 0.026490066225165563, "match": 0.8543046357615894}, "Large": {"n": 396, "iou50": 0.6767676767676768, "iou75": 0.1919191919191919, "match": 0.9116161616161617}}`. By Patch Size: `{"512": {"n": 376, "match": 0.8962765957446809, "iou50": 0.6090425531914894, "iou75": 0.1356382978723404}, "1024": {"n": 173, "match": 0.8901734104046243, "iou50": 0.6184971098265896, "iou75": 0.1676300578034682}}`. Small is too sparse for a strong claim; Medium/Large are the interpretable strata. Per-WSI values are in `localization_summary.csv`.

## Q2 — Which FCOS stage removes spatial candidates?

Per-GT stage survival is in `fcos_stage_survival.csv`; stage counts are summarized in `fcos_stage_slide_summary.csv`. Stage failure counts are `{'survives_spatially': 495, 'detections_per_img_cap': 10, 'topk_truncation_or_low_rank': 30, 'nms_suppression': 3, 'external_score_below_020': 11}`.

- Internal threshold is 0.0, so any loss here would be a true non-positive raw score; it is not the external 0.20 filter.
- Top-K is 1000 before NMS.
- NMS uses IoU 0.60.
- `detections_per_img=100` is applied after NMS.
- External score >=0.20 is applied after the internal cap in the frozen interface.
- Final Top-100 is then applied to externally retained candidates; because the internal cap is already 100, this is normally non-binding, but it is recorded explicitly.

The report distinguishes low-score filtering, Top-K truncation, NMS suppression and cap loss. NMS suppressor IDs are retained where identifiable.

## Q3 — Bag composition

`roi_patch_composition.csv` contains raw BBox, expanded ROI, patch-center coordinates, target/any-GT polygon and BBox counts, context counts, shared-patch ratio and other-GT coverage. These are geometric proxy measures only; they are not histological purity.

Across candidates: Bag size min/median/mean/p90/max = 4/49.0/72.9/167.0/605. Candidates with any other GT BBox represented in their Bag: 466/1964. Among positive candidates, target-polygon patches mean/median = 20.54/10.0; positive Bags covering another GT BBox = 231/779.

## Q4 — Does M1 training cover detector localization error?

The actual M1 train manifest contains 5012 bags: Primary 1965, Secondary 733, Background 2314. FCOS positive bags = 2439; GT-assisted positives = 259; safe Background = 2314.

This is partial coverage: FCOS positive bags preserve real detector geometry; among 2439 selected FCOS-positive Bags, IoU50=0.8040, IoU75=0.3665, median IoU=0.6792. The 259 GT-assisted bags provide recall rescue but are GT-centered and do not systematically sample every real FCOS box offset/shape error. The extension output should be used to decide whether jitter is needed; it does not imply that GT-centered positives are equivalent to detector proposals.

## Q5 — Sampling design implication

Evidence-supported design, not a training run:

1. GT-centered random sampling: sample at unique-GT level, with 1–2 centers per GT; retain both a centered ROI and a small number of offsets that keep target support in the ROI.
2. Jitter: use target-size-aware offsets, e.g. a bounded fraction of patch size and reject samples that lose target polygon support. Do not use unrestricted jitter for Small TLS.
3. Random Background: use safe background only, with hard-background quota; exclude uncertain and ROI-overlap candidates from ordinary negatives. Start around 1–2 safe negatives per positive Bag, then validate Background recall at matched TLS retention.

## Q6 — Secondary sampling

True Train GT counts are Primary=1555, Secondary=493, ratio P:S=3.154. Selected train Bags are Primary=1965, Secondary=733, ratio P:S=2.681. Selected Bags per unique GT are Primary=1.264, Secondary=1.487.

Therefore Secondary is already represented by more Bags per GT than Primary in the current M1 list. Do not add aggressive Secondary oversampling blindly. If conditional Secondary recall is lower, use unique-GT-level class-balanced minibatches (temporarily 1:1 P:S, or cap P:S near 2:1), not WSI duplication and not repeated copies of the same GT.

## Final evidence status

- Verified by source/code: FCOS stage order, thresholds, NMS and Bag construction.
- Verified by this experiment: formal IoU, stage survival, patch geometry composition and M1 train distribution.
- Geometric proxy only: polygon/BBox patch counts, context counts and shared-patch ratio.
- Not established here: histological purity, causal benefit of a particular jitter magnitude, or whether Secondary oversampling improves final WSI counting.
