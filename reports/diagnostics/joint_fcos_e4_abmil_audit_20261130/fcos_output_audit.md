# FCOS Output Audit

## Source-confirmed implementation

- E4 model class: `SingleClassTLSFCOS -> ScaleConditionedSupportAwareAdapterRepairFCOS -> SupportAwareAdapterRepairFCOS`.
- Input: H-Optimus 1536-D feature, projection to 128-D, mean scatter plus validity mask, one appended physical-scale channel, stride-1 FeatureGridFPN, one foreground class.
- The head returns one classification logit, four box regression values and one centerness logit per valid/invalid grid cell. It does not distinguish Primary from Secondary.
- Joint score is `sqrt(sigmoid(classification_logit) * sigmoid(centerness_logit))`.
- For each level: remove scores `<= score_thresh`, keep top `topk_candidates=1000`, decode boxes, clip boxes, class-aware batched NMS with IoU `0.60`, then keep `detections_per_img=100`.
- Candidate interface then applies external native score `>=0.20` and final Top-100. The frozen manifest has 1964 rows.
- Coordinates in the manifest and audit are Level-0 coordinates; decoded grid boxes are multiplied by the physical stride (patch size) before export.

## Raw head recovery

Raw class probability, centerness probability, logits, validity-cell flag and recomputed joint score were recovered in one pure-inference pass per Validation WSI and aligned to frozen manifest candidates. Alignment summary: `[]`.

The persisted `fcos_val_predictions.json` contains boxes, joint scores and labels only; raw head terms were therefore not read from cache but recomputed from the exact E4 checkpoint. No value was inferred by algebra from a rounded score.

## Candidate label vs detection matching

- Detection matching: greedy score order, class-agnostic, one-to-one, center distance `<= 2 x patch_size`.
- Candidate label: center inside XML polygon => Primary/Secondary; otherwise within the source uncertain radius around a GT bbox => uncertain background; otherwise background. Expanded ROI overlap is separately marked `duplicate_or_roi_overlap`.
- These two rules are intentionally kept separate in `candidate_audit.csv`.
