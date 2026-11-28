# DeepTLS Final Model Card

- Final selection status: **NOT_RUN**
- Candidate checkpoint: `/data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/stage1_checkpoints/stage1_natural_epoch_baseline_s1024_i512_best.pt`
- Architecture: `torchvision Mask R-CNN ResNet50-FPN v2`, single foreground class `TLS`.
- Validation threshold note: `Val max F1 threshold=0.3 from `score_threshold_analysis.csv`; Test untouched`.
- Test policy: Split V2 Test remains frozen and must only be evaluated after all configuration, threshold, and checkpoint choices are locked.
- WSI evaluation policy: independent grid inference, global Level-0 coordinates, tissue-aware tile filtering, and cross-tile box-IoU deduplication.

## Known limitations

- XML annotation completeness is currently **UNVERIFIED** (empty XML files are not verified negatives). WSI-level Recall, Precision, FROC, and count claims therefore remain provisional until expert confirmation.
- The current training/validation pool is annotation-bearing positive tiles; unlabeled tissue is not a verified negative pool.
- A model card is not a claim of clinical readiness.
