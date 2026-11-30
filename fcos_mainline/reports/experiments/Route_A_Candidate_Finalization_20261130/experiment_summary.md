# Route A candidate finalization

- Joint FCOS source: commit `98f6c83`, best Epoch 4. One Validation Forward was required because no Route A prediction cache existed. Test was not used.
- RPN source: existing `val_predictions_epoch_05.json`, commit `a612309`; no new RPN forward.
- Final frozen choice: Joint FCOS external score threshold 0.20 + Top100; model-internal score threshold 0.0, internal NMS IoU 0.60, internal pre-NMS TopK 1000, final cap 100.
- Final Validation Recall: `0.894353`; effective Bag Recall: `0.894353`; FP/WSI: `25.84`; candidates/WSI: `34.46`.
- RPN and fusion comparisons are in `fusion_comparison.csv`; complementarity is in `fcos_rpn_complementarity.csv`. Fusion is not frozen unless it beats FCOS at the same cost and recall.
- Raw per-location logits were not persisted by the original FCOS API, so the stagewise audit explicitly labels the unobservable raw stage and reports all observable threshold/TopK losses.


Final selection note: external score threshold 0.20 + Top100 was frozen because it retains >=89% one-to-one Recall while reducing candidate cost. Coverage macro Recall=0.940005.
