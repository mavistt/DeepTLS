# Route A candidate interface

Use `final_candidate_manifest.csv` as the frozen Validation interface. The detector is Joint FCOS Epoch 4 (`/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/route_a_joint_fcos_20261129/checkpoints/best.pt`), with native score threshold 0.0, internal NMS IoU 0.60, internal cap 100, and final Top100.

The manifest preserves Level-0 boxes, native scores, detector rank, source, and the exact bag patch indices. Bag construction expands the ROI by 0.5x its width/height and falls back to the nearest at most 8 patch centers only when the expanded ROI is empty. Train/Val matching fields are evaluation-only and must not be used for inference filtering.

Validation audit: Recall=0.894353, effective Bag Recall=0.894353, candidates/WSI=34.46, FP/WSI=25.84.
