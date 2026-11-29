# Final Recommendation

1. Keep Centerness in the inference score. F0 joint ranking beats Classification-only ranking at fixed NMS-free budgets.

2. Do not retrain FCOS yet. The classification head has strong local separation, the centerness head is imperfect but useful, and threshold relaxation gives a measurable recall gain without another Forward.

3. Use Validation-only operating-point candidates:

- Sensitivity-first: `F0_joint_thr010_topk1000_nms060_cap100` — Polygon Recall 0.848816029143898, IoU50 0.6211293260473588, FP/WSI 89.63157894736842.
- Lower-FP compromise: `F2_weighted_thr010_topk1000_nms060_cap100` — Polygon Recall 0.8378870673952641, IoU50 0.6138433515482696, FP/WSI 54.8421052631579.

4. Fix an explicit FP/WSI budget before selecting one operating point. Do not tune this on Test.

5. Only if the acceptable FP/WSI budget rejects both points should the next step be one targeted FCOS Pilot, chosen from the dominant raw localization/Train→Val classification gap. Do not launch multiple Head configurations.
