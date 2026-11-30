# TLS Detection iteration

All model selection remains Validation-only; Test is frozen. Both recall-first and balanced points are reported on the same fixed candidate pool.

| Method | Recall | Precision | F1 | FP/WSI | Count MAE |
|---|---:|---:|---:|---:|---:|
| recall_first: B6_wsi_balanced_ensemble box_nms_050 t=0.37 | 0.7049 | 0.4329 | 0.5364 | 8.89 | 7.42 |
| balanced: historical_ensemble box_nms_050 t=0.37 | 0.6885 | 0.4554 | 0.5482 | 7.93 | 6.51 |

## Controlled training
[
  {
    "method": "B0_control",
    "seed": 42,
    "epoch": 1,
    "loss": 0.4012561422586441,
    "threshold": 0.37,
    "gt_total": 549,
    "pred_total": 963,
    "tp": 394,
    "fp": 569,
    "fn": 155,
    "precision": 0.4091381100726895,
    "recall": 0.7176684881602914,
    "f1": 0.5211640211640212,
    "fp_per_wsi": 9.982456140350877,
    "total_count_mae": 8.24561403508772,
    "dedup": "box_nms_050",
    "auroc": 0.7591372689209903,
    "auprc": 0.6436577263148131,
    "training_seconds": 137.83562421798706,
    "checkpoint": "/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/tls_detection_iteration_20261130/B0_control/seed_42/best.pt"
  },
  {
    "method": "B1_real_priority",
    "seed": 42,
    "epoch": 3,
    "loss": 0.3079002118110657,
    "threshold": 0.37,
    "gt_total": 549,
    "pred_total": 934,
    "tp": 391,
    "fp": 543,
    "fn": 158,
    "precision": 0.41862955032119914,
    "recall": 0.7122040072859745,
    "f1": 0.5273095077545515,
    "fp_per_wsi": 9.526315789473685,
    "total_count_mae": 7.807017543859649,
    "dedup": "box_nms_050",
    "auroc": 0.7547304507022419,
    "auprc": 0.6317669607624772,
    "training_seconds": 15.36947210226208,
    "checkpoint": "/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/tls_detection_iteration_20261130/B1_real_priority/seed_42/best.pt"
  },
  {
    "method": "B6_wsi_balanced",
    "seed": 42,
    "epoch": 4,
    "loss": 0.28003857642412183,
    "threshold": 0.25,
    "gt_total": 549,
    "pred_total": 993,
    "tp": 411,
    "fp": 582,
    "fn": 138,
    "precision": 0.41389728096676737,
    "recall": 0.7486338797814208,
    "f1": 0.5330739299610895,
    "fp_per_wsi": 10.210526315789474,
    "total_count_mae": 8.771929824561404,
    "dedup": "box_nms_050",
    "auroc": 0.7781782334812022,
    "auprc": 0.6635884788089178,
    "training_seconds": 17.911255361512303,
    "checkpoint": "/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/tls_detection_iteration_20261130/B6_wsi_balanced/seed_42/best.pt"
  },
  {
    "method": "B6_wsi_balanced",
    "seed": 43,
    "epoch": 1,
    "loss": 0.4897638761997223,
    "threshold": 0.37,
    "gt_total": 549,
    "pred_total": 924,
    "tp": 391,
    "fp": 533,
    "fn": 158,
    "precision": 0.4231601731601732,
    "recall": 0.7122040072859745,
    "f1": 0.5308893414799728,
    "fp_per_wsi": 9.350877192982455,
    "total_count_mae": 7.982456140350878,
    "dedup": "box_nms_050",
    "auroc": 0.7649913607730348,
    "auprc": 0.6458876379467033,
    "training_seconds": 9.076750964857638,
    "checkpoint": "/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/tls_detection_iteration_20261130/B6_wsi_balanced/seed_43/best.pt"
  },
  {
    "method": "B6_wsi_balanced",
    "seed": 44,
    "epoch": 5,
    "loss": 0.2870738610625267,
    "threshold": 0.15,
    "gt_total": 549,
    "pred_total": 1050,
    "tp": 423,
    "fp": 627,
    "fn": 126,
    "precision": 0.40285714285714286,
    "recall": 0.7704918032786885,
    "f1": 0.5290806754221389,
    "fp_per_wsi": 11.0,
    "total_count_mae": 9.491228070175438,
    "dedup": "box_nms_050",
    "auroc": 0.7662913071502466,
    "auprc": 0.6399155031156742,
    "training_seconds": 18.58795657660812,
    "checkpoint": "/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/tls_detection_iteration_20261130/B6_wsi_balanced/seed_44/best.pt"
  }
]

## Limits and next action
Single-seed screening is not a stability claim. A promoted method is trained at seeds 43 and 44 only if its recall-qualified F1 exceeds the same-seed control by 0.005. Whole-WSI bootstrap intervals are stored in model_index.json. All trial working points are published; repeated Validation selection may overestimate improvement. Upstream retraining and architecture replacement are deferred. Broader proposal generation and B2-B5 are not run without stronger evidence.

The most useful next experiment should follow the winning controlled comparison; if neither sampling change improves the control, stop those directions and investigate attention/footprint-guided weak positives with a separate clean control.