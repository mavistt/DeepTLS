# Failure analysis

Per-WSI TP/FP/FN and kept candidate IDs for both selected operating points are saved. Historical 54 proposal misses cannot be resolved by downstream sampling. Attention/footprint support diagnostics identify whether center-outside patches still intersect TLS. Lower attention mass does not establish that the representation lacks TLS information. Geometrically background-labelled FP are not verified tissue diagnoses.

{
  "recall_first": {
    "method": "B6_wsi_balanced_ensemble",
    "threshold": 0.37,
    "gt_total": 549,
    "pred_total": 894,
    "tp": 387,
    "fp": 507,
    "fn": 162,
    "precision": 0.43288590604026844,
    "recall": 0.7049180327868853,
    "f1": 0.5363825363825363,
    "fp_per_wsi": 8.894736842105264,
    "total_count_mae": 7.421052631578948,
    "dedup": "box_nms_050",
    "bootstrap_ci95": {
      "recall": [
        0.6463567293148113,
        0.7518909004354462
      ],
      "precision": [
        0.36496813725490196,
        0.5011666299801893
      ],
      "f1": [
        0.4762736070256214,
        0.5899770806325525
      ],
      "count_mae": [
        5.578508771929824,
        9.56140350877193
      ]
    }
  },
  "balanced": {
    "method": "historical_ensemble",
    "threshold": 0.37,
    "gt_total": 549,
    "pred_total": 830,
    "tp": 378,
    "fp": 452,
    "fn": 171,
    "precision": 0.45542168674698796,
    "recall": 0.6885245901639344,
    "f1": 0.5482233502538071,
    "fp_per_wsi": 7.9298245614035086,
    "total_count_mae": 6.508771929824562,
    "dedup": "box_nms_050",
    "bootstrap_ci95": {
      "recall": [
        0.6283101425214908,
        0.7404479446774103
      ],
      "precision": [
        0.389394515551945,
        0.5232045880511544
      ],
      "f1": [
        0.49192653036461814,
        0.5997284344020457
      ],
      "count_mae": [
        4.8767543859649125,
        8.386842105263158
      ]
    }
  }
}