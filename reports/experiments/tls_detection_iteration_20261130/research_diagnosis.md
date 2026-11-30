# Research diagnosis

The frozen detector and Gated ABMIL architecture were retained. Existing errors show simultaneous proposal misses, MIL rejections, low-support Bags and spatial duplicates. The controlled experiment compares real-proposal-priority sampling and uniform-WSI background sampling separately against the same-seed control. Validation FP are never added to training.

Attention diagnostics use the selected seed42 Phase2 model, not the ensemble; attention is an association, not proof of feature discriminability.

{
  "rejected_FN": {
    "n": 73,
    "mean_polygon_attention": 0.5642453879117966,
    "mean_top5_hits": 2.73972602739726
  },
  "background_FP": {
    "n": 278,
    "mean_polygon_attention": 0.0,
    "mean_top5_hits": 0.0
  }
}
