# Weak Positive Learning and Binary Classification Optimization

Only frozen Joint E4 candidates and existing 1536-D features were used. Test was never read. Validation FP/FN were never used for training.

## Train feasibility
{
  "train_only": true,
  "test_used": false,
  "main_quality": "conservative",
  "min_max_patch_fraction": 0.25,
  "min_union_polygon_coverage": 0.25,
  "dominance_max_other_over_target": 0.5,
  "main_source": "real_fcos_proposal",
  "strong_unchanged": true,
  "selected_rows": 395,
  "selected_gt": 323,
  "feasible": true,
  "reason_counts": {
    "historical_strong": 3019,
    "multi_gt_ambiguous": 412,
    "conservative_weak": 767,
    "moderate_weak": 64,
    "insufficient_footprint_evidence": 52,
    "no_valid_polygon_support": 2701,
    "strong_support_outside_current_manifest": 1041,
    "uncertain": 694,
    "conflicts_with_existing_background": 87,
    "same_bag_as_strong": 7
  },
  "manifest_sha256": "1d8d4721ada104510c991c1e28a36c11e10969cdde5b7abd1bf16e6d18d60a5d",
  "shapely": "2.1.2"
}

## Fixed workpoints
| Method | Threshold | Recall | Precision | F1 | FP/WSI | Count MAE |
|---|---:|---:|---:|---:|---:|---:|
| B6_control_seed42 | 0.25 | 0.7486 | 0.4139 | 0.5331 | 10.21 | 8.77 |
| B6_control_seed42 | 0.37 | 0.6995 | 0.4286 | 0.5315 | 8.98 | 7.42 |
| WP25_seed42 | 0.25 | 0.7213 | 0.4240 | 0.5341 | 9.44 | 7.84 |
| WP25_seed42 | 0.37 | 0.6740 | 0.4574 | 0.5449 | 7.70 | 6.07 |
| WP50_seed42 | 0.25 | 0.7432 | 0.4109 | 0.5292 | 10.26 | 8.74 |
| WP50_seed42 | 0.37 | 0.7013 | 0.4380 | 0.5392 | 8.67 | 7.16 |
| WP50_seed43 | 0.25 | 0.7122 | 0.4283 | 0.5349 | 9.16 | 7.68 |
| WP50_seed43 | 0.37 | 0.6302 | 0.4663 | 0.5360 | 6.95 | 6.33 |
| WP50_seed44 | 0.25 | 0.7559 | 0.4109 | 0.5324 | 10.44 | 8.79 |
| WP50_seed44 | 0.37 | 0.7140 | 0.4370 | 0.5422 | 8.86 | 7.30 |
| classifier_only_seed42 | 0.25 | 0.7341 | 0.4185 | 0.5331 | 9.82 | 8.39 |
| classifier_only_seed42 | 0.37 | 0.6812 | 0.4364 | 0.5320 | 8.47 | 6.84 |
| historical_B6_seed42 | 0.25 | 0.7486 | 0.4139 | 0.5331 | 10.21 | 8.77 |
| historical_B6_seed42 | 0.37 | 0.6995 | 0.4286 | 0.5315 | 8.98 | 7.42 |
| historical_B6_ensemble | 0.25 | 0.7505 | 0.4016 | 0.5232 | 10.77 | 9.28 |
| historical_B6_ensemble | 0.37 | 0.7049 | 0.4329 | 0.5364 | 8.89 | 7.42 |
| WP50_ensemble | 0.25 | 0.7614 | 0.4130 | 0.5356 | 10.42 | 9.07 |
| WP50_ensemble | 0.37 | 0.7104 | 0.4519 | 0.5524 | 8.30 | 6.91 |

## Interpretation
Weak positives target partial-support proposals and are not a relabeling of the historical 73 strong-support FN. The latter set is held fixed for diagnosis; its B6 probabilities may differ from the old ensemble. Main Weak training uses only conservative real FCOS proposals. Existing Strong/Background rows are unchanged. Each GT contributes at most one positive per epoch. WP25/WP50 share strong sampling and background prefixes; newly admitted weak-only GT groups add balanced background rows. The weighted loss normalizes by the sum of sample weights.

Promotion checks use same-seed B6, Recall>=0.70, F1 improvement>=0.005, no more than 5% deterioration in FP/WSI and count MAE and no more than 0.01 AUPRC decrease. Whole-model training uses six epochs, patience two. Frozen-encoder classifier-only fitting is a separate fallback initialized from B6, not the three-class initialization.

{
  "original_73_rejected": {
    "n": 73,
    "margin_mean": -1.7892254942084012,
    "p_tls_mean": 0.20891745827696606,
    "within_margin_1": 22,
    "b6_p_ge_037": 13
  },
  "reliable_positive": {
    "n": 714,
    "margin_mean": 1.9751112828819024,
    "p_tls_mean": 0.779124349831957,
    "within_margin_1": 138,
    "b6_p_ge_037": 637
  },
  "geometric_background": {
    "n": 906,
    "margin_mean": -1.5693025239075125,
    "p_tls_mean": 0.31771463512828935,
    "within_margin_1": 275,
    "b6_p_ge_037": 349
  }
}

## Recommendation
{
  "method": "WP50_ensemble",
  "threshold": 0.37,
  "gt_total": 549,
  "pred_total": 863,
  "tp": 390,
  "fp": 473,
  "fn": 159,
  "precision": 0.4519119351100811,
  "recall": 0.7103825136612022,
  "f1": 0.5524079320113314,
  "fp_per_wsi": 8.298245614035087,
  "total_count_mae": 6.912280701754386,
  "dedup": "box_nms_050",
  "auroc_historical_labels": 0.7831353623329704,
  "auprc_historical_labels": 0.664827168336286
}

Single-seed gains do not establish stability. Geometric labels do not establish histological purity. Centroid distances are descriptive Validation diagnostics and never used in inference. A monotonic temperature adjustment cannot change AUROC or candidate ordering, so the existing fixed threshold sweep is the relevant low-cost decision control. Full representations and raw Patch Feature exports are retained only on HPC.
## Paired GT changes and uncertainty
{
  "recovered_gt": 11,
  "lost_gt": 8,
  "paired_wsi_bootstrap_delta_ci95": {
    "recall": [
      -0.011667740046838345,
      0.022588198128722294
    ],
    "precision": [
      0.005651644817598745,
      0.03215571996997811
    ],
    "f1": [
      0.004563359795929034,
      0.028364202128848097
    ],
    "count_mae": [
      -1.1228070175438596,
      0.05263157894736816
    ]
  },
  "validation_selection_caveat": "same Validation used for checkpoint/threshold selection; bootstrap is descriptive, not independent confirmation"
}

## Seed variability at identical thresholds
{
  "0.25": {
    "recall": {
      "mean": 0.7370977534911961,
      "sample_sd": 0.02248149190233588
    },
    "precision": {
      "mean": 0.41667523684629226,
      "sample_sd": 0.010031392977405722
    },
    "f1": {
      "mean": 0.5321530532135235,
      "sample_sd": 0.0028579574854169223
    },
    "fp_per_wsi": {
      "mean": 9.953216374269006,
      "sample_sd": 0.6943320930968542
    },
    "total_count_mae": {
      "mean": 8.403508771929824,
      "sample_sd": 0.623486162944451
    },
    "auroc_historical_labels": {
      "mean": 0.7746586286649009,
      "sample_sd": 0.007270123961663192
    },
    "auprc_historical_labels": {
      "mean": 0.6552073176529524,
      "sample_sd": 0.011608131467009722
    }
  },
  "0.37": {
    "recall": {
      "mean": 0.6818457802064359,
      "sample_sd": 0.04514708304801776
    },
    "precision": {
      "mean": 0.44710575513813217,
      "sample_sd": 0.016636304670296413
    },
    "f1": {
      "mean": 0.5391398717934902,
      "sample_sd": 0.003084073285418508
    },
    "fp_per_wsi": {
      "mean": 8.157894736842104,
      "sample_sd": 1.0527777676264907
    },
    "total_count_mae": {
      "mean": 6.9298245614035086,
      "sample_sd": 0.5213213318632851
    },
    "auroc_historical_labels": {
      "mean": 0.7746586286649009,
      "sample_sd": 0.007270123961663192
    },
    "auprc_historical_labels": {
      "mean": 0.6552073176529524,
      "sample_sd": 0.011608131467009722
    }
  }
}

## Selection implementation correction
WP25 repeated in independent directory: below-Recall-floor epochs cannot displace a qualified checkpoint; original run preserved. Original WP25 checkpoints and logs remain in their original directory. The corrected WP25 model is reported from WP25_recall_guard. The correction does not alter B6/WP50 selected checkpoints because those selected epochs already satisfy the Recall floor.
