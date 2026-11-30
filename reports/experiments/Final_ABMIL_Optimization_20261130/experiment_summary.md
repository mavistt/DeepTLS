# Final Candidate Pool + ABMIL Optimization

{
  "upstream_candidates_val": 1964,
  "upstream_gt_val": 549,
  "train_records": 5012,
  "train_real_candidates": 4753,
  "gt_assisted": 259,
  "val_kind_counts": {
    "positive": 779,
    "background": 906,
    "duplicate_or_roi_overlap": 279
  },
  "models": [
    {
      "model": "M0",
      "workpoint": "best_system_f1",
      "score_key": "tls_prob",
      "threshold": "0.85",
      "tp": "345",
      "fp": "850",
      "fn": "204",
      "precision": "0.28870292887029286",
      "recall": "0.6284153005464481",
      "f1": "0.3956422018348623",
      "fp_per_wsi": "14.912280701754385",
      "primary_count_mae": "5.964912280701754",
      "secondary_count_mae": "6.245614035087719",
      "total_count_mae": "11.824561403508772"
    },
    {
      "model": "M1",
      "workpoint": "best_system_f1",
      "score_key": "tls_prob",
      "threshold": "0.65",
      "tp": "311",
      "fp": "683",
      "fn": "238",
      "precision": "0.31287726358148893",
      "recall": "0.5664845173041895",
      "f1": "0.4031108230719378",
      "fp_per_wsi": "11.982456140350877",
      "primary_count_mae": "5.9298245614035086",
      "secondary_count_mae": "4.2631578947368425",
      "total_count_mae": "9.56140350877193"
    },
    {
      "model": "M3",
      "workpoint": "best_system_f1",
      "score_key": "tls_prob",
      "threshold": "0.75",
      "tp": "313",
      "fp": "676",
      "fn": "236",
      "precision": "0.31648129423660265",
      "recall": "0.5701275045537341",
      "f1": "0.4070221066319896",
      "fp_per_wsi": "11.859649122807017",
      "primary_count_mae": "5.2631578947368425",
      "secondary_count_mae": "4.87719298245614",
      "total_count_mae": "9.824561403508772"
    },
    {
      "model": "M4",
      "workpoint": "best_system_f1",
      "score_key": "tls_prob",
      "threshold": "0.75",
      "tp": "308",
      "fp": "613",
      "fn": "241",
      "precision": "0.3344191096634093",
      "recall": "0.5610200364298725",
      "f1": "0.4190476190476191",
      "fp_per_wsi": "10.75438596491228",
      "primary_count_mae": "5.333333333333333",
      "secondary_count_mae": "3.754385964912281",
      "total_count_mae": "8.280701754385966"
    },
    {
      "model": "M2",
      "workpoint": "best_system_f1",
      "score_key": "fusion_prob",
      "threshold": "0.8",
      "tp": "275",
      "fp": "328",
      "fn": "274",
      "precision": "0.4560530679933665",
      "recall": "0.5009107468123861",
      "f1": "0.47743055555555547",
      "fp_per_wsi": "5.754385964912281",
      "primary_count_mae": "3.3684210526315788",
      "secondary_count_mae": "2.7017543859649122",
      "total_count_mae": "5.368421052631579"
    }
  ],
  "m5": "not_run: M1-M4 provided the required comparison; no separate cascade was launched",
  "test_used": false
}

M0 is frozen Stage2; M1 standard candidate-pool adaptation; M2 train-only logistic fusion; M3 confidence-aware ABMIL; M4 shared-encoder Core+Context. Validation labels were used only for evaluation/work-point reporting.
