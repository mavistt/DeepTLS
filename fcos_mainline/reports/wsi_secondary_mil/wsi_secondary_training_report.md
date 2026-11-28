# WSI-level Secondary MIL training report

Device: `cuda:0`; max bag size: `4096`; seed: `42`; validation only for threshold/model selection.

## Configurations

- A0: Mean Pooling + MLP, natural WSI sampling.
- A1: Ilse-style Gated ABMIL, natural WSI sampling.
- A2: Ilse-style Gated ABMIL, Secondary-positive WSI WeightedRandomSampler with replacement.

## Results

```text
[
  {
    "config_id": "A0_mean_natural",
    "model": "MeanPoolMLP",
    "sampling": "natural",
    "seed": 42,
    "best_epoch": 26,
    "auroc": 0.8201219512195121,
    "auprc": 0.927898070066056,
    "threshold_0_5_sensitivity": 0.926829268292683,
    "threshold_0_5_specificity": 0.25,
    "threshold_0_5_balanced_accuracy": 0.5884146341463414,
    "threshold_0_5_f1": 0.8351648351648352,
    "best_threshold": 0.9500000000000001,
    "best_threshold_sensitivity": 0.7560975609756098,
    "best_threshold_specificity": 0.75,
    "best_threshold_f1": 0.8157894736842105
  },
  {
    "config_id": "A1_abmil_natural",
    "model": "GatedABMIL",
    "sampling": "natural",
    "seed": 42,
    "best_epoch": 10,
    "auroc": 0.8155487804878049,
    "auprc": 0.9214037028032704,
    "threshold_0_5_sensitivity": 0.926829268292683,
    "threshold_0_5_specificity": 0.5,
    "threshold_0_5_balanced_accuracy": 0.7134146341463414,
    "threshold_0_5_f1": 0.8735632183908046,
    "best_threshold": 0.8500000000000001,
    "best_threshold_sensitivity": 0.8292682926829268,
    "best_threshold_specificity": 0.625,
    "best_threshold_f1": 0.8395061728395061
  },
  {
    "config_id": "A2_abmil_wsi_weighted",
    "model": "GatedABMIL",
    "sampling": "secondary_positive_weighted_replacement",
    "seed": 42,
    "best_epoch": 14,
    "auroc": 0.760670731707317,
    "auprc": 0.8967414033547308,
    "threshold_0_5_sensitivity": 0.8292682926829268,
    "threshold_0_5_specificity": 0.5,
    "threshold_0_5_balanced_accuracy": 0.6646341463414633,
    "threshold_0_5_f1": 0.8192771084337348,
    "best_threshold": 0.9500000000000001,
    "best_threshold_sensitivity": 0.5121951219512195,
    "best_threshold_specificity": 0.875,
    "best_threshold_f1": 0.6562499999999999
  }
]
```

Best first-round validation configuration by AUPRC/AUROC: **A0_mean_natural**.
No Test labels were read or used.
