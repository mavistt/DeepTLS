# Stage 0 audit report

This audit reuses the verified E11 candidate dataset and does not alter formal data or checkpoints.

- E11 FCOS checkpoint: `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/early_checkpoint_high_recall_20261121/run_20ep/epoch_checkpoints/epoch_11.pt` (epoch 11)
- Historical MIL v2 checkpoint: `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/next_stage_e11_hps_mil/mil_v2_run/checkpoints/best.pt` (Best Epoch 6)
- Candidate records: 4697 (Train 3641, Val 1056)
- Candidate rule: score >= 0.20; historical E11 prediction pool; bag expansion 0.5x; fallback up to 8 patches.
- Negative policy: only safe Background is used for training; Uncertain is excluded from train negatives and reported separately.

## Expected counts

| Split | Background | Primary | Secondary | Uncertain |
|---|---:|---:|---:|---:|
| Train (train-use) | 1047 | 1611 | 664 | 266 excluded |
| Val (main metric) | 510 | 306 | 168 | 72 excluded |

## Checks

| Check | Result |
|---|---|
| `e11_checkpoint_exists` | `True` |
| `e11_checkpoint_sha256` | `6003be9409c94781687311ea8da473fee346313e6d650b4587692e1f06394320` |
| `historical_builder_split_counts` | `True` |
| `case_overlap_train_val_empty` | `True` |
| `candidate_counts_match_expected` | `True` |
| `val_counts_match_expected` | `True` |
| `train_uncertain_excluded` | `True` |
| `val_uncertain_count` | `True` |
| `all_bags_nonempty_in_historical_cache` | `True` |

## Interpretation

The historical data builder passed the split, candidate-label, polygon/uncertain-negative policy, and Bag construction checks. Full raw-feature finite scanning is not repeated here; every feature row used in a MIL Bag is checked for finite values when the records are loaded for training. Test remains unopened for model selection.
