# Binary Gated ABMIL Final Comparison

- threshold: `0.37`
- gt_total: `549`
- pred_total: `1102`
- tp: `388`
- fp: `714`
- fn: `161`
- precision: `0.35208711433756806`
- recall: `0.7067395264116576`
- f1: `0.4700181708055724`
- fp_per_wsi: `12.526315789473685`
- total_count_mae: `10.894736842105264`
- auroc: `0.7765500506437443`
- auprc: `0.6532238440480773`

## Cascade

- threshold: `0.37`
- tp: `388`
- fp: `714`
- fn: `161`
- precision: `0.35208711433756806`
- recall: `0.7067395264116576`
- f1: `0.4700181708055724`
- fp_per_wsi: `12.526315789473685`
- conditional_primary_secondary_accuracy: `0.8814432989690721`
- primary_count_mae: `7.2105263157894735`
- secondary_count_mae: `4.385964912280702`
- total_count_mae: `10.894736842105264`

## Frozen method comparison

- `{'method': 'Binary Ensemble', 'threshold': 0.37, 'gt_total': 549, 'pred_total': 1102, 'tp': 388, 'fp': 714, 'fn': 161, 'precision': 0.35208711433756806, 'recall': 0.7067395264116576, 'f1': 0.4700181708055724, 'fp_per_wsi': 12.526315789473685, 'total_count_mae': 10.894736842105264, 'auroc': 0.7765500506437443, 'auprc': 0.6532238440480773, 'candidate_count': 1964, 'training_selected_threshold': 0.37}`
- `{'method': 'Region-Augmented 3-class', 'threshold': 0.53, 'gt_total': 549, 'pred_total': 1073, 'tp': 367, 'fp': 706, 'fn': 182, 'precision': 0.34203168685927304, 'recall': 0.668488160291439, 'f1': 0.4525277435265105, 'fp_per_wsi': 12.385964912280702, 'total_count_mae': 10.070175438596491, 'auroc': 0.726989595012539, 'auprc': 0.5949835603755065, 'candidate_count': 1964}`
- `{'method': 'M1', 'threshold': 0.65, 'gt_total': 549, 'pred_total': 994, 'tp': 344, 'fp': 650, 'fn': 205, 'precision': 0.3460764587525151, 'recall': 0.6265938069216758, 'f1': 0.4458846403110823, 'fp_per_wsi': 11.403508771929825, 'total_count_mae': 9.56140350877193, 'auroc': 0.7005465191227528, 'auprc': 0.5686254218536386, 'candidate_count': 1964}`
