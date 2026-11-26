# DeepTLS Phase 1 — Dataset Manifest / WSI-Split Reconciliation

Audit time (UTC): 2026-11-26T08:46:34.573567+00:00
Old project (read-only): /data2/lyt/TLS_Detection_Starter
Independent project: /data2/lyt/TLS_Detection_Starter/DeepTLS

## Scope

This phase reconciles the dataset and split only. It does not modify the old
project, raw WSI, XML, H5, Feature, checkpoint, or historical result. It does
not start model training.

## Authoritative Split V2

The authoritative source is the historical experiment manifest:
/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/split_v2_20261120/split_v2_training_manifest.csv

The assignment is taken from its V2_Split field and cross-checked against:
- /data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/split_v2_20261120/manifests/train.csv
- /data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/split_v2_20261120/manifests/val.csv
- /data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/split_v2_20261120/manifests/test.csv

The older data/TLS_Instance_Clean_v1/all_labeled.csv Split field is retained
as a legacy field only. It differs from V2_Split for
130
rows, so it is not used as the authoritative V2 assignment.

## Dataset counts

| Item | Count |
|---|---:|
| Authoritative WSI | 281 |
| Train / Val / Test | 195 / 57 / 29 |
| Deduplicated annotation rows | 2878 |
| Primary TLS | 2179 |
| Secondary TLS | 699 |
| Case groups | 152 |
| Patient-group leakage | 0 groups |

## 284 versus 281 reconciliation

The legacy data/splits_v2 candidate contains 284 WSI. The
authoritative V2 contains 281 WSI. The legacy-only set is:

2018943-15-16, 2027205-17, 2027278-13-14

The recorded exclusion table is /data2/lyt/TLS_Detection_Starter/data/TLS_Instance_Clean_v1/excluded_slides.csv. It contains:
[
  {
    "WSI_ID": "2018943-15-16",
    "Patient_ID": "2018943",
    "Reason": "64x64_grid_annotation_excluded",
    "Raw_Unit_Count": "466",
    "Primary_Raw_Unit_Count": "464",
    "Secondary_Raw_Unit_Count": "2"
  },
  {
    "WSI_ID": "2027205-17",
    "Patient_ID": "2027205",
    "Reason": "64x64_grid_annotation_excluded",
    "Raw_Unit_Count": "1008",
    "Primary_Raw_Unit_Count": "21",
    "Secondary_Raw_Unit_Count": "987"
  },
  {
    "WSI_ID": "2027278-13-14",
    "Patient_ID": "2027278",
    "Reason": "64x64_grid_annotation_excluded",
    "Raw_Unit_Count": "1421",
    "Primary_Raw_Unit_Count": "243",
    "Secondary_Raw_Unit_Count": "1178"
  }
]

The set comparison is:
legacy_284_difference_is_excluded_set = True

## Integrity checks

| Check | Result |
|---|---|
| Source row set matches authoritative V2 | True |
| V2 counts are 195/57/29 | True |
| V2 manifests partition without overlap | True |
| Filename-prefix group leakage | True |
| XML-derived annotation counts match manifest | True |
| Feature files exist | True |
| Coordinate H5 files exist | True |
| Feature/H5 row counts match | True |
| Labeled WSI links resolve | True |
| 284-to-281 exclusion set reconciles | True |

### Patient metadata limitation

The split has zero cross-split leakage for the available
filename-prefix Group_Key / Case_ID grouping. However,
Patient_Metadata_Status is not_available and Split_Status is provisional.
This is not equivalent to clinically verified patient metadata.

### Cell-level supervision limitation

The current annotation manifest contains TLS polygons only. This phase found no
cell-level tumor/lymphocyte instance annotation and does not manufacture cell
labels or masks.

## Exceptions

Exception rows: 0
By type: {}
Detailed exceptions: /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase1_exceptions.csv

## Outputs

- /data2/lyt/TLS_Detection_Starter/DeepTLS/data/manifests/deeptls/deeptls_wsi_manifest.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/data/manifests/deeptls/deeptls_split_audit.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase1_exceptions.csv
- /data2/lyt/TLS_Detection_Starter/DeepTLS/reports/deeptls/phase1_summary.json
- this report

## Gate

Status: **PASS_WITH_LIMITATION**

The historical 281-WSI Split V2 is now identified and frozen for the independent
DeepTLS project. The remaining limitation is that patient grouping is
filename-derived and not clinically verified. The next model-facing phase
requires the XML geometry/semantics audit and RGB WSI/tile alignment audit before
constructing Mask R-CNN training tiles.
