# TLS / DeepTLS Phase 0 Repository and Environment Read-only Audit

Audit date: 2026-11-26 (Asia/Shanghai)
Remote host: jhcpu4
Project: /data2/lyt/TLS_Detection_Starter

## 1. Scope and compliance

This report covers only Phase 0 repository/environment inspection. No dependency was installed, no model weight was downloaded, no training or evaluation job was started, no branch was switched, and no commit or push was performed.

The only remote additions made by this audit are the four files in:
 /data2/lyt/TLS_Detection_Starter/reports/deeptls/

The attached specification and referenced conversation were treated as task context, not as additional execution authority.

## 2. Executive result

The current project is a feature-level TLS detector, not a complete reproduction of the DeepTLS RGB architecture described in the specification.

Confirmed current route:

1. WSI / annotation preparation and H-Optimus feature extraction artifacts;
2. H5 patch coordinates plus PT feature tensors;
3. feature-grid projection and FPN;
4. torchvision FCOS or a VFNet-style detector;
5. optional candidate-level gated-attention MIL refinement;
6. slide-level evaluation and prediction export.

No repository implementation was found for the complete paper-specific combination of Mask R-CNN, Swin backbone, SENet fusion, cell masks, and the required RGB training data/weights.

The audit result is BLOCKED for a faithful DeepTLS reproduction. The environment has partial architectural support, but the project snapshot and required source/data provenance are not sufficiently aligned.

## 3. Git and provenance

### Main project

/data2/lyt/TLS_Detection_Starter is not a Git repository.

Observed:
- git rev-parse --show-toplevel: failed because this directory is not a repository.
- Main project branch: UNKNOWN / NOT FOUND.
- Main project worktree status: UNKNOWN / NOT FOUND.
- Main project recent commits: UNKNOWN / NOT FOUND.
- Main project commit history cannot be established from this directory.

This is a provenance blocker for any claim that the current files correspond to a particular commit.

### Nested repository found inside the project

A separate repository exists at:
/data2/lyt/TLS_Detection_Starter/experiments/tls_specific_hooknet_v1/repo

Observed:
- branch: main
- status: ## main...origin/main
- untracked file: weights.h5
- latest observed commit: 573680a 2026-03-30 15:57:26 +0200 support for saveatlevel arbitrary spacings in wsi

This is the HookNet experiment repository and is not evidence of Git provenance for the main TLS project.

## 4. Confirmed project structure

Top-level directories/files observed:

- config/
- data/
- docs/
- experiments/
- logs/
- outputs/
- reports/
- scripts/
- src/tlsdet/
- tests/
- third_party/ASlide/
- third_party/PrePATH/
- .venv/
- README.md
- requirements files

Important configuration values:

- WSI directory: /jhcnas3/Pathology/original_data/TLS
- annotation directory: data/annotations_labeled
- split directory: data/splits
- PrePATH output directory: outputs/prepath/full
- checkpoint directory: outputs/checkpoints
- prediction directory: outputs/predictions
- feature model: h-optimus-1
- coordinates subdirectory: coords/patches
- feature subdirectory: features/pt_files/h-optimus-1
- supported WSI extensions: .dyqx;.sdpc;.svs;.mdsx
- configured patch level: 0

Current configuration is feature-based and uses frozen H-Optimus embeddings. It is not an RGB Mask R-CNN configuration.

## 5. Actual code paths

### Annotation and XML

- src/tlsdet/annotations.py
  - load_slide_annotations
  - _parse_single_xml
  - reads Primary TLS.xml and Secondary TLS.xml
  - converts polygon point extrema to tight bounding boxes
  - labels primary and secondary TLS as 0 and 1

- third_party/PrePATH/wsi_core/WholeSlideImage.py
  - Aslide/OpenSlide-related WSI reader
  - XML-related WSI support

### H5 / feature loading and dataset mapping

- src/tlsdet/feature_io.py
  - load_patch_data
  - loads PT features with torch
  - loads H5 coordinates with h5py
  - validates feature shape [N,D], coordinate shape [N,2], row alignment, and finite values

- src/tlsdet/dataset.py
  - read_manifest
  - FeatureSlideDataset
  - maps split CSV rows to PT/H5/XML artifacts

- third_party/PrePATH/datasets/dataset_h5.py
  - H5 patch dataset and Aslide integration

### Detector and MIL

- src/tlsdet/model.py
  - FeatureGridFCOS
  - FeatureGridProjector
  - FeatureGridFPN
  - torchvision FCOS
  - _GatedAttentionPool
  - TLSCandidateMIL

- src/tlsdet/model_vfnet.py
  - FeatureGridVFNetFCOS

- scripts/05_train_fcos.py
  - FCOS training entry

- scripts/train_detector.py
  - VFNet-style training entry

- scripts/10_train_candidate_mil.py
  - candidate-level gated-attention MIL training

### Evaluation and checkpoint handling

- src/tlsdet/metrics.py
  - center matching
  - IoU matching
  - slide metrics

- src/tlsdet/eval_utils.py
  - prediction collection
  - scoring
  - prediction JSON export

- src/tlsdet/checkpoint.py
  - checkpoint build, save, and load

- src/tlsdet/refinement.py
  - MIL refinement

- scripts/06_tune_threshold.py
- scripts/07_evaluate_test.py
- scripts/08_predict_split.py
- scripts/09_visualize_predictions.py

## 6. Data and split inventory

### Raw WSI

Read-only extension scan under /jhcnas3/Pathology/original_data/TLS:

| Extension | Count |
|---|---:|
| .dyqx | 740 |
| .sdpc | 434 |
| .svs | 143 |
| .mdsx | 6 |
| .intemedic | 0 |
| .tif | 0 |
| .tiff | 0 |
| .mrxs | 0 |
| .ndpi | 0 |
| .scn | 0 |
| .bif | 0 |
| Total scanned | 1323 |

The project-side labeled WSI link directory contains 284 symlinks, with 0 broken links observed.

### Project-side artifacts

- data/annotations_labeled: 402 XML files and 284 JSON files
- outputs/prepath/full/labeled_wsi_links: 284 symlinks
- outputs/prepath/full/features/pt_files/h-optimus-1: 284 PT feature files
- outputs/prepath/full/coords/patches: 284 H5 files
- outputs/prepath/full/coords/masks: 284 entries; H5 count 0; observed entries are non-H5 assets with exact semantics UNKNOWN / NOT FOUND
- data/splits/all_labeled.csv: 284 rows

Observed split counts:

| Split family | Train | Val | Test | Total |
|---|---:|---:|---:|---:|
| data/splits | 199 | 57 | 28 | 284 |
| data/splits_v2 | 154 | 95 | 35 | 284 |
| data/splits_v3 | 199 | 57 | 28 | 284 |
| data/splits_v3/dense_stress.csv | - | - | 3 | 3 |

data/splits/summary.json and data/splits_v3/summary.json report:
- WSI: 284
- Primary: 2924
- Secondary: 2871
- Total annotated objects: 5795
- v3 case overlap: 0

data/splits_v2/summary.json reports the same total object counts and 154/95/35 WSI allocation with case overlap 0.

### Snapshot conflict

The latest existing audit at:
reports/tls_meeting_audit_20261125/raw_audit/summary.json

reports a different snapshot:
- WSI: 281
- Primary: 2179
- Secondary: 699
- both classes: 114
- secondary-only: 86
- primary-only: 81
- split: train 195, val 57, test 29
- raw file count: 1371
- feature/coordinate existence: 281 each
- raw WSI existence: 242
- coordinate in-bounds: 223
- XML mismatch count: 0

This conflicts with the current visible split and artifact counts of 284 WSI, 2924 Primary, and 2871 Secondary. The reason for the discrepancy is UNKNOWN / NOT FOUND. The project has changed, or the reports were generated from different data/configuration snapshots; this cannot be resolved without provenance and snapshot identification.

## 7. Historical logs, checkpoints, and metrics

Historical artifacts were found in:

- logs/pipeline_20261114_174843/
- logs/pipeline_reference_full/
- other run logs under logs/
- outputs/checkpoints/
- outputs/runs/
- experiments/

Representative experiment families:

- experiments/fcos_v2/
- experiments/fcos_v2_gt_consistent/
- experiments/fcos_standard_control_v1/
- experiments/fcos_adapter_repair_v1/
- outputs/runs/center_fcos_*
- experiments/centernet_v1/overfit_gate_v2/checkpoints/best.pt
- candidate MIL and FCOS/VFNet checkpoints

Metrics and audit artifacts were found in:

- reports/_audit_evidence/single_vs_dual_fair_evaluation.json
- reports/_audit_evidence/single_vs_dual_fair_evaluation.csv
- reports/tls_meeting_audit_20261125/
- outputs/runs/*/diagnostics/val_metrics.json
- outputs/runs/*/diagnostics/test_metrics.json
- outputs/runs/*/diagnostics/summary.json
- experiment metrics.json
- experiment test_metrics.json
- experiment mil_metrics.json

A historical technical brief reports old-route validation results at threshold 0.40:
- Single E11 class-agnostic: Precision 0.653, Recall 0.854, F1 0.740, AP50 0.688, Count MAE 2.754
- Dual E34 class-agnostic: Precision 0.802, Recall 0.845, F1 0.823, AP50 0.787, Count MAE 1.158

These are historical feature/FCOS/MIL-route results and must not be presented as DeepTLS reproduction results.

No active process whose command line contained /data2/lyt/TLS_Detection_Starter was found at the audit checkpoint.

## 8. Mask R-CNN, Swin, SENet, and official implementation checks

### Mask R-CNN

Torchvision constructor probe passed:
- torchvision.models.detection.maskrcnn_resnet50_fpn(weights=None, weights_backbone=None)
- class: torchvision.models.detection.mask_rcnn.MaskRCNN
- parameters: 44,454,513
- RPN, ROI heads, and mask head present

Repository search did not find a project DeepTLS Mask R-CNN implementation, cell-mask ground truth, or matching checkpoint.

Conclusion: official torchvision Mask R-CNN module is constructible, but the complete paper pipeline is NOT READY.

### Swin

Passed:
- torchvision.models.swin_t(weights=None)
- timm.create_model('swin_tiny_patch4_window7_224', pretrained=False)

The repository contains Swin calls only in:
- third_party/PrePATH/models/ctrans.py
- third_party/PrePATH/models/chief/ctran.py

Those calls create a Swin-Tiny feature extractor for the third-party feature path. They do not establish a DeepTLS classifier, fusion block, training recipe, or paper-matched weights.

A Microsoft Swin official repository implementation was not found in the project.

Conclusion: Swin module construction is supported, but the required official implementation and paper-matched integration are NOT FOUND.

### SENet

timm.create_model('senet154', pretrained=False) passed.

No project SENet fusion implementation, paper-specific SENet block, or matching checkpoint was found.

Conclusion: a generic timm SENet constructor is available; the required DeepTLS SENet integration is NOT FOUND.

## 9. Environment gate

| Capability | Result | Interpretation |
|---|---|---|
| CUDA GPU visible | PASS | 8 RTX 3090 devices visible |
| PyTorch / Torchvision | PASS | 2.3.0+cu121 / 0.18.0+cu121 |
| OpenSlide | PASS | library 3.4.1 and Python binding 1.2.0 |
| Official torchvision Mask R-CNN constructor | PASS | constructible without weights |
| Official torchvision Swin-T constructor | PASS | constructible without weights |
| timm Swin-Tiny constructor | PASS | constructible without weights |
| timm SENet154 constructor | PASS | constructible without weights |
| Detectron2 | NOT FOUND | no importable package |
| cuCIM | NOT FOUND | no importable package |
| Microsoft Swin repo implementation | NOT FOUND | no repository copy found |
| DeepTLS cell-mask data | NOT FOUND | no confirmed masks/GT/checkpoint |
| Main project Git provenance | BLOCKED | main directory is not a Git repository |
| Dataset snapshot consistency | BLOCKED | visible 284 snapshot conflicts with latest 281 audit |

## 10. Required unknowns

The following are explicitly unresolved and must not be guessed:

- authoritative Git repository, branch, and commit for the current main project;
- authoritative dataset snapshot and explanation for the 281 versus 284 conflict;
- paper-matched cell-level mask annotations;
- paper-matched RGB tiles or raw-image extraction contract;
- official or paper-matched Swin and SENet source versions;
- pretrained weights and their provenance;
- exact DeepTLS loss, optimizer, schedules, augmentations, and train/validation/test protocol;
- mapping from existing XML annotations to the paper's cell-mask and TLS detection labels;
- whether the existing 284 linked WSI set is the intended reproduction cohort;
- whether the expected output is a literal paper reproduction or an adaptation to existing feature artifacts.

## 11. Final Phase 0 conclusion

Status: BLOCKED

Reason:
1. The main project has no Git provenance.
2. The visible data/split snapshot conflicts with the latest existing audit snapshot.
3. The complete DeepTLS Mask R-CNN + Swin + SENet + cell-mask/RGB data path is not present.
4. Only partial generic model constructors are available.

PASS items:
- read-only audit completed;
- project structure and actual source paths identified;
- current data/artifact inventory identified;
- environment and GPU inventory identified;
- constructor-only support checks completed;
- historical logs/checkpoints/metrics located.

FAIL / NOT FOUND items:
- faithful DeepTLS implementation: NOT FOUND;
- paper-matched cell-mask data/weights: NOT FOUND;
- main project Git provenance: NOT FOUND;
- snapshot consistency: FAIL / BLOCKED.

No Phase 1 action was executed. The audit stops here pending review and clarification.
