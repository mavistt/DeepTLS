# Joint FCOS E4 + ABMIL 完整诊断审计

## 审计对象与范围

- Validation only: 57 WSI / 549 GT / 1964 frozen candidates.
- Detector: Joint FCOS Epoch 4, checkpoint `/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/route_a_joint_fcos_20261129/checkpoints/best.pt`.
- Candidate interface: `final_candidate_manifest.csv`, native score >= 0.20, Top-100, internal NMS IoU 0.60.
- ABMIL: M0 frozen Stage2, M1/M3/M4 frozen checkpoints; M2 is the saved train-only score-fusion coefficients, not a newly fitted model.
- Test was not read or used. Existing checkpoints and formal results were not modified.

## 核心结果

| 指标 | 结果 |
|---|---:|
| 正式 FCOS 一对一 GT 命中 | 491/549 = 0.8944 |
| GT 最终按 M2/0.80 判定 TP | 275/549 = 0.5009 |
| Candidate label positive | 779 |
| Candidate label reliable background | 906 |
| Candidate label duplicate/ROI overlap | 279 |
| Candidate label uncertain background | 0 |
| Bag size min / median / mean / p90 / max | 4 / 49.0 / 72.9 / 167.0 / 605 |

### Q1 FCOS 覆盖与漏检

实验事实：正式 FCOS 候选池覆盖 491/549 个 GT。GT failure stage 计数为 `{'candidate_or_bag_label_issue': 27, 'detected': 275, 'ABMIL_background': 96, 'FCOS_no_candidate': 58, 'Primary_Secondary_error': 21, 'fusion_threshold': 71, 'other_selection_or_matching': 1}`。这里的 `FCOS_no_candidate` 使用正式一对一匹配规则；靠近 GT 但没有成为一对一匹配的候选不会被误报为已检测。

### Q2 FCOS 分数是否区分 TLS/Background

候选分类标签按源码规则执行，并将 279 个 duplicate/ROI-overlap 和 uncertain 候选从可靠二分类指标中排除。详见 `abmil_candidate_predictions.csv` 与 `fcos_output_audit.md`；其中分类概率和 centerness 是本轮从 E4 checkpoint 纯推理恢复的 raw head 输出，而非由联合分数反推。

FCOS raw score AUROC=0.6569935985173724, AUPRC=0.6468557991053787; raw classification probability AUROC=0.7052824275192909; raw centerness AUROC=0.5341199874180687。

### Q3 ABMIL 是否学会 TLS/Background

候选级可靠集合的指标见 `confusion_matrices/`。M0–M4 的 TLS recall、background recall 和 F1 见下表（阈值：M0/M1/M3/M4=0.5，M2 fusion=0.8）：

| model | TLS Recall | TLS Precision | Background Recall | F1 | AUROC |
|---|---:|---:|---:|---:|---:|
| M0 | 0.9178 | 0.5479 | 0.3488 | 0.6862 | 0.6813739242307028 |
| M1 | 0.8049 | 0.6012 | 0.5408 | 0.6883 | 0.7414767333452351 |
| M2 | 0.4891 | 0.7230 | 0.8389 | 0.5835 | 0.7642786501061247 |
| M3 | 0.8549 | 0.5957 | 0.5011 | 0.7022 | 0.7601696860468081 |
| M4 | 0.8306 | 0.6098 | 0.5430 | 0.7033 | 0.775313343931627 |

### Q4 Primary/Secondary

候选级真实 TLS 条件分型准确率：M0=0.8074，M1=0.6881，M3=0.7599，M4=0.7163。这属于候选级/条件指标，不等于端到端 WSI 级计数准确率。

### Q5 Bag 构造

源码事实：ROI 为候选框宽高各扩展 0.5 倍；patch center 为 H5 coordinate + patch_size/2；无候选为空 Bag 时最多取最近 8 个 patch。冻结候选池重算得到 Empty Bag=0，Fallback=0，invalid feature index=0，NaN feature values=0。不同 Bag 的 patch 重叠由 `Shared_Patch_Count/Shared_Patch_Ratio` 保留在逐候选表中。

### Q6 主要损失位置

初步按 GT trace 的直接证据分层：`FCOS_no_candidate` 是上游候选缺失；`candidate_or_bag_label_issue` 是候选存在但未形成可靠正样本/Bag 标签；`ABMIL_background` 是候选存在且可靠但 ABMIL TLS 概率不足；`fusion_threshold` 是 ABMIL TLS 概率达到基础阈值但保存的联合分数在 0.80 下未保留；`Primary_Secondary_error` 是保留后分型错误。若一条 GT 同时满足多个条件，报告按实际链条给出首个可证据化阶段，不把推测写成事实。

### Q7 下一步实验建议

本审计不启动新训练。下一步应只在 failure counts 明确后选择一个变量：若 `ABMIL_background + fusion_threshold` 占主导，优先做固定 FCOS 候选池下的 ABMIL/融合校准对照；若 `FCOS_no_candidate` 占主导，才回到 FCOS 候选生成或空间监督。请以 `gt_trace.csv` 的计数为准，不根据单个高分案例决定。

## 证据边界

- 源码事实：FCOS 单类输出、联合分数、Top-k/NMS/cap 顺序、ROI/Bag 规则。
- 实验事实：本目录 CSV、混淆矩阵、raw head 对齐诊断、冻结 ABMIL 纯推理结果。
- 推测：下一步机制解释和优化建议；未用本轮数据直接证明的内容均不作为结论。
