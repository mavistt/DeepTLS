# TLS Detection — Route A Recall-first FCOS + ABMIL

## Scope

- Split V2 Validation only: 57 WSI / 549 GT; Test 未使用。
- E11、Epoch6 使用已有正式 FCOS Raw/候选缓存；未重新提取 H-Optimus Feature。
- 新增一个联合 FCOS 训练版本：从 E11 初始化，训练 Projection、FPN、Classification、Regression、Centerness；H-Optimus 外部 Feature 冻结。
- Stage2 ABMIL 只做冻结推理；本轮没有训练新的 ABMIL。

## 主要结论

1. E11 已经是一个高召回候选生成器：正式缓存中 score=0.05、100 candidates/WSI 时 Center Recall=0.8980，FP=91.35/WSI；score=0.20 时 Recall=0.8506、FP=25.30/WSI。
2. Epoch6 没有提高候选召回：score=0.05 时为 0.8962，score=0.20 时为 0.8470；它只在少数框几何指标上有局部变化。
3. 联合 FCOS 训练的最佳 Epoch4 将 Recall@25/50/100 分别提高到 0.7413/0.8452/0.9199；相对 E11 同预算约 +2.36/+2.01/+2.19 个百分点，FP/WSI 没有增加。这是当前最明确的低成本检测收益。
4. 高召回候选直接接入冻结 Stage2 ABMIL 后，候选 Recall 提高但系统 Precision/F1 和 Count MAE 明显变差：A2 在 100 candidates/WSI、ABMIL foreground threshold=0.30 时 Recall=0.7924、Precision=0.1143、F1=0.1997、FP=59.16/WSI、Total Count MAE=57.16。说明候选池分布已改变，不能直接沿用旧 ABMIL/旧融合阈值。
5. CenterRescue A/B 的 raw heatmap budget forward 在共享 GPU 上两次均卡在大型 WSI 的 cuDNN 卷积计划阶段；已停止，没有把该运行时阻塞解释成模型失败。已有正式固定阈值结果仍保留，不能据此证明 CenterRescue raw ranking 无效。

## A0–A3 对照

详见 `route_a_system_comparison.csv`。A0/A1 使用历史冻结 ABMIL 的 legacy joint threshold=0.20；A2 使用同一冻结 Stage2 ABMIL 的 foreground threshold=0.30。由于候选预算和候选分布不同，这不是一个经过 Validation 重新校准后的最终系统比较，而是用于识别“上游召回收益是否被下游分布漂移抵消”的诊断对照。

## 证据边界

- 已证明：联合 Feature-level FCOS 训练可以在当前 20× Feature 上带来小幅独立 TLS 候选召回提升。
- 已证明：高召回候选池会使现有 Stage2 ABMIL 的误检和计数误差上升；冻结 ABMIL 不能直接承接 100/WSI 候选分布。
- 尚未证明：CenterRescue raw heatmap 的固定预算性能；该 forward 被共享 GPU/cuDNN 运行时阻塞。
- 尚未完成：A3 适配 ABMIL。它需要用最佳 Joint FCOS 在 Train WSI 构建真实候选池、GT-assisted positive、困难背景和安全背景，再训练一个三分类 ABMIL；本轮没有在标签池未重新审计前擅自启动。

## 推荐下一步

只推荐一个：在不改变 Joint FCOS 的情况下，先构建并训练一个与 100/WSI 高召回候选分布匹配的三分类 Gated ABMIL，并在 Validation 上选择一个固定 FP/WSI 工作点。不要再优先训练新的 FCOS Head；当前证据表明上游还有小幅收益，但系统瓶颈已转移到候选池适配和背景过滤。

## 产物

- `raw_oracle_epoch_comparison.csv`
- `candidate_recall_vs_budget.csv`
- `route_a_offline_comparison.csv`
- `joint_frozen_abmil_system_comparison.csv`
- `route_a_system_comparison.csv`
- `route_a_summary_final.md`
- `provenance.json`
- Joint FCOS checkpoints: `route_a_joint_fcos_20261129/checkpoints/best.pt`（Epoch4）和 `last.pt`（Epoch7）
