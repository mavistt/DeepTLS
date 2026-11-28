# 下一阶段建议

## 当前决策

本轮不保留 E1 作为新泛化模型，也不继续把 E1 跑到 40 epochs：

- 冻结基线按 Validation 锁定 `Primary=0.40 / Secondary=0.48` 后，Test True Total Count MAE=1.379、Joint Exact=24.14%。
- E1 按自己的 Validation 最优 `Primary=0.44 / Secondary=0.58` 后，Test True Total Count MAE=1.931、Joint Exact=20.69%。
- E1 在固定 0.4/0.4 下也退化，说明 Validation 改善不能视为模型能力改善。

冻结 Baseline V1 保持不变；E1 checkpoint 仅作为诊断产物保存，不作为正式部署模型。

## 目前最值得验证的一个变量

如果继续做单变量实验，优先选择“高密度/碰撞 WSI 的监督或表示能力”这一上游问题，而不是继续扫阈值、加候选上限或直接扩大投影维度。建议先做一个独立的 collision-aware/local aggregation 对照，保持：

- H-Optimus Feature、XML、Coordinates、Split 不变；
- Torchvision FCOS Head、Decode、NMS 不变；
- Origin、共享 Mapping 和正式 Loss 口径不变；
- 只改变一个明确的 Cell collision 聚合因素；
- 先在 1/4/12 做回归，再做高密度 Train/Val 子集，最后才看全量。

但本轮不启动该训练，因为当前任务明确要求先完成审计和阈值/训练完成度区分。

## 需要人工确认的事项

1. 111 个没有 Patch 矩形交集、134 个没有有效正样本支持的 GT，是否允许作为当前 Feature 采样条件下的不可学习样本。
2. 高密度 WSI 中一个 Grid Cell 合并多个 Patch Feature 时，是否需要保留多个局部观测，而不是继续使用单一 Scatter Mean。
3. 如果技术目标只需要计数而不要求框精确，是否应为计数任务单独定义“允许的漏检/误检范围”和正式验收口径。

