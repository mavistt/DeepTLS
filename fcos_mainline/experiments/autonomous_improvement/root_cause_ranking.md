# TLS 全量性能不足：根因排序（审计后版本）

本文件基于冻结 `scale_conditioned_frozen_v1/full_run_20261120` 的实际代码、运行日志和 281 张 WSI 统计；不把假设写成结论。

## P0：已确认的工程/实验执行问题

### P0-1：正式全量训练没有完成配置中的 40 epochs

- 证据：`provenance.json` 的 `epochs=40`，但 `history.json` 和 `logs/train.log` 只记录 Epoch 1–15；日志没有 `FULL_TRAIN_FINISHED`。
- 影响：当前 Train F1@0.4=0.791、Val F1@0.4=0.4865、Test F1@0.4=0.5302 不能代表计划的完整 40 epoch 训练。
- 判断：已确认，优先验证。
- 受控动作：E1 在独立目录用同一代码、数据、Loss、优化器、学习率和 seed 完成 40 epochs。

### P0-2：后处理候选上限不是当前主因

- 证据：E0 将 `detections_per_img` 从 100 提到 500，Validation 的 Primary/Secondary/Total Count MAE、Joint Exact、Center F1 与 cap=100 完全相同；只有 1 张 WSI 触及 500 且阈值后计数正确。
- 判断：已排除为主因，不继续围绕候选上限迭代。

## P1：有较强数据证据支持的性能瓶颈

### P1-1：12-slide 记忆集合不代表全量训练难点

- 12-slide：全部 GT 有有效 Feature 支持、无 cell collision、最多 30 个 GT；仅 7/12 张属于高密度（>=15 GT）。
- 全 Train：66/195 张高密度，79 张存在 Feature-cell collision，124 个 GT 无有效支持。
- 高密度 WSI 在冻结模型阈值 0.4 下平均 Total Count Error=5.27、Joint Exact=10.61%；低密度 WSI 分别为 1.47、51.91%。
- 判断：已证实为分布差异和可学习性压力，但不是单独证明某个模型组件的因果错误。

### P1-2：有效监督支持不足的 WSI 错误明显更高

- Train 中 full-support WSI 的平均 Total Count Error=1.90、Joint Exact=46.32%；partial-support WSI 为 3.64、8.47%。
- 全部 split 合计有 159 个 center cell 无 Feature、134 个 GT 没有有效正样本支持；Train 还有 8 个官方无正样本 GT。
- 判断：已确认是数据支持限制，不能仅通过训练参数消除；需要在部署/统计时明确哪些 GT 不可由当前采样支持。

## P2：实现已核对正确，但设计限制仍可能影响性能

### P2-1：当前是正确的 FCOS 迁移接口，不是原生 RGB FCOS

- 运行时核对：输入 `[1,130,H,W]`，单层 FPN `[1,64,H,W]`，Torchvision FCOS head 输出与 anchor 数量一致；anchor center 为整数网格点，宽高为 2；`_NoResizeTransform` 不改变空间尺寸。
- 自定义部分：H-Optimus 投影、Scatter Mean、单层 FPN、support-aware loss；Torchvision 部分：head、decode、NMS 的主体。
- 判断：没有发现统一坐标、Transform、stride 或 Tensor shape 契约错误；但单层稀疏 Grid 与 FCOS 的设计假设不同，可能限制全量泛化。

### P2-2：每张 WSI 单独更新一次，且没有 scheduler

- 代码证据：batch 是 1 张 WSI；每 epoch 195 次 forward/backward/step；每张 slide 标量 Loss 等权累积；AdamW lr=1e-4；没有 scheduler。
- 训练曲线：前 15 epoch loss 1.8798→0.9622，梯度有限，但 Val 计数指标随 epoch 波动，说明全量目标异质性和单 slide 更新可能造成优化不稳定。
- 判断：已确认训练方式如此；其是否是首要因果原因仍需单变量实验。

## P3：尚未证实的假设

- 1536→128 投影和单层 FPN 是否对 TLS 表征不足；需要最小 Adapter 对照，不能仅凭理论修改。
- Scatter Mean 在 cell collision 场景是否导致不可逆信息损失；collision 与错误存在关联，但不是唯一解释。
- 置信度校准/类别阈值是否可显著改善泛化；Validation 扫描只带来有限改善，不能解释全部差距。

### E1 的阈值与模型能力区分

- E0 与 E1 使用同一个 `0.20..0.80`、步长 0.02 的 Validation 搜索和同一评估代码。
- E1 在 Validation 的最优 True Total Count MAE 阈值为 `P=0.44/S=0.58`，但固定 `0.40/0.40` 时明显退化；这说明 E1 的收益高度依赖分数校准，而不是稳定的结构能力提升。
- Validation PR 诊断显示 E1 的 Secondary TP 分数中位数从 0.466 提高到 0.522、Secondary 最大 F1 从 0.544 提高到 0.588；Primary TP 中位数从 0.422 提高到 0.453，但 Primary 最大 F1 基本不变（0.474→0.473）。
- 使用各自 Validation 锁定阈值在 Test 一次评估后，E1 未改善，故 E1 的 Validation 优势不能视为泛化能力提升。

## 已排除或目前没有证据支持

- H-Optimus Feature 文件整体损坏：Feature 维度、dtype、数值统计和行对应正常。
- 全局坐标错位或 FCOS Anchor/Transform 接口不一致：运行时契约检查通过。
- `detections_per_img=100` 造成普遍性截断：E0 对照未改善。
- 64×64 小框异常样本作为主要解释：已按正式清单排除，且当前问题主要集中在高密度/支持不足 WSI。

## 决策

E0 已排除后处理候选上限；E1 在 Validation 上通过类别阈值选择得到改善，但在 Test 使用各自 Validation 锁定阈值后反而退化：冻结基线 Test Total Count MAE=1.379、Joint Exact=24.14%，E1 为 1.931、20.69%。因此 E1 不保留为新的泛化 checkpoint，也不继续完整 40 epoch。

当前最合理的结论是：全量问题首要来自全量数据分布、密度/Feature 支持和稀疏表示下的泛化压力；阈值校准会改变计数结果，但不能把 Validation 改善当成模型能力改善。下一轮若继续，只应做一个能直接验证高密度/碰撞场景的单变量实验，并重新通过 1/4/12 回归；本轮不再启动新的模型训练。

