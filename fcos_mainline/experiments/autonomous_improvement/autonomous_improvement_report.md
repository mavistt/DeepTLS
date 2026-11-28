# TLS Detection：Autonomous Diagnosis and Controlled Improvement

## 当前状态

本轮按照“计数优先、每轮只改一个因素、保留 1/4/12-slide 基线”的规则执行。

- 只读审计已完成：数据分布、逐 WSI 错误、训练循环和 Torchvision FCOS 接口契约。
- E0 已完成：只把 `detections_per_img` 从 100 改为 500 做验证集推理。
- E1 已完成到与正式基线相同的 Epoch 15 后停止：固定 0.4/0.4 没有可信改善，继续跑到 40 不再有证据支持。

## 已确认的审计结论

1. 当前 FCOS 迁移的运行时接口、Grid/Anchor 坐标和 `_NoResizeTransform` 已通过数值核对，没有发现统一的工程契约错误。
2. 12-slide 通过集合偏向“全 GT 有 Feature 支持、无 collision、低/中密度”的干净样本，不能代表 195 张 Train 的高密度和支持不足样本。
3. 高密度 WSI、部分 Feature 支持 WSI 的计数错误显著更高；这解释了为什么 1/4/12 的记忆结果不能直接推出全量泛化成功。
4. 正式全量运行声明 40 epochs，但只实际完成到 Epoch 15，没有正常完成标志；这是当前最先要验证的训练执行问题。

## E0 结果

将候选上限从 100 提到 500 后，Validation 在阈值 0.4/0.4 下仍为：Primary Count MAE 3.3158、Secondary Count MAE 1.4386、True Total Count MAE 3.9474、Joint Exact 22.81%、Center F1 0.4865，与 cap=100 完全一致。因此没有把 cap=500 作为新正式配置。

## E1 设计

- 独立目录：`experiments/fcos_adapter_repair_v1/autonomous_improvement/e1_complete_40ep_20261120/`
- 唯一变化：独立重复相同训练配置，观察未完成训练/运行波动；不是改模型、Feature、Mapping、Loss、学习率、优化器或数据。
- 保留：H-Optimus Feature、Scale-conditioned Adapter、support-aware FCOS、正式 Train/Val/Test Split、seed=42、FP32。
- 正式基线和 E1 的 checkpoint 都只保存 `model/config/epoch`，没有 optimizer 或 scheduler state；正式日志到 Epoch 15、没有 `FULL_TRAIN_FINISHED`，因此可以确认是未正常完成/外部中断，但仅凭遗留文件无法确定外部中断的具体来源。
- E1 Epoch 15 的 Validation 最优计数阈值 `P=0.44/S=0.58`：True Total Count MAE=3.281、Joint Exact=24.56%；固定 0.4/0.4 时为 4.298、10.53%。
- 按该阈值锁定后在 Test：E1 Total Count MAE=1.931、Joint Exact=20.69%；冻结基线按自身 Validation 最优 `P=0.40/S=0.48` 在 Test 为 1.379、24.14%。E1 不保留为泛化候选。

## 1/4/12 回归基线

- 1-slide：`PA2021531-25-26`，Primary 14/14、Secondary 16/16、Total 30/30，阈值 0.5，连续通过。
- 4-slide：4 张均两类计数正确，aggregate Primary 44/44、Secondary 29/29、Total 73/73，Center F1=1.0，连续通过。
- 12-slide：历史冻结实验通过，Micro Center F1=1.0，所有固定 12 张均属于已知可学习的干净子集；它证明流程可学习，不证明全量泛化。
- 本轮没有修改这些实验或其 checkpoint。

## 最终判断

当前系统不是坐标/Transform/FCOS 输入接口错误；主要瓶颈是全量数据中的密度、Feature 支持不足、cell collision 和单层稀疏表示导致的泛化/可学习性压力。E0 已排除候选上限截断，E1 的 Validation 改善在 Test 没有复现，说明不能把阈值校准或一次独立训练波动当成模型能力改善。

## 停止规则

本轮停止自动调参，不启动新的模型训练。若继续，下一轮只能选择一个直接针对高密度/碰撞场景的单变量实验，并重新做 1/4/12 回归；优先级低于确认采样覆盖和更高空间分辨率是否能支持这些不可学习 GT。

## 交付与保留策略

- `per_slide_metrics.csv`：冻结基线与 E1 的 Train/Val/Test 逐 WSI 结果合并表。
- `experiment_comparison.csv`：E0、冻结基线和 E1 的计数对照。
- `threshold_calibration_report.md`：阈值、PR 和置信度分析。
- `best_checkpoint.pt` 未生成：E1 未在锁定 Test 上改善，因此不应被提升为新的正式 checkpoint。
- 1/4/12 的历史 checkpoint 和指标未被修改；当前冻结 Baseline V1 仍是正式参考。

