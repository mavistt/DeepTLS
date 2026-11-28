# E0：后处理候选上限诊断

## 目的

验证冻结全量模型的 `detections_per_img=100` 是否在验证集高密度 WSI 上截断了有效预测。该检查只改变推理后处理上限，不改变 Feature、坐标映射、FCOS 结构、Loss、正式数据或 checkpoint。

## 固定输入

- Checkpoint：`scale_conditioned_frozen_v1/full_run_20261120/checkpoints/best.pt`，Epoch 15
- Split：正式 Validation，57 张 WSI
- Feature / XML / Coordinates / Mapping：与冻结 Baseline V1 完全相同
- Torch / Torchvision：2.3.0+cu121 / 0.18.0+cu121
- NMS：0.6；候选 Top-K：1000；内部 score threshold：0.0
- 对照：`detections_per_img=100`
- E0：`detections_per_img=500`
- 阈值只在 Validation 上诊断：主比较为 Primary=0.40、Secondary=0.40；同时扫描类别阈值

## 结果

| 设置 | Primary Count MAE | Secondary Count MAE | True Total Count MAE | Joint Count Exact | Center F1 | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| cap=100, 0.40/0.40 | 3.3158 | 1.4386 | 3.9474 | 22.81% | 0.4865 | 207 / 232 / 205 |
| cap=500, 0.40/0.40 | 3.3158 | 1.4386 | 3.9474 | 22.81% | 0.4865 | 207 / 232 / 205 |

类别阈值扫描在 cap=500 下的最佳结果：

- True Total Count MAE 最低：Primary=0.40、Secondary=0.48，3.7719；Joint Exact 19.30%。
- Joint Count Exact 最高：Primary=0.42、Secondary=0.42，24.56%；True Total Count MAE 3.8246。
- Center F1 最高：Primary=0.36、Secondary=0.36，0.4965；但 True Total Count MAE 上升到 4.9649。

只有 1 张验证 WSI 触及 cap=500；该 WSI 在 0.40/0.40 下阈值后仅保留 1 个预测，且计数正确。因此放宽候选上限没有改变最终计数或检测结果。

## 结论

候选上限截断不是当前全量性能不足的主要原因，E0 不构成可信改善，不进入正式配置。保留冻结 Baseline 的 cap=100；类别阈值扫描得到的轻微变化只作为 Validation 后处理诊断，不使用 Test 选择阈值。

下一步转向已有证据支持的训练执行问题：正式配置声明 40 epochs，但实际日志只完成到 Epoch 15，且没有 `FULL_TRAIN_FINISHED`。在独立目录中按完全相同的架构、数据、Loss、优化器、学习率和随机种子完成计划中的 40 epochs，作为 E1 单变量实验。

