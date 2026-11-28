# E0/E1 阈值校准与模型能力区分

## 方法

E0（冻结 Epoch 15）和 E1（独立 Epoch 15）使用同一套 Validation 阈值搜索：Primary/Secondary 各自从 0.20 到 0.80，步长 0.02；内部 score threshold=0、NMS=0.6、top-k=1000、detections_per_img=100。PR 记录使用相同的中心匹配容差和同一预测代码。Test 不参与阈值选择。

## Validation 选择

| 模型 | Val 选择依据 | Primary阈值 | Secondary阈值 | True Total Count MAE | Joint Exact | Center F1 |
|---|---|---:|---:|---:|---:|---:|
| Frozen V1 | 最小 True Total Count MAE | 0.40 | 0.48 | 3.772 | 19.30% | 0.474 |
| E1 | 最小 True Total Count MAE | 0.44 | 0.58 | 3.281 | 24.56% | 0.462 |

固定 0.40/0.40 时：Frozen V1 为 Total MAE 3.947、Joint Exact 22.81%；E1 为 4.298、10.53%。E1 的优势依赖类别阈值，不是固定阈值下的稳定提升。

## PR / 置信度证据

- Frozen Primary TP score 中位数 0.422，E1 为 0.453；Primary 最大 F1 为 0.474 vs 0.473，基本不变。
- Frozen Secondary TP score 中位数 0.466，E1 为 0.522；Secondary 最大 F1 为 0.544 vs 0.588，E1 在 Validation 的 Secondary 分数分离更好。
- E1 Secondary 在阈值 0.48 的 PR 为 Precision 0.605、Recall 0.571、F1 0.588；Frozen 在同阈值为 0.589、0.421、0.491。
- 这说明 E1 的 Validation 改善主要体现为分数分布和类别校准变化，尤其是 Secondary，而不是所有类别的定位/检测能力同时提升。

## 锁定后的 Test

每个模型使用各自 Validation 选出的阈值，仅在 Test 评估一次：

| 模型 | 锁定阈值 | Test Primary MAE | Test Secondary MAE | Test Total MAE | Joint Exact | Center F1 |
|---|---|---:|---:|---:|---:|---:|
| Frozen V1 | 0.40 / 0.48 | 0.793 | 0.655 | 1.379 | 24.14% | 0.583 |
| E1 | 0.44 / 0.58 | 1.103 | 1.034 | 1.931 | 20.69% | 0.434 |

因此 E1 的 Validation 优势没有迁移到 Test，不能保留 E1 作为正式泛化模型，也不能把阈值变化解释为模型能力提升。

