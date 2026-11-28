# TLS Detection — C 类错误根因诊断

## 结论摘要

本轮使用冻结 Mean + Torchvision 0.18 FCOS checkpoint（Epoch 15），对 10 张困难 Train WSI 和 7 张未见困难 Validation WSI 做了只读原始输出追踪。Train 困难集共有 `424` 个 GT，其中 C 类 `165` 个，正常 TP `247` 个；没有使用 Test 调参，也没有启动训练。

C 类的首要证据不是统一的 NMS 错误或 Assignment 失效，而是正样本位置的联合分数/类别响应不足以及回归后候选没有稳定落到 GT 附近。训练困难集的 C 类中，正样本最高分类分数低于 0.4 的有 `159` 个，最高联合分数低于 0.4 的有 `159` 个；只有 `1` 个显示出“阈值/NMS 前存在同类近邻候选、之后消失”的后处理证据。

训练完成状态也是本轮必须保留的限定条件：正式配置为 `40` Epoch，但 history/log 最后只有 Epoch `15`，冻结 checkpoint 为 Epoch `15`，且不含 optimizer/scheduler state。因而当前 C 类结果是 Epoch15 Baseline 的诊断，不能直接外推为完整 40 Epoch 后的最终能力。

## 1. 原始输出链路与一致性

- 直接读取 Head 的 `cls_logits`、`bbox_ctrness` 和 `bbox_regression`，再计算 sigmoid 分类概率、sigmoid centerness 和 Torchvision 使用的 `sqrt(class_prob × centerness_prob)` 联合分数。
- 使用实际 FCOS BoxLinearCoder 解码正样本和 Top-k 候选；再复现 Torchvision 0.18 的 score threshold、top-k、batched NMS 和 detections_per_img。
- 首个 WSI 的复现检查：`{"max_box_abs_diff_level0": 0.0, "max_score_abs_diff": 0.0, "labels_equal": true, "official_nms_count": 100, "reproduced_nms_count": 100}`。
- 当前正式后处理配置：score threshold=0.0（外部诊断阈值 0.4）、NMS=0.6、top-k=1000、detections_per_img=100。

## 2. C 类根因分类（训练困难集）

| 主要证据类别 | GT 数量 | 解释 |
|---|---:|---|
| `low_classification_score` | 116 | 逐 GT 主分类，详见 c_error_per_gt.csv |
| `low_joint_score` | 26 | 逐 GT 主分类，详见 c_error_per_gt.csv |
| `classification_error` | 16 | 逐 GT 主分类，详见 c_error_per_gt.csv |
| `below_threshold_or_localization` | 4 | 逐 GT 主分类，详见 c_error_per_gt.csv |
| `low_centerness_score` | 2 | 逐 GT 主分类，详见 c_error_per_gt.csv |
| `score_threshold_or_nms_suppression` | 1 | 逐 GT 主分类，详见 c_error_per_gt.csv |

这些主分类是互斥的；同时保留了原始分数、近邻候选和 NMS 前后计数，避免把一个 GT 强行归因给单一模块。独立指标如下：

- C 类总数：`165`；最高分类分数 <0.4：`159`；最高 centerness <0.4：`28`；最高联合分数 <0.4：`159`。
- NMS 前存在同类近邻且分数≥0.4：`5`；NMS 后/阈值后仍有同类近邻：`4`。
- NMS 前只有异类近邻高分候选：`16`；候选冲突标志：`4`。

## 3. TP 与 C 类原始输出对照

训练困难集 TP `247` 个与 C `165` 个的平均值：

| 指标 | TP | C |
|---|---:|---:|
| 正样本最高分类分数 | 0.5035 | 0.1806 |
| 正样本最高 centerness | 0.6454 | 0.5330 |
| 正样本最高联合分数 | 0.5532 | 0.2803 |
| 正样本最佳解码框 IoU | 0.6620 | 0.5333 |
| 正样本最佳解码框中心距离(px) | 425.8 | 605.2 |
| NMS 前同类近邻分数≥0.4比例 | 1.000 | 0.030 |

上表用于判断‘有监督但没有学会’与‘有高分候选却被后处理过滤’的差异；完整按类别、Patch Scale 和 TP/C/FN 分组的统计在 tp_vs_fn_raw_output_comparison.csv。

## 4. NMS 前后与内部 Validation

训练困难集和未见困难 Validation 的统一阈值 0.4 结果：

| 集合 | WSI | GT | Pred | TP | FP | FN | Center F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| difficult Train | 10 | 424 | 361 | 247 | 114 | 177 | 0.6293 |
| internal hard Val | 7 | 180 | 180 | 129 | 51 | 51 | 0.7167 |

内部困难 Validation 的 129 个 TP 与 51 个 FN 也呈现明显分离：FN 中 `49/51` 个正样本最高分类分数低于 0.4，`49/51` 个最高联合分数低于 0.4；FN 平均最高分类分数/联合分数/最佳解码框 IoU 为 `0.132/0.198/0.393`，而 TP 为 `0.572/0.592/0.697`。这支持“未见 WSI 上原始响应变弱/泛化不足”与训练困难集上的可学习性问题同时存在。

pre_post_nms_comparison.csv 同时记录每张 WSI 的原始位置数、Top-k 后候选数、NMS 后候选数、阈值后预测数以及 C/FN 近邻候选。当前正式 `detections_per_img=100` 会截断 NMS 后候选，但本轮没有证据表明它是 C 类的主因；需要在该 CSV 中结合具体 WSI 检查。

## 5. 根因判断

### 已有证据支持

1. C 类主要表现为正样本处分类/centerness 联合响应不足或解码框位置不稳定；159/165 个 C GT 的正样本最高联合分数低于 0.4。
2. 只有 1 个 C GT 明确显示 NMS/阈值前有高分同类近邻而在后处理后消失，后处理不是当前 165 个错误的主要解释。
3. 训练困难集与未见困难 Validation 都要同时查看；如果 Validation 的正样本分数更低，说明还叠加了 Feature 分布泛化问题，而不是单纯后处理。

### 尚未能仅凭本轮证明

- 低分类响应究竟来自 H-Optimus Feature 本身不可分，还是 Projection/FPN/FCOS Head 未充分学习；需要看同一位置的 Feature 分布和受控训练对照。
- 回归误差是否由 TLS 尺寸与单层 Grid 分辨率不匹配造成；本轮只确认输出结果，不修改 Grid。
- Epoch15 的低分有多少会在完整 40 Epoch 后自然改善；当前 checkpoint 无 optimizer/scheduler state，不能把它当作可无损续训状态。

## 6. 最小整改建议

当前不建议先改 Target Assignment、全局 Grid stride、NMS、原始 Feature 或官方 FCOS Head。下一轮最值得做的单变量实验是：

**保持 Scatter Mean、Grid、FCOS Head/Loss、Mapping、后处理和数据完全不变，把同一 Baseline 从头按原配置完整跑满 40 Epoch（独立目录、相同 seed），然后重新做本轮 C 类原始输出审计。**

这是为了先排除‘正式全量训练实际上只完成 Epoch15’这一已确认的混杂因素。只有完整 40 Epoch 后 C 类仍保持低联合分数，才进行下一轮单变量的分类/centerness Loss 归一化对照；若高分但框 IoU/中心距离仍差，再单独检查回归尺度。不能同时修改 Adapter、Loss 和后处理。

回归验收顺序：1-slide → 4-slide → 12-slide；固定阈值 0.5 和既有评估口径；再用未见困难 Validation 检查 Count MAE/Joint Exact。Test 保持锁定。

## 7. 交付物

- `c_error_per_gt.csv`：所有困难 Train 和内部困难 Val GT 的原始输出、正样本、近邻候选、NMS 前后字段。
- `tp_vs_fn_raw_output_comparison.csv`：TP/C/FN 按类别和 Patch Scale 的汇总比较。
- `pre_post_nms_comparison.csv`：逐 WSI NMS 前后与阈值过滤统计。
- `raw_topk_candidates.csv`：每个 GT 对应的 Top-20 NMS 前候选。
