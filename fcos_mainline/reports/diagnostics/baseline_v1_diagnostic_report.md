# TLS Detection：Baseline V1 诊断报告

**审计日期：** 2026-11-19  
**审计范围：** 只读审计；未修改正式 Feature、H5 Coordinates、XML、Manifest、Split、代码、checkpoint，也未启动新的训练。

## 1. 结论摘要

当前流程已经“能运行”，但还不能称为可靠的 WSI 级 Primary/Secondary TLS 检测与计数 Baseline。问题不是前端 Feature 全部失效，也不是 XML 整体错位；主要瓶颈已经从“数据是否读对”转移到以下几层：

1. **泛化明显不足：** 训练集在阈值 0.5 的中心 F1 为 0.903，而验证集为 0.509、测试集为 0.484；这说明模型在训练 WSI 上学到的模式不能稳定迁移到未见 WSI。
2. **稀疏 Feature 与 FCOS target 的接口存在已确认的无效监督：** 训练集 2878 个 GT 中，115 个 Primary 和 9 个 Secondary 没有有效 Feature 支持的正样本；训练阶段还有 1797 个被分配为正样本的 Anchor 落在空 Feature Cell。当前 Mask 只是输入通道，空 Cell 仍作为普通 Background 参与分类 Loss。
3. **后处理/阈值高度影响计数：** 测试集阈值 0.5 时 FP=42、FN=56；阈值 0.7 时 FP=18、FN=70；阈值 0.3 时 FP=110、FN=41。说明模型分数校准和召回/精度权衡仍不稳定。
4. **空间映射已修正过一个真实问题，但当前 Origin=0 的统一量化仍是需要控制实验验证的风险，不应把它直接认定为主要根因。** 之前的 floor 已与 torchvision 0.18 实际整数 Anchor Center 不一致；正式实验使用了最近整数 Anchor 映射 floor(center / stride + 0.5)，但 281 张 WSI 中 280 张存在多个局部坐标相位，固定 Origin=0 只是统一近似。
5. **评估口径存在一个确定问题：** 当前代码中的 mean_count_mae=1.3103 是 Primary/Secondary 两类 MAE 的平均值，不是 Total TLS Count MAE。测试集阈值 0.5 的真实 Total Count MAE 为 **2.2069**；当前评估代码没有直接输出这个指标。

因此，**12 张 WSI 的小规模实验不能判定为严格过拟合通过**。它在阈值 0.5 下能得到中心 F1≈0.798、严格 IoU@0.5 F1≈0.745，证明 FCOS 的分类和回归链路已经能够学习；但 12 张中只有 5/12 的 Primary/Secondary 联合计数完全正确，仍不足以证明能可靠完成 WSI 级计数。

## 2. 正式全量实验的真实配置

### 2.1 实际实验与来源

| 项目 | 实际值 |
|---|---|
| 项目目录 | /data2/lyt/TLS_Detection_Starter |
| 实际训练脚本 | experiments/fcos_standard_control_v1/full_baseline_v1/full_baseline_train.py |
| 运行目录 | experiments/fcos_standard_control_v1/full_baseline_v1/run_40ep_20261119_1507/ |
| 最佳 checkpoint | checkpoints/best.pt |
| 最佳 checkpoint epoch | 29 |
| 正式 Split | 195 train / 57 val / 29 test WSI |
| Manifest | data/TLS_Instance_Clean_v1/all_labeled.csv |
| Feature | outputs/prepath/full/features/pt_files/h-optimus-1 |
| Coordinates | outputs/prepath/full/coords/patches |
| Torch / torchvision | 2.3.0+cu121 / 0.18.0+cu121 |
| 输入维度 / 类别数 | 1536 / 2 |
| 标签 | Primary=0，Secondary=1 |
| 精度 | FP32 |
| 优化器 | AdamW，lr=1e-4，weight decay=1e-4 |
| 训练 | 40 epoch，seed=42，无 scheduler |

正式运行的 run-local provenance 为：

/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/full_baseline_v1/run_40ep_20261119_1507/provenance.json

注意：full_baseline_v1/config.yaml 仍写着 E_twelve_regbias1、scope: 12_wsi_overfit_only、updates: 300，与正式 40 epoch 全量运行不一致。正式实验应以 run-local provenance、训练日志和实际脚本为准。这是一个**可复现性/配置管理问题**，不是数据内容问题。

项目目录当前不是 Git repository，git rev-parse HEAD 失败，因此本次正式实验无法绑定到 Git commit。已记录的关键文件 hash：

- full_baseline_train.py: b941e8a1443b95aef294ceff7aa34b631bd2347fd0b6776a036288678ce55793
- 根目录 config.yaml: 47e67fc3c9c785d4733a547dbbe6bf8ca76e83682c8f5bc2eb7836a0e2e3159e
- run-local provenance.json: 1abd0a51d10de7baeba59547ea1f9a8073c5b4b03aee73236f520c15cab4c773

### 2.2 当前前、中、后端结构

    [N,1536] H-Optimus Feature + H5 Level-0 左上角坐标
            ↓
    Linear(1536→64) → LayerNorm → GELU
            ↓
    按最近整数 Anchor Cell scatter；重复 Cell 做 mean aggregation
            ↓
    [64,H,W] + 1-channel Feature Validity Mask
            ↓
    自定义 FeatureGridFPN，正式实验只有 stride-1 level
            ↓
    torchvision 0.18 FCOSHead / FCOS Loss / Decode / NMS
            ↓
    Primary / Secondary 检测框，再恢复到 Level-0 坐标

后端 FCOS 的核心确实来自 torchvision 0.18：官方 Focal Classification Loss、GIoU Regression Loss、Centerness Loss、Target Assignment、Box Decode、joint score 和 batched NMS 均实际调用官方实现。自定义部分主要是 Feature Grid、No-Resize Transform、Level-0 到 Grid 的坐标缩放、双类别数据包装和回归 bias 初始化。因此它不是原生 RGB FCOS 的完整 Backbone，但检测头和损失链路是 torchvision FCOS。

## 3. Evaluation 口径审计

### 3.1 当前代码实际如何计算

src/tlsdet/metrics.py 的 center_match_counts 使用：

- Primary 和 Secondary 分开匹配，类别敏感；
- 预测按 score 降序排列；
- 贪心选择距离最近且未使用的 GT；
- 中心距离不超过 2 × patch_size_level0 视为 TP；
- joint_count_exact_accuracy 要求同一 WSI 的 Primary 数量和 Secondary 数量都完全相等；
- primary_count_mae 与 secondary_count_mae 是逐 WSI 计数绝对误差再平均。

当前代码 112～117 行的 mean_count_mae 定义为：

    (Primary absolute error + Secondary absolute error) / (2 × number of WSI)

它不是：

    |Total GT TLS - Total Predicted TLS|

因此报告中将两者分开：mean class-count MAE 和 true Total Count MAE。IoU@0.5 诊断另外由独立脚本计算，不能把中心匹配 F1 直接当作标准检测 IoU F1。

### 3.2 全量结果复现

以下结果来自重新读取逐 WSI 预测结果后重算，能复现 best_test_metrics.json 中的中心指标。Total MAE 是本次补充重算的真实总数误差。

| Split | Threshold | Center P | Center R | Center F1 | Joint P/S exact | Mean class-count MAE | True Total MAE | True Total exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 0.3 | 0.750 | 0.945 | 0.837 | 0.400 | 1.705 | 3.338 | 0.410 |
| train | 0.5 | 0.961 | 0.852 | 0.903 | 0.523 | 0.887 | 1.682 | 0.523 |
| train | 0.7 | 0.997 | 0.589 | 0.740 | 0.297 | 2.482 | 4.964 | 0.297 |
| val | 0.3 | 0.390 | 0.638 | 0.484 | 0.123 | 3.333 | 6.246 | 0.140 |
| val | 0.5 | 0.554 | 0.471 | 0.509 | 0.175 | 1.877 | 3.088 | 0.263 |
| val | 0.7 | 0.741 | 0.284 | 0.411 | 0.123 | 2.368 | 4.561 | 0.123 |
| test | 0.3 | 0.357 | 0.598 | 0.447 | 0.069 | 1.948 | 3.276 | 0.172 |
| test | 0.5 | 0.523 | 0.451 | 0.484 | 0.241 | 1.310 | **2.207** | 0.276 |
| test | 0.7 | 0.640 | 0.314 | 0.421 | 0.276 | 1.241 | 2.345 | 0.276 |

测试集在阈值 0.5 的中心匹配为 TP=46、FP=42、FN=56；GT 总 TLS 数为 102，预测总数为 88。也就是说，当前结果不是“完全没有检测到”，但对用户真正关心的 WSI 级计数仍不够可靠。

每张 WSI 的 GT/Predict Primary、GT/Predict Secondary、两类绝对误差、TP/FP/FN 和四个阈值已经保存于：

/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v1/run_best_epoch29_v3/slide_metrics.csv

该文件共有 1124 行，即 281 张 WSI × 4 个阈值。

## 4. Feature 与空间覆盖审计

### 4.1 前端数据完整性

实际读取的正式 Dataset 与代表性 WSI 显示：

- Feature 为 [N,1536]、float32，无 NaN/Inf；
- H5 数据集名称为 coords，形状为 [N,2]；
- Feature 行数与 Coordinates 行数一致；
- 坐标解释为 Level-0 Patch 左上角；
- patch_size_level0 = patch_size × downsample；
- XML 类别保持 Primary=0、Secondary=1；
- 原始 Polygon 转 tight axis-aligned BBox；
- 没有发现 Feature/Coordinates 错行或全局统一坐标偏移。

这部分支持“PrePATH/H-Optimus 前端没有整体损坏”的判断。

### 4.2 2878 个 GT 的覆盖与有效正样本

| Split / 类别 | GT 数 | 无 Patch 与 GT BBox 相交 | GT 中心 Cell 无 Feature | 无有效正样本 | 平均相交 Patch 数 | 最近 Patch 中心距离 P95(px) |
|---|---:|---:|---:|---:|---:|---:|
| train / Primary | 1839 | 99 | 138 | 115 | 18.26 | 1242.1 |
| train / Secondary | 525 | 5 | 6 | 9 | 40.64 | 579.5 |
| val / Primary | 286 | 5 | 12 | 8 | 20.72 | 557.9 |
| val / Secondary | 126 | 1 | 1 | 1 | 38.40 | 579.5 |
| test / Primary | 54 | 1 | 2 | 1 | 21.78 | 658.1 |
| test / Secondary | 48 | 0 | 0 | 0 | 35.23 | 572.4 |
| **合计** | **2878** | **111** | **159** | **134** | — | — |

其中 8 个 GT 完全没有任何正样本 Anchor，全部在 train；test 只有 1 个 Primary 没有有效正样本支持。结论是：

- **测试集的 Feature 覆盖总体足够，不能解释测试集整体性能低。**
- **训练集有 124 个 GT 没有有效 Feature 正样本，属于真实训练接口噪声。**
- 111 个无 Patch-BBox 相交 GT 是数据覆盖问题，但占比约 3.9%，不是当前测试集主要失败原因。

详细数据：

- feature_coverage.csv
- grid_stats.csv
- xml_geometry.csv

均位于：

/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v1/run_best_epoch29_v3/

### 4.3 Grid 稀疏度、碰撞和坐标相位

- 128×128 Grid 的平均有效 Cell 占用率：train 约 30.6%，val 约 28.5%，test 约 28.5%；不是整个 Grid 几乎为空。
- 发生多 Feature 落入同一 Cell 的 WSI：train 79/195、val 14/57、test 5/29；当前采用 mean aggregation。
- 训练/验证/测试中有多个 GT 共享候选 Anchor 的 WSI 分别为 108、3、4 个，存在少量分配冲突。
- 之前 281 张 WSI 的坐标相位审计显示只有 1 张可由单一精确全局相位解释，280 张含多个局部相位。因此 Origin=(0,0) 是统一、可复现的量化规则，不是每张片的真实采样相位。

当前正式映射为：

    Patch center = (x + patch_width/2, y + patch_height/2)
    Feature/Anchor cell = floor((center - origin) / stride + 0.5)
    origin = (0, 0)

这已经修复了旧的 floor(center/stride) 与 torchvision 0.18 整数 Anchor Center 不一致的问题，但它不能自动消除不规则采样和局部 phase。坐标相位的影响目前属于**已确认存在、但尚未被单独量化为主要性能原因**的假设。

## 5. FCOS Target Assignment 审计

### 5.1 实际 Anchor 与官方逻辑

运行时实际环境为 torchvision 0.18.0。单层正式 Feature Map 的 stride 为 1 个 Grid cell，Anchor size 为 2，因此 Anchor 宽高有效，Anchor Center 为整数位置 0, 1, 2, ...，没有 size=1 造成的零宽高 Anchor。

官方 FCOS 的实际逻辑包括：

- Anchor center 在框内才可成为候选；
- center sampling 使用官方 radius；
- 多 GT 冲突按最小 GT area 选择；
- 官方 focal / GIoU / centerness loss；
- 官方 decode、joint score 和 NMS。

### 5.2 Feature 有效性与正负监督

| Split | 正样本 Anchor 总数 | 有 Feature 的正样本 | 空 Feature 的正样本 |
|---|---:|---:|---:|
| train | 23149 | 21352 | 1797 |
| val | 4373 | 4186 | 187 |
| test | 1182 | 1131 | 51 |

按类别，train Primary 为 16280/14641/1639，train Secondary 为 6869/6711/158；test Primary 为 534/490/44，test Secondary 为 648/641/7。

当前 Feature Validity Mask 只在 FeatureGridProjector 中拼成第 65 个输入通道；它**不是 FCOS Loss Mask**。所以：

1. 空 Cell 会作为普通 Background 参与分类 Loss；
2. 空 Cell 上被 target assignment 选中的正样本没有真实 Feature 支持；
3. 正样本位置和有效 Feature 的几何关系不是 100% 一致；
4. 这个问题在 train 比 test 严重，可能造成学习信号稀释和正负不平衡。

这是一个**已经证实的接口问题**，但仅凭本次审计还不能证明它是第一主因；之前独立的 Empty-Cell Ignore 对照相对 E 只有有限收益，必须继续保持单变量对照。

target 逐 GT 的明细，包括 original/training box、中心、候选数、正样本数、空正样本数、最近 Anchor 距离和碰撞字段，保存于：

/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v1/run_best_epoch29_v3/target_assignment.csv

## 6. 预测错误审计

### 6.1 测试集阈值 0.5 的错误组成

按独立错误分类结果，主要错误是：

- Missed FN：48
- Background FP：33
- Classification Error：6
- Classification FN：5
- Localization FN：3
- Localization Error：2
- Duplicate Prediction：1
- TP：46

类别混淆仅是次要部分：

- GT Secondary → Pred Primary：6
- GT Primary → Pred Secondary：5

因此当前测试失败主要不是 Primary/Secondary 完全无法区分，而是**漏检 + 背景误检**。阈值提高到 0.7 后背景 FP 下降，但漏检增加到 FN=70；阈值降到 0.3 后召回增加，但 FP=110。不能通过把阈值固定调高来解决模型本身的泛化问题。

完整错误逐实例文件：

/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v1/run_best_epoch29_v3/prediction_error_details.csv

### 6.2 代表性 WSI

已生成 10 张坐标空间叠加图，覆盖最好、最差、FP 多、FN 多和类别混淆样本，例如：

- 最好：20230922_082354_0、PA2343301,07+08,
- 最差：PA2112760,05+06,、PA2235919-21-22
- FP 多：PA2347580,11+12,、PA2347580,13+14,
- FN 多：PA2113400,21+22,、PA2116112,15,
- 类别混淆：PA2116138,07+08,、1

目录：

/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v1/run_best_epoch29_v3/plots_selected/

这些图是 Feature Grid / GT / prediction 的坐标叠加图。正式 Manifest 没有提供原始 WSI 图像路径，因此本轮没有伪造“原始 WSI 图像叠加”；这不影响坐标和预测关系审计，但限制了组织形态层面的错误解释。

## 7. 12 张 WSI 记忆实验审计

使用的既有实验：

experiments/fcos_standard_control_v1/final_baseline_v1/last_E_300.pt

配置为：

- 12 张既有 overfit WSI；
- 300 次参数更新；
- nearest-integer Anchor mapping，Origin=0；
- torchvision FCOS 双类别；
- bbox_reg.bias=1.0；
- 无 Empty-Cell Loss Mask；
- FP32、seed=42；
- 未修改原始 Feature/XML/Split。

### 7.1 结果

| Threshold | Center P | Center R | Center F1 | Joint P/S exact | Mean class-count MAE | True Total MAE |
|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.529 | 0.854 | 0.653 | 0.083 | 7.542 | 12.583 |
| 0.5 | 0.794 | 0.801 | **0.798** | **0.417** | 2.500 | **1.833** |
| 0.7 | 0.976 | 0.500 | 0.661 | 0.333 | 5.000 | 10.000 |

追加严格 IoU@0.5 检查显示，在阈值 0.5：

- IoU Precision≈0.742
- IoU Recall≈0.748
- IoU F1≈0.745
- 没有零宽或零高预测框

这证明此前回归分支的零初始化死区已通过 bbox_reg.bias=1.0 得到实质改善；但它只证明“框可以学出来”，不证明“每张 WSI 的 Primary/Secondary 计数已经可靠”。

### 7.2 41.7% Joint Exact 的具体错误来源

阈值 0.5 下只有 5/12 张 WSI 同时满足 Primary 和 Secondary 数量完全相等。其余 7 张的计数误差为：

| WSI | GT P/S | Pred P/S | 主要问题 |
|---|---:|---:|---|
| PA2022659-23-24 | 1/0 | 2/0 | Primary +1 |
| PA2024256-31-32 | 31/0 | 27/0 | Primary -4 |
| PA2351780,15+16, | 0/12 | 0/13 | Secondary +1 |
| PA2022253-13-14 | 28/3 | 23/3 | Primary -5 |
| PA2230144-23-24 | 43/6 | 44/11 | Secondary +5 |
| PA2235921-13-14 | 50/34 | 31/57 | Primary -19、Secondary +23 |
| 2029669-9-10 | 9/1 | 8/1 | Primary -1 |

这里最大的单片误差集中在高密度、多 TLS 的 WSI，而不是单个框的几何崩溃；这更像是**密集场景下的检测数量/置信度校准、特征表达和稀疏网格适配问题**，而不是 XML 完全无法读取。

逐片结果位于：

/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v1/run_best_epoch29_v3/overfit12_slide_metrics.csv

## 8. 问题优先级与证据

| 优先级 | 问题 | 状态 | 证据 | 代码/配置位置 | 建议 |
|---:|---|---|---|---|---|
| P0 | 训练集到未见 WSI 的泛化差 | 已证实 | train F1=.903，val=.509，test=.484；12 张虽能学但计数未完全记忆 | 训练脚本、模型容量、数据分布 | 先做单变量 Adapter/Mask/映射对照，再决定是否改模型 |
| P0 | 评估没有真实 Total Count MAE | 已证实 | mean_count_mae=1.310 实际是两类 MAE 平均；真实 Total MAE=2.207 | src/tlsdet/metrics.py:104-121 | 增加独立 total MAE/total exact，不能用旧字段替代 |
| P1 | 空 Feature Cell 进入 FCOS 正负监督 | 已证实 | train 1797 个空正样本；Mask 不是 Loss Mask | src/tlsdet/model.py:49-56, 180-196，官方 FCOS assignment | 只做单变量 Ignore-Empty 对照，比较有效正样本和泛化 |
| P1 | 固定 Origin=0 对多局部 phase 只是近似 | 已证实为几何事实，主因未证实 | 280/281 WSI 有多个局部相位；最近整数比旧 floor 好，但不完美 | full_baseline_train.py 的 _grid_image | 先做 origin-aware 诊断/对照，不修改原始坐标 |
| P1 | 分数校准/后处理影响计数很大 | 已证实 | test .3 FP=110，.5 FP=42，.7 FN=70 | provenance postprocess；评估阈值 | 阈值只能用 val 选择，报告 test 多阈值，不在 test 上调参 |
| P1 | 单层 stride-1、自定义稀疏 Grid 不是完整成熟 RGB Backbone | 已证实为结构事实，影响程度未隔离 | 当前只保留一个 FCOS level，输入需经过自定义 scatter/FPN | src/tlsdet/model.py:100-169 | 保留 torchvision FCOS 核心，另做多尺度/adapter 对照，不与 Mask 同轮改 |
| P2 | 训练集存在 124 个 GT 无有效正样本 | 已证实 | 训练 Primary=115、Secondary=9 | coverage/target CSV | 作为 ignore/uncovered 清单；不要直接当普通 Background |
| P2 | Patch 覆盖空洞 | 已证实但不是测试主因 | 全集 111/2878；test 1/102 | feature_coverage.csv | 不重提取，先在训练 target 中独立处理；必要时后续局部补提取 |
| P2 | 类别不平衡/类别混淆 | 部分证实 | test .5 混淆 11 个；Primary GT 明显多于 Secondary | Dataset/labels | 先做 per-class PR 和 loss 诊断，暂不擅自改 label ID |
| P2 | 根目录配置与正式运行不一致、无 Git commit | 已证实 | config 写 12 WSI/300 updates，run provenance 写 40 epoch；git 不可用 | full_baseline_v1/config.yaml、项目版本管理 | 后续每次运行生成 run-local config + source hash |

## 9. 下一阶段建议（本报告不执行）

按控制变量顺序建议：

1. **先修评估记录，不改模型。** 在独立评估脚本中明确输出：Primary MAE、Secondary MAE、True Total MAE、Primary/Secondary Joint Exact、Total Exact、Center F1、IoU@0.5 F1。阈值由 val 选择，test 只做一次最终报告。
2. **复用同一 checkpoint 做后处理诊断。** 确认 score calibration、每片 detections_per_img 上限和高密度 WSI 的候选截断是否造成计数偏差；不把后处理修正冒充模型修正。
3. **只改一个变量做 Empty-Cell Ignore 对照。** 保持当前 Origin、Anchor size、regression bias、优化器、seed、300 updates 全部不变，比较有效正样本数、loss、12 张计数和未见 WSI 指标。
4. **再做 Origin-aware mapping 对照。** 不改 H5/XML，只改变统一坐标量化策略；检查 GT 与 Feature 是否同时变换，防止只移动 Feature 不移动 GT。
5. **若上述两项仍不能改善验证集，才评估输入适配分辨率。** 保留 torchvision FCOS Head/Loss/Decode/NMS，单独比较当前单层 stride-1 adapter 与更合理的多尺度/低维 adapter；不要同时更改 Feature、Loss、后处理和 backbone。
6. **全量正式训练暂不应直接作为“已验证方案”继续扩大。** 在 12 张上应至少达到稳定的计数记忆，并在验证集看到一致改善后，才重新跑新的独立全量实验。

## 10. 审计产物

正式报告路径：

/data2/lyt/TLS_Detection_Starter/reports/diagnostics/baseline_v1_diagnostic_report.md

本次独立诊断目录：

/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v1/run_best_epoch29_v3/

主要文件：

- summary.json：重算的 train/val/test 指标和覆盖汇总
- slide_metrics.csv：281 张 WSI、四个阈值的逐片计数和 TP/FP/FN
- true_total_count_metrics.json：真实 Total Count MAE/Exact
- feature_coverage.csv：GT 与 Patch/Feature 覆盖关系
- target_assignment.csv：逐 GT 的 FCOS 候选、正样本、空正样本和最近 Anchor
- prediction_error_details.csv：逐预测/逐 GT 的错误分类
- class_confusion.csv：Primary/Secondary 混淆
- grid_stats.csv：各 WSI Grid 占用率和碰撞
- xml_geometry.csv：Polygon 与 tight BBox 几何统计
- plots_selected/：10 张代表性坐标空间叠加图

**最终判断：** 当前前端 Feature/标注链路基本可用，官方 FCOS 核心也确实被调用；但“12 张能学到”不等于“已经完成可靠过拟合”，更不等于可以无条件相信全量计数。当前最需要优先验证的是稀疏 Feature 到 FCOS target 的有效监督、未见 WSI 泛化和评估/阈值口径，而不是重新提取全部 H-Optimus Feature。
