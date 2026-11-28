# TLS Detection：Mapping Consolidation + Uncovered GT Audit

日期：2026-11-19  
范围：正式 `TLS_Instance_Clean_v1` 的 281 张 WSI  ︎  
约束：不修改正式 Baseline V1、Feature、Coordinates、XML、Manifest、Split 或 checkpoint；不启动训练。

## 1. 本阶段完成情况

| Task | 结果 |
|---|---|
| 统一 Patch Center → nearest integer FCOS Anchor 映射 | 已建立独立共享函数，formal V1 未被修改 |
| Torchvision 0.18 Anchor Center 单元测试 | 通过 |
| 新旧 formal V1 映射逐行比较 | 281/281 WSI、5,817,707/5,817,707 坐标行完全一致 |
| Uncovered GT 逐实例诊断 | 已生成 2878 条记录 |
| 按 WSI 汇总 | 已生成 |
| 1-slide Train 候选排名 | 已生成，首选 `PA2021531-25-26` |
| 训练 / 正式 Baseline 修改 | 未进行 |

## 2. 当前正式 V1 的映射实现

正式 V1 的实际代码位于：

`/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/full_baseline_v1/full_baseline_train.py`

其中 `_grid_image()` 使用：

```python
centers = coords + spec.stride / 2
xy = floor(centers / spec.stride + 0.5)
indices = (row=xy_y, col=xy_x)
```

当前 formal V1 的约定保持不变：

- H5 坐标：Patch 左上角、Level-0 坐标；
- Patch Center：`(x + patch_size/2, y + patch_size/2)`；
- Grid Origin：`(0,0)`；
- Grid Stride：`patch_size_level0`；
- Anchor Center：`(col × stride, row × stride)`；
- GT：原始 tight BBox 除以相同的 `GridSpec.stride`；
- Decode：使用相同 `GridSpec` 恢复到 Level-0 坐标。

没有把师姐项目的 `floor(top_left/stride)` 映射替换进来。

## 3. 新增独立共享函数

由于本阶段禁止修改正式 Baseline V1，新的共享实现放在独立 diagnostics 目录：

```text
/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v2/mapping_consolidation.py
```

函数包括：

- `patch_center_to_anchor_indices()`：Feature 坐标到 FCOS Anchor Cell；
- `boxes_level0_to_grid()`：GT Level-0 BBox 到 Grid 坐标；
- `grid_boxes_to_level0()`：Grid BBox 解码回 Level-0；
- `anchor_centers_level0()`：Grid Cell 到绝对 Anchor Center。

四个函数均显式接收同一个 `GridSpec`，因此下一轮独立实验可以让 Feature、GT 和 Decode 共享完全相同的 stride、宽高和坐标定义。

正式 V1 的历史代码没有被替换；该模块是下一阶段实验可复用的唯一 mapping 入口。

## 4. Mapping 单元测试

测试文件：

```text
/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v2/test_mapping_consolidation.py
```

### 4.1 测试结果

| 测试 | 结果 | 证据 |
|---|---|---|
| 合成坐标与 formal V1 内联公式完全一致 | PASS | 15/15 行一致 |
| Torchvision 0.18 Anchor Center | PASS | size=2 的 base anchor 为 `[-1,-1,1,1]`；中心为整数 `(0,0)…` |
| Feature/GT/Decode 使用同一 GridSpec | PASS | Grid BBox round-trip 与 Anchor Center 转换通过 |
| 正式 281 张 WSI 全量一致性 | PASS | 281 张、5,817,707 行，mismatch=0 |

测试结果 JSON：

```text
/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v2/mapping_consolidation_20261119/mapping_consolidation_test_results.json
```

### 4.2 全量一致性结论

| 项目 | 数值 |
|---|---:|
| 正式 WSI | 281 |
| Train / Val / Test | 195 / 57 / 29 |
| 坐标总行数 | 5,817,707 |
| 新函数与 formal V1 不同的坐标行 | 0 |
| 出现差异的 WSI | 0 |

因此，这次 consolidation 没有改变任何现有 formal V1 的 Feature 放置位置，也没有改变 Origin、Stride、GT 或 Anchor 定义。

## 5. Uncovered GT 输出

逐 GT 文件：

```text
/data2/lyt/TLS_Detection_Starter/reports/diagnostics/uncovered_gt.csv
```

该文件共 2878 条 GT 数据记录，字段包括：

- `split`
- `slide_id`
- `gt_id`
- `class`
- `original_bbox`
- `patch_intersection_count`
- `center_cell_valid`
- `official_positive_count`
- `valid_positive_count`
- `status`

另外保留了原始 BBox 数值、label、官方 assignment 是否有正样本和 pairwise candidate 数量，便于复核。

### 5.1 正式统计复现

| 条件 | 数量 | 占全部 GT | 说明 |
|---|---:|---:|---|
| 总 GT | 2878 | 100% | 正式 281 张 WSI |
| 没有 Patch 矩形交集 | 111 | 3.86% | `patch_intersection_count=0` |
| 中心 Cell 无 Feature | 159 | 5.52% | `center_cell_valid=False` |
| 没有有效 Feature 正样本 | 134 | 4.66% | `valid_positive_count=0` |
| 没有官方 FCOS 正样本 | 8 | 0.28% | `official_positive_count=0` |

这些条件可以重叠，不能相加。

### 5.2 status 组合分布

`status` 使用组合标记，保留重叠关系：

| status | 数量 |
|---|---:|
| `OK` | 2712 |
| `CENTER_CELL_EMPTY` | 32 |
| `NO_PATCH_INTERSECTION\|CENTER_CELL_EMPTY\|NO_VALID_POSITIVE` | 111 |
| `CENTER_CELL_EMPTY\|NO_VALID_POSITIVE` | 15 |
| `NO_VALID_POSITIVE\|NO_OFFICIAL_POSITIVE` | 7 |
| `CENTER_CELL_EMPTY\|NO_VALID_POSITIVE\|NO_OFFICIAL_POSITIVE` | 1 |

校验：

- 111 条 Patch-uncovered 正好全部包含 `NO_PATCH_INTERSECTION`；
- 159 条 Center-empty 正好由 111+15+1+32 组成；
- 134 条 No-valid-positive 正好由 111+15+7+1 组成；
- 8 条 No-official-positive 正好由 7+1 组成。

这证明本次输出同时满足“统计可复现”和“类别不相加”的要求。

## 6. 按 WSI 汇总

文件：

```text
/data2/lyt/TLS_Detection_Starter/reports/diagnostics/slide_learnability_candidates.csv
```

该文件不仅包含候选排名，也包含每张 WSI 的汇总字段：

- GT 总数；
- Primary / Secondary 数量；
- 有效正样本支持 GT 数；
- 无有效正样本支持 GT 数；
- 官方无正样本 GT 数；
- 有效 GT 支持比例；
- Patch Size、Feature 数、Grid 尺寸；
- global / feature-bbox occupancy；
- collision cells；
- phase pair count。

## 7. 1-slide 过拟合候选

### 7.1 首选 WSI

```text
slide_id: PA2021531-25-26
split: train
```

选择依据：

| 指标 | 数值 |
|---|---:|
| GT 总数 | 30 |
| Primary | 14 |
| Secondary | 16 |
| 有效 Feature 正样本支持 | 30 / 30 |
| 有效 GT 支持比例 | 100% |
| 官方无正样本 GT | 0 |
| Patch 无交集 GT | 0 |
| 中心 Cell 空 GT | 0 |
| Feature collision cells | 0 |
| 单 Cell 最大 Feature 数 | 1 |
| Patch Size / Grid Stride | 512 |
| Feature 数 | 17,418 |
| Grid | 331 × 180 |
| 全局 occupancy | 29.23% |
| Feature 包围盒 occupancy | 31.18% |
| phase pair 数 | 4 |
| dominant phase share | 51.74% |

它不是完全没有 phase 的 WSI，但相对于正式集合，phase 数较低；同时所有 GT 都有有效正样本、没有 collision、没有 Patch-uncovered GT，适合先区分“监督不可实现”与“模型/训练接口不能学习”。

### 7.2 候选排名标准

候选排序优先考虑：

1. 两类都存在；
2. 有效 GT 支持比例为 100%；
3. 官方无正样本为 0；
4. 无 Patch-uncovered GT；
5. 中心 Cell 不为空；
6. 无 collision；
7. Primary/Secondary 尽量平衡；
8. GT 数量接近中等规模；
9. phase 数较少。

前几名为：

| Rank | WSI | GT | Primary | Secondary | 有效支持 | Center-empty | Collision | Phase |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `PA2021531-25-26` | 30 | 14 | 16 | 30/30 | 0 | 0 | 4 |
| 2 | `PA2117541,15+16,` | 28 | 12 | 16 | 28/28 | 0 | 0 | 13 |
| 3 | `PA2117217,03+04,` | 9 | 5 | 4 | 9/9 | 0 | 0 | 17 |
| 4 | `PA2018767-13-14` | 30 | 14 | 16 | 30/30 | 0 | 44 | 31 |
| 5 | `PA2340823,23+24,` | 34 | 17 | 17 | 34/34 | 1 | 0 | 12 |

Rank 3 虽然质量指标干净，但只有 9 个 GT，不如首选的 30 个 GT 能同时检验两类计数。Rank 4 有 44 个 collision cells，因此不作为第一候选。Rank 5 类别最平衡，但存在一个中心 Cell 空 GT，且 phase 更多。

## 8. 文件和修改边界

### 8.1 新增文件

仅新增独立 diagnostics 代码和结果：

```text
experiments/fcos_standard_control_v1/diagnostics_v2/mapping_consolidation.py
experiments/fcos_standard_control_v1/diagnostics_v2/test_mapping_consolidation.py
experiments/fcos_standard_control_v1/diagnostics_v2/uncovered_gt_audit.py
experiments/fcos_standard_control_v1/diagnostics_v2/mapping_consolidation_20261119/
experiments/fcos_standard_control_v1/diagnostics_v2/uncovered_gt_20261119/
reports/diagnostics/mapping_consolidation.md
reports/diagnostics/uncovered_gt.csv
reports/diagnostics/slide_learnability_candidates.csv
```

### 8.2 未修改内容

- `src/tlsdet/model.py` 未修改；
- `full_baseline_train.py` 未修改；
- 正式 Manifest、Split 未修改；
- Feature、Coordinates、XML 未修改；
- 历史 checkpoint 未修改；
- 没有启动训练。

## 9. 未解决问题

1. 这一步只证明了新共享函数与 formal V1 一致，没有证明 formal V1 的性能已经足够好；
2. 134 个 GT 的 no-valid-positive 仍然是正式监督中的不可实现样本，需要下一阶段明确 Ignore/诊断策略；
3. Empty-Cell Loss Mask 尚未实现，本阶段按要求没有修改 Loss；
4. 多 contour phase 仍然存在，但没有通过调 F1 改 Origin；
5. 首选 WSI 只适合作为下一阶段可学习性实验候选，尚未启动过拟合训练。

## 10. 下一阶段建议

下一阶段再单独实现 Empty-Cell Loss Mask，并首先使用：

```text
PA2021531-25-26
```

验收重点应是：

- 30 个可实现 GT 是否都能获得稳定正样本；
- Primary/Secondary 是否分别学会；
- 预测数量是否收敛到 14 / 16；
- 空 Cell 是否仍造成大量背景监督；
- Loss、梯度和预测分数是否稳定。

本阶段没有训练，因此不能提前宣称该 WSI 已经通过过拟合。
