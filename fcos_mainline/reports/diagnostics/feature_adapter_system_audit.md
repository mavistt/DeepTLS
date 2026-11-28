# TLS Detection：Feature Adapter 系统性审计报告

审计日期：2026-11-19  
审计范围：H-Optimus-1 Feature/Coordinates → Feature Grid → Torchvision FCOS 的中间适配层  
审计性质：只读代码审计、正式数据检查和运行时源码核对  

## 0. 结论摘要

本轮没有修改正式代码、Feature、H5 Coordinates、XML、Manifest、Split 或 checkpoint，也没有启动训练。

目前最重要的结论不是“Feature 提取失败”，而是：

1. **H-Optimus Feature 文件和 Feature/Coordinates 逐行对应关系通过。** 正式 281 张 WSI 全部是 `[N,1536]`、`float32`、有限值；没有发现坐标重复，也没有发现 Feature 行数和 Coordinates 行数不一致。
2. **PrePATH 的 Patch 坐标定义已经确认。** 坐标是 Patch 左上角、Level-0 坐标；H5 中正式数据全部 `patch_level=0`、`downsample=(1,1)`。PrePATH 的名义 `step_size` 等于 `patch_size`，但每个 tissue contour 从自己的 `cv2.boundingRect` 起点开始扫描，因此不同 contour 会产生不同的局部坐标 phase。这个现象不是 Feature 文件损坏，但说明不能把所有坐标简单看成一个固定 `(0,0)` 相位的规则网格。
3. **当前正式 V1 的实际映射比师姐项目的原始映射更接近 Torchvision 0.18 的实际 Anchor。** 正式 run 使用的是 `PatchCenter = coord + patch_size/2`，再取最近整数 Anchor Cell；Target BBox 使用同一绝对 Level-0 原点和 stride 转换。没有证据证明当前正式 run 存在统一的全局偏移。
4. **当前代码库中确实存在两套不同的坐标映射实现。** `src/tlsdet/model.py` 的通用路径仍是对左上角坐标做 `floor`；正式 full baseline 在 `full_baseline_train.py` 中重写成 Patch Center 的最近整数映射。正式 V1 实际使用了后者，但这种重复实现会给后续实验带来回退旧映射的风险，属于必须在下一轮实验前收敛的正确性问题。
5. **空 Feature Cell 的监督问题已经证实。** 当前 Mask 只是额外输入通道，不参与 FCOS Loss。没有 Feature 的 Cell 仍作为普通 Background 参与 classification loss；如果官方 assignment 将空 Cell 分配成正样本，它们还会参与 regression 和 centerness loss。12 张/全正式集合的历史诊断已经发现这一现象，正式 281 张 GT 统计也支持它不是理论问题。
6. **“约 70% 空 Cell”本身不能直接判定为错误。** 全局 WSI 网格的平均 occupancy 约 29.9%，但 Feature 包围盒内 occupancy 平均约 34.0%。当前正式输入没有可信 tissue mask，因此不能进一步把空 Cell 精确拆成 WSI 背景、组织筛选空洞或坐标问题。空 Cell 的主要风险不在于必须删除，而在于它们被当作真实 Background 监督。
7. **64×64 小框不是当前主要解释。** 正式 GT 共 2878 个，绝大多数 TLS BBox 的宽高都超过一个 nominal Patch stride；Primary 的 patch-unit 中位尺寸约为 3×3，Secondary 约为 4.5×4.6。仍有少量 GT 没有有效 Feature 支持，但不能把全量性能问题归因于 64×64 小框。
8. **当前最合理的后续顺序是：先统一 mapping 代码和 GT 支持诊断，再做 Empty-Cell Loss Mask 的单变量实验，然后做 1 张 WSI 的真正可学习性验收。** 目前还不能把 12 张 WSI 的过拟合结果称为“已经充分过拟合”，也不应仅凭当前结果继续做新的全量训练。

作为本轮审计的背景，上一轮结果是：12 张 WSI 的历史控制实验约为 Center F1=0.798、IoU F1=0.745，但两类数量同时完全正确只有 5/12；正式 Test 在阈值 0.5 时 Center F1 约 0.484，历史报告中的 Primary/Secondary 平均 Count MAE 约 1.31，真实 Total Count MAE 约 2.207。这些数字说明模型已经能学习到部分目标，但不能证明监督和计数流程已经充分通过；本报告不修改这些历史结果。

## 1. 审计对象和输入 provenance

### 1.1 正式项目和正式实验

| 项目 | 实际路径/值 |
|---|---|
| 当前项目 | `/data2/lyt/TLS_Detection_Starter` |
| 正式 Manifest | `/data2/lyt/TLS_Detection_Starter/data/TLS_Instance_Clean_v1/all_labeled.csv` |
| Train / Val / Test | `train.csv` / `val.csv` / `test.csv` |
| 正式 Split | 195 / 57 / 29 张 WSI，共 281 张 |
| Feature | `/data2/lyt/TLS_Detection_Starter/outputs/prepath/full/features/pt_files/h-optimus-1` |
| Coordinates | `/data2/lyt/TLS_Detection_Starter/outputs/prepath/full/coords/patches` |
| 正式 Baseline V1 | `experiments/fcos_standard_control_v1/full_baseline_v1/run_40ep_20261119_1507/` |
| 最佳 checkpoint | `checkpoints/best.pt`，epoch 29 |
| Torch / Torchvision | `2.3.0+cu121` / `0.18.0+cu121` |
| 输入维度 / 类别数 | 1536 / 2 |
| 标签映射 | Primary=0，Secondary=1 |

正式 run-local `provenance.json` 是本报告记录训练配置的唯一依据；根目录旧 `config.yaml` 与该 run 的部分字段不一致，不能用旧 config 代替 run-local provenance。

正式 Split 文件 SHA256：

- `train.csv`: `2c11239c1a544fef695be7cadf60ad740a34df5ac22058d3b3fd420310faffd`
- `val.csv`: `4d214facfdb708912fb206fb95579bcca73a5ef47d45b698b577c35b19bf7e35`
- `test.csv`: `2ba8ba46194929b7d3880226af2c4aed23a7d46c53793715bfeb8197aa221399`

形式完整性检查结果：

- `all_labeled.csv`：281 行数据，281 个唯一 `slide_id`；
- Train / Val / Test 互不重叠；
- 全部 281 行都能找到 Feature 和 Coordinates；
- 本轮没有使用旧版 284 张汇总作为正式统计；
- 当前报告中的全量统计只来自 `TLS_Instance_Clean_v1` 的 281 张正式 Split。

项目根目录不是 Git 仓库，因此不存在可记录的 TLS 项目 commit。正式训练脚本和主要输入适配文件已记录 SHA256；PrePATH 子目录有自己的 Git 版本。

### 1.2 实际 PrePATH 版本和本地改动

项目内实际保留的 PrePATH 位于：

`/data2/lyt/TLS_Detection_Starter/third_party/PrePATH`

PrePATH commit：`9beb0ad5e71d2b49374511cfc36febddc59eb8cf`

当前 PrePATH 工作树有三个本地改动文件：

- `datasets/dataset_h5.py`
- `extract_features_fp_fast.py`
- `models/h_optimus_1.py`

这些改动主要是多进程读取、进度输出、Feature/Coordinates 保存持久化和 H-Optimus/timm 兼容性处理；本轮检查的坐标生成文件 `wsi_core/WholeSlideImage.py` 和 `wsi_core/wsi_utils.py` 没有显示为改动文件。需要注意：因此当前 Feature 提取过程是“以 PrePATH 为基础并有项目本地改动”，不能严谨地称为完全未改动的上游 commit。

## 2. 当前真实架构

正式 Baseline V1 的实际链路为：

```text
PrePATH H-Optimus-1
    [N,1536] Feature + H5 [N,2] Level-0 Patch 左上角坐标
        ↓
Linear(1536→128) → LayerNorm → GELU
        ↓
按统一 Grid Cell 做 Scatter Mean
        ↓
Feature Grid [128,H,W] + Validity Mask [1,H,W]
        ↓
拼成 [129,H,W]
        ↓
自定义 FeatureGridFPN，正式 V1 仅一个 stride-1 level
        ↓
Torchvision 0.18 FCOSHead / FCOS Loss / Target Assignment / Decode / NMS
        ↓
Primary / Secondary 两类检测和计数
```

这里的 `grid_dim=128` 是每个 Grid Cell 的投影通道数，不是空间网格的 `H×W`。空间 `H×W` 由 WSI 的 `level_dim / patch_size_level0` 计算，而不是固定 128×128。

正式 full baseline 的关键适配在：

- `src/tlsdet/feature_io.py:11-19,43-66`：读取 `[N,D]` Feature、H5 Coordinates 和 attrs；
- `src/tlsdet/model.py:21-56`：GridSpec、Scatter Mean、Projector 和 Mask；
- `src/tlsdet/model.py:100-127`：自定义 FPN；
- `src/tlsdet/model.py:130-223`：Torchvision FCOS 包装；
- `experiments/fcos_standard_control_v1/full_baseline_v1/full_baseline_train.py:25-66`：正式 V1 的模型子类、Patch Center 映射和 GT 转换。

正式 run 使用的模型不是师姐完整 VFNet+FCOS+MIL pipeline，而是只保留 Torchvision FCOS 分支和当前 TLS 项目自己的训练脚本。

## 3. PrePATH Feature/Coordinates 生产流程审计

### 3.1 Patch 坐标的真实定义

PrePATH `wsi_core/WholeSlideImage.py` 的实际逻辑是：

1. `process_contour()` 先用 `cv2.boundingRect(cont)` 得到一个组织 contour 的 `start_x,start_y`；
2. 以这个 contour 的起点建立 `x_range` 和 `y_range`；
3. `x_range=np.arange(start_x, stop_x, step_size_x)`，`y_range=np.arange(start_y, stop_y, step_size_y)`；
4. `process_coord_candidate()` 直接返回 `(x,y)`；
5. H5 `coords` 保存的就是这个 `(x,y)`；
6. `extract_features_fp_fast.py` 通过 `DataLoader(shuffle=False)` 读取 patch，`collate_features()` 用同样的 batch 顺序堆叠图像和坐标，再分别保存 Feature 和 Coordinates。

因此：

- H5 `(x,y)` 是 Patch 左上角，不是 Patch 中心；
- 坐标单位是 Level-0 坐标；
- Patch 实际覆盖区域是 `[x,x+patch_size_level0]×[y,y+patch_size_level0]`；
- Feature 行和 Coordinate 行在提取脚本中按同一 DataLoader 顺序保存；
- 当前代码没有发现 Feature/Coordinates 的全局行置换问题。

### 3.2 名义 Patch Size 和名义 Sampling Step

PrePATH `configs/resolution.py` 中：

```text
20x: patch_size=256, step_size=256
40x: patch_size=512, step_size=512
80x: patch_size=1024, step_size=1024
```

`create_patches_fp.py` 的 `adjust_size()` 返回对应的 `(patch_size, step_size)`，并传入 `process_contour()`。所以从提取配置看，名义 sampling stride 与 patch extent 相同，没有证据表明这是一个统一 overlap patch 方案。

但是，保留下来的 Feature Coordinates 只包含通过 tissue contour 筛选的 Patch。不同 contour 使用不同的 bounding rectangle 起点，另外组织内部还会缺少被筛掉的候选 Patch。因此相邻保留坐标的差值不能直接当作 nominal stride。

### 3.3 正式 281 张 H5 属性

对正式 281 张 H5 的实际属性读取结果：

| 属性 | 结果 |
|---|---:|
| `patch_level=0` | 281 / 281 |
| `downsample=(1,1)` | 281 / 281 |
| `patch_size=512` | 141 张 |
| `patch_size=1024` | 140 张 |
| H5 `level_dim` | 281 / 281 有效 |
| `Feature.shape[1]=1536` | 281 / 281 |
| Feature dtype | 281 / 281 为 `torch.float32` |
| Feature 全部 finite | 281 / 281 |
| Feature/Coordinate 行数匹配 | 281 / 281 |
| 重复坐标 | 0 / 281 |

正式数据 Feature 总行数为 5,817,707；这不是说所有这些 Patch 都应该落在连续密集的组织网格上，而是所有保留 Patch 的 Feature/Coordinate 对能够逐行对应。

### 3.4 相邻坐标差和多 phase

正式审计统计了每张 WSI 的 unique x/y 坐标差、最近邻距离和 `coord mod patch_size_level0` phase。

- 281 张中 280 张存在多个 `(x mod stride, y mod stride)` phase；
- phase pair 数量中位数为 10，P95 为 26，最大为 49；
- dominant phase share 中位数约 0.554，P25 约 0.512；最低约 0.271；
- 这说明很多 WSI 并不是一个单一全局 phase 的规则网格；
- 这与 PrePATH 每个 contour 从 `boundingRect` 自己的起点开始扫描的源代码行为一致；
- 这不是坐标整体错位，而是采样 lattice 的局部 phase 不同。

实际 unique coordinate interval 中也能看到小于 nominal Patch Size 的差值和大于 nominal stride 的跳跃。例如，某些 512 Patch WSI 的相邻 unique x/y 差最小只有个位数或几十像素，而最大差值可以达到数万像素。这主要是坐标筛选后留下的邻接差，不代表 Patch 真正使用了个位数的 sampling stride，也不代表所有 Patch 发生了重叠。

因此后续代码必须同时记录：

- H5/PrePATH 的 nominal Patch extent；
- PrePATH 配置的 nominal step；
- 实际保留坐标的邻接差；
- Feature Grid 的逻辑 stride。

不能把其中任意一个统计量不加区分地称为“真实 stride”。

## 4. 当前 Adapter 与师姐项目逐模块对比

师姐代码包来源：

`D:\Desktop\病理\淋巴癌检测分割_VFNet_FCOS\VFNet_FCOS\src.zip`

SHA256：`CFFE70B0DC2796E5090B13654CEF021679D821F6FAB972AD554B011095C570BD`

实际审计的文件为 `src/VFNet_FCOS/feature_io.py`、`models.py`、`pipeline.py` 和文档。

| 模块 | 师姐项目真实实现 | 当前 TLS 项目真实实现 | 判断 |
|---|---|---|---|
| Feature 输入 | `Tensor` 或 dict 的 `features/feature/embeddings`，规范为 `[N,D]` | 同样支持 Tensor/dict，最终转为 `[N,D]` | 基本相同，可复用思路 |
| Feature 维度 | 默认面向 H-Optimus `[N,1536]` | 正式数据 `[N,1536]` | 兼容 |
| H5 Coordinates | 读取 `coords`，并读取 `patch_size/downsample/level_dim` | 同样读取这些 attrs | 基本相同 |
| 坐标语义 | 文档和 IO 将坐标视为 Level-0 左上角；`centers` 属性为 `coords+patch/2` | 同样；formal V1 的 Grid 映射使用 Patch Center | 语义一致，但映射调用不同 |
| Grid 尺寸 | `ceil(level_dim/stride)` | `ceil(level_dim/stride)` | 相同 |
| Grid stride | 由 pipeline 传入；师姐代码没有证明 TLS 的 nominal stride | 正式 V1 使用 `patch_size_level0` | 当前做法与 PrePATH nominal step 一致，但仍需区分筛选后间隔 |
| 坐标到 Cell | 师姐 `floor(coord/stride)`，使用 Patch 左上角 | 通用基类仍是 `floor(coord/stride)`；formal V1 重写为 `floor((coord+patch/2)/stride+0.5)` | 不是完全相同；formal V1 的改动是必要适配 |
| Projection | `Linear → LayerNorm → GELU`，Scatter 前 | `Linear → LayerNorm → GELU`，Scatter 前 | 基本完全相同 |
| Scatter | `index_add` 后除以 count，重复 Cell 取 Mean | 同样 | 基本完全相同 |
| Validity Mask | `counts>0` 后拼成额外通道 | 同样拼成额外通道 | 构建相同；Loss 使用都未实现 |
| 输出 Shape | `[1,grid_dim+1,H,W]` | `[1,grid_dim+1,H,W]` | 满足 FCOS 输入要求 |
| FPN | `_FeatureGridFPN` 每一 stage 首个 Conv stride=2，多层 pyramid | formal V1 只有一个 stride-1 level，首层不下采样 | 不应直接复制；TLS 需要保留空间分辨率 |
| FCOS 类别 | `num_classes=1`，单类别正样本 | `num_classes=2`，Primary=0/Secondary=1 | 师姐 FCOS 不能直接用于 TLS 双类别 |
| Anchor size | `size=stride`；在 stride=1、size=1 时会出现零宽/高风险 | formal V1 使用 `anchor_size=2` | 当前正式设置修正了 Torchvision 0.18 的 size=1 风险 |
| Target Assignment | 交给 Torchvision FCOS | 交给 Torchvision FCOS 0.18 | 核心可复用，但监督 Mask 仍需独立适配 |
| Loss Mask | 没有 | 没有；Mask 只是输入通道 | 已确认的共同缺口 |
| 完整 pipeline | VFNet 主干 + FCOS 补充 + MIL，单类别检测/分类流程 | FCOS-only 双类别检测计数 | 不能把师姐完整项目直接接入 |

### 4.1 是否可以复用师姐的 FeatureGridProjector？

可以，而且当前 TLS 的 `FeatureGridProjector` 实际上已经与师姐实现基本相同：

```text
projected = GELU(LayerNorm(Linear(feature)))
grid[cell] = mean(projected features in cell)
mask[cell] = 1 if cell has at least one feature else 0
output = concat(grid, mask)
```

因此没有必要为了“使用师姐代码”再复制一份同样的 Projector。当前最小、可控的做法是：保留当前 Projector 的实现，只统一其坐标映射入口，并在下一轮独立实验中增加 Loss-level validity mask。

不能直接复用师姐整个 `FeatureGridFCOS`，原因是：

1. 师姐代码的单类别 Head 不满足 Primary/Secondary 两类任务；
2. 师姐的 coordinate mapping 是左上角 `floor`，与正式 V1 选择的实际 FCOS Anchor 适配不同；
3. 师姐 FPN 首层下采样，可能改变 TLS 在网格中的空间尺度；
4. 师姐的 `size=stride` 在当前 Torchvision 0.18、stride=1 场景存在 size=1 零宽 Anchor 风险；
5. 师姐完整 pipeline 还包含 VFNet 和 MIL，变量远多于本项目的 FCOS-only 控制实验。

## 5. 坐标映射和 FCOS Anchor 审计

### 5.1 Torchvision 0.18 的实际 Anchor

实际安装源码：

`/usr/local/lib/python3.10/dist-packages/torchvision/models/detection/anchor_utils.py`  
`/usr/local/lib/python3.10/dist-packages/torchvision/models/detection/fcos.py`

AnchorGenerator 的关键行为是：

```python
shifts_x = torch.arange(0, grid_width) * stride_width
shifts_y = torch.arange(0, grid_height) * stride_height
```

所以在 formal V1 的单层 stride-1 feature map 上，Anchor 的中心是整数网格位置 `0,1,2,...`，不是默认假设的 `(i+0.5,j+0.5)` cell center。

formal V1 使用 `anchor_size=2`。Torchvision 的 zero-centered base anchor 为 `[-1,-1,1,1]`，宽高有效；没有使用师姐代码中 stride=1、size=1 的零宽 Anchor。

### 5.2 正式 V1 的实际映射

正式 full baseline 的实际代码为：

```python
centers = coords + patch_size_level0 / 2
xy = floor(centers / stride + 0.5)
indices = (row=xy_y, col=xy_x)
```

其中：

- `origin=(0,0)`；
- `stride=patch_size_level0`；
- Feature Grid Cell 位置与解码出的 FCOS Anchor 处在同一个绝对 WSI Level-0 坐标体系；
- GT BBox 使用同一个 `boxes_level0 / stride` 转换；
- formal V1 使用 raw tight axis-aligned BBox，不再额外扩大 GT。

因此 formal V1 没有把 Feature 用一种 Origin/Stride、GT 又用另一种 Origin/Stride。当前的主要风险不是已证实的 GT/Feature 全局坐标错位，而是 Patch center 被量化到整数 Anchor 的空间误差，以及不同 contour phase 造成的局部 lattice 不一致。

### 5.3 四种映射的正式 281 张数值对照

以下统计对每张 WSI 先计算 Patch Center 到实际整数 Anchor Center 的误差，再对 281 张 WSI 的“每张 slide 平均误差”做汇总。因此这里的 mean/median/P95 是 slide-level mean 的分布，不是把所有 5.8M Patch 简单混合后的单 Patch 分布。

| 映射 | 解释 | X 误差 mean / median / P95 (px) | Y 误差 mean / median / P95 (px) |
|---|---|---:|---:|
| `floor(coord/stride)` | 师姐/旧基类左上角映射 | 715.9 / 638.2 / 1272.3 | 726.6 / 645.2 / 1259.6 |
| `floor(center/stride)` | Patch Center 向下取整 | 360.2 / 320.6 / 743.4 | 376.6 / 334.7 / 758.6 |
| `floor(center/stride+0.5)` | formal V1 当前最近整数 Anchor | 213.8 / 188.5 / 467.6 | 196.6 / 174.1 / 404.0 |
| 每 slide 最佳单一 phase | 仅作几何下界诊断，不用于训练 | 74.4 / 62.3 / 214.2 | 78.5 / 65.5 / 217.3 |

解释：

- 当前 formal V1 映射明显优于左上角 floor；
- 最佳 phase 诊断进一步降低误差，说明局部 sampling phase 确实存在；
- 但 280/281 张 WSI 有多个 phase，最佳单一 origin 不是所有 Patch 的真实共同 origin；
- 最佳 phase 结果不能作为“把 Origin 调到某个数就会变好”的证据，更不能通过 Test F1 选择 Origin；
- 如果未来要实验 Origin-aware mapping，必须同时修改 Feature Grid、GT、Anchor decode 的绝对坐标恢复，并用纯几何单元测试验证，不能只改 Feature 放置位置。

### 5.4 当前映射问题的判定

**结论：当前 formal V1 没有被证明存在统一全局坐标偏移；但代码存在映射重复定义，数据存在局部 phase，量化误差是明确的适配风险。**

所以：

- 不需要重新提取 H-Optimus Feature；
- 不应把师姐的左上角 floor 直接替换回正式 V1；
- 下一轮必须把 formal V1 使用的 mapping 提炼成唯一共享函数；
- Origin-aware 只能作为一个单独的几何对照，不应与 Empty-Cell Mask 同时改动。

## 6. Feature Grid Occupancy 和 Scatter Collision

### 6.1 Occupancy

正式 281 张结果：

| Split | WSI 数 | 全局 occupancy mean | 全局 occupancy median | Feature 包围盒内 occupancy mean | 包围盒内 median |
|---|---:|---:|---:|---:|---:|
| Train | 195 | 30.55% | 29.78% | 34.86% | 34.06% |
| Val | 57 | 28.48% | 27.02% | 31.96% | 31.67% |
| Test | 29 | 28.45% | 29.54% | 32.48% | 33.43% |
| All | 281 | 29.91% | 29.26% | 34.02% | 33.66% |

因此全局约 70% Cell 为空是当前 WSI 全幅 Grid 与组织区域稀疏采样共同造成的合理现象，不能单独作为 Feature 提取错误的证据。

但当前正式输入没有可信 tissue mask：

- H5 中只有坐标和 attrs，没有对应的 tissue mask；
- XML TLS 标注不能充当完整 tissue mask；
- 因此不能仅凭 occupancy 统计判断空 Cell 是 WSI 背景还是组织筛选留下的缺口。

### 6.2 Scatter Collision

全量 281 张：

- Feature 总数：5,817,707；
- 有效 Cell：5,816,548；
- 其中只有一个 Feature 的 Cell：5,815,391；
- Collision Cell：1,157；
- Collision Cell 占有效 Cell：约 0.02%；
- 最大单 Cell Feature 数：4；
- 发生 collision 的 WSI：98/281。

这说明 `Scatter Mean` 会造成信息合并，但大多数 Cell 没有碰撞，且碰撞规模整体很小。它应被保留为当前成熟 Adapter 的 baseline 行为，不应在没有单变量证据前改为 max、sum 或 attention aggregation。

Collision 的可能来源与当前坐标 phase 一致：不同 contour 的坐标经过绝对 WSI stride 量化后可能进入同一逻辑 Cell。它是适配层的真实信息损失点，但不是目前最优先的全量失败解释。

## 7. GT、Feature 支持和 FCOS Target Assignment

### 7.1 GT 总体统计

正式 281 张共有 2878 个 TLS GT：

- Primary：2179；
- Secondary：699。

GT BBox 由 XML Polygon 转成 tight axis-aligned BBox，代码位置为 `src/tlsdet/annotations.py:19-58`。当前 formal V1 不取整、不强制扩大 GT，直接除以 `spec.stride` 传给 Torchvision FCOS。

Primary 的 BBox 尺度（以 nominal Patch stride 为单位）：

- Train 中位宽/高约 `2.95 / 2.92`；
- Val 中位宽/高约 `3.16 / 3.05`；
- Test 中位宽/高约 `3.74 / 3.38`；
- 只有约 0.3% 的 Primary 宽或高小于 1 个 Patch stride，且没有 GT 同时宽高都小于 1。

Secondary：

- Train 中位宽/高约 `4.64 / 4.57`；
- Val 中位宽/高约 `4.68 / 4.83`；
- Test 中位宽/高约 `4.10 / 4.05`；
- 没有 Secondary 宽或高小于 1 个 Patch stride。

因此正式 281 张中，之前怀疑的 64×64 极小框不是主流 GT 尺度问题；但 H-Optimus 一个 Patch 是整个 Patch 的聚合表征，不能把“Patch 覆盖 TLS”直接等价为“Feature 充分表达 TLS 细节”。这是后续表征能力实验要验证的事，不是当前 Feature IO 错误。

### 7.2 Patch 覆盖和有效正样本支持

来自正式 281 张 Split 的 GT coverage/assignment 审计：

| 指标 | 数量 | 占全部 GT |
|---|---:|---:|
| 全部 GT | 2878 | 100% |
| BBox 与任何 Patch 矩形无交集 | 111 | 3.86% |
| GT 中心所在 Grid Cell 无 Feature | 159 | 5.52% |
| 没有任何有效 Feature 支持的 FCOS 正样本 | 134 | 4.66% |
| Torchvision 官方 assignment 无正样本 | 8 | 0.28% |

按类别，最需要关注的是 Train Primary：

- 1839 个 Primary 中有 115 个没有有效 Feature 支持的正样本；
- 16280 个官方正样本 Anchor 中有 1639 个为空 Cell；
- Secondary 的空正样本比例明显低于 Primary。

全正式集合的 FCOS 正样本 Anchor 共 28704 个，其中 2035 个落在没有直接 Feature 的 Cell，约 7.09%。这不是“全部 GT 都无法训练”，但足以使监督语义不干净。

这里要区分三件事：

1. **Patch 覆盖 TLS**：Patch 矩形与 GT 有空间交集；
2. **GT 拥有有效 Feature 正样本**：按当前映射，某个被 FCOS assignment 选中的 Anchor Cell 有直接 Feature；
3. **GT 拥有官方 FCOS 正样本**：Anchor center 落在 GT、满足 center sampling 和 scale range。

三者不是同一个条件。Patch 覆盖不保证 center anchor 恰好落在 GT 内；有 Feature 也不保证当前量化后的 Cell 被 assignment 选为正样本；没有有效正样本也不能反过来证明 H-Optimus 提取失败。

### 7.3 Torchvision FCOS Target Assignment 和 Loss

实际 Torchvision 0.18 `fcos.py` 的行为为：

1. Anchor center 必须落在 GT BBox 内；
2. 还要通过 center sampling radius；
3. 还要满足该 level 的 scale range；
4. 多个 GT 同时匹配时按最小 GT area 选择；
5. 未匹配位置 `matched_idx=-1`；
6. `FCOSHead.compute_loss()` 用 `foreground_mask = matched_idx >= 0`；
7. 分类 focal loss 对所有位置计算，未匹配位置作为 Background；
8. GIoU 和 centerness 只对 foreground 计算，分母是 foreground 数量。

当前 formal V1 确实调用了 Torchvision 的官方 `FCOS.forward`、`compute_loss`、`FCOSHead.compute_loss`、官方 BoxCoder Decode 和官方 NMS。没有发现把 Faster R-CNN 的 background=0 编号习惯错误地搬进来；Primary=0、Secondary=1 对当前两类 FCOS 是有效的 foreground class index。

## 8. Validity Mask 的真实作用和问题

当前流程：

```text
Feature coordinates
    ↓
valid_grid[cell] = 1 if there is a Feature
    ↓
Mask 作为 Feature Grid 的第 129 个输入通道
    ↓
FPN / FCOS Head
```

当前 Mask 没有进入：

- FCOS target assignment；
- classification background loss；
- regression loss 的 foreground 选择；
- centerness loss 的 foreground 选择。

所以当前训练中：

- 有 Feature 的正样本：正常参加三项 Loss；
- 有 Feature 的负样本：正常参加 Background classification；
- 空 Cell 的负样本：也参加 Background classification；
- 空 Cell 的正样本：也参加 classification、regression、centerness；
- FPN 卷积后空位置还可能获得邻近有效 Feature 的上下文。

最后一点很重要：不能简单把所有空 Cell 从输入或预测中删掉。空 Cell 可能在 FPN 中承载邻域上下文，应该优先处理的是**它们是否应该贡献监督**，而不是先把它们从 Feature Grid 中抹掉。

### 8.1 这个问题是否已经证实？

已证实的是“Mask 不是 Loss Mask，空 Cell 参加普通背景/正样本监督”。

尚未证实的是“它单独造成了多少性能下降”。因此当前应把它标记为：

- 机制层面：Confirmed；
- 性能贡献：需要单变量 Empty-Cell Loss Mask 实验确认。

推荐的最小改法是独立实验副本：

1. 保持 Feature Grid、映射、FCOS Head 和官方 assignment 不变；
2. 从同一 mapping 生成 `valid_anchor_mask`；
3. classification focal loss 只在 valid Anchor 上计算；
4. regression/centerness 只在 `foreground & valid_anchor_mask` 上计算；
5. 没有有效正样本的 GT 单独记入 `uncovered_gt.csv`，不伪造 Feature、不自动扩大 GT；
6. 全 1 mask 单元测试必须与官方 FCOS Loss 数值一致；
7. 全 0 mask 单元测试必须 finite、可 backward；
8. 单个有效正样本测试必须确认空正样本不再产生三项 Loss。

这项修改不应直接改 torchvision site-packages，也不应覆盖 Baseline V1。

## 9. 当前 FCOS 是否是成熟实现？

结论是“核心成熟，外围适配是项目自定义”。

### 9.1 已复用的成熟部分

formal V1 已经复用 Torchvision 0.18 的：

- FCOS Head；
- classification focal loss；
- center sampling / scale range / min-area target assignment；
- GIoU regression loss；
- centerness loss；
- BoxCoder decode；
- score filtering；
- class-aware NMS；
- detections-per-image 限制。

### 9.2 自定义部分

当前仍有以下项目适配：

- H-Optimus `[N,1536]` 到稀疏 Spatial Grid 的 Scatter；
- Linear/LN/GELU projection；
- Mask 作为输入通道；
- 自定义单层 stride-1 FPN；
- Patch Center 到 FCOS Anchor 的映射；
- no-resize transform；
- regression bias 初始化为 1.0；
- formal run 的 post-processing 配置。

因此当前结果不好时，不能只说“FCOS 不好”，也不能只说“Feature 提取不好”。更准确的分层是：

```text
前端 Feature/Coordinates：数据完整性通过，局部 phase 真实存在
中间 Adapter：Projector 成熟可复用；mapping 有重复实现；Mask 未进入 Loss
后端 FCOS：官方核心已复用；输入网格和监督语义仍需项目级适配
```

## 10. 当前问题的优先级

| 优先级 | 问题 | 当前代码/证据 | 是否已证实 | 对检测/计数的影响 | 建议 |
|---|---|---|---|---|---|
| P0 | 坐标映射有两套实现，存在实验路径回退风险 | `src/tlsdet/model.py:32-35` 是左上角 floor；formal V1 `full_baseline_train.py:46-52` 是 center-nearest | 代码差异已证实；formal V1 当前使用后者 | 不同训练/推理入口可能把 Feature 放到不同 Cell | 下一轮前提炼唯一 mapping 函数，加入 Anchor Center 单元测试；不改原始数据 |
| P0 | 134 个 GT 没有有效 Feature 支持的正样本，8 个无官方正样本 | 正式 2878 GT coverage/assignment 统计 | 已证实 | 这些 GT 在当前监督下不能要求“正常完整学习”；会污染过拟合判断 | 单独列 uncovered GT；先做可学习子集验收；不要伪造 Feature |
| P1 | 空 Cell 仍参与 Background classification；空正样本仍参加定位监督 | Mask 只拼成输入通道；Torchvision FCOS Loss 未接 Mask；2035/28704 正样本落在空 Cell | 机制和数量已证实，性能贡献未证实 | 可能引入大量不可靠背景和正样本信号，尤其影响 Primary | 独立实现 Empty-Cell Loss Mask，只改 Loss 过滤，保持 assignment/Head 不变 |
| P1 | 多 contour phase 使单一 Origin 不能完全贴合采样 lattice | 280/281 WSI 多 phase；best phase 几何误差低于 origin0 | 多 phase 已证实；是否主因未证实 | Patch center 到整数 Anchor 有额外量化误差，可能影响定位/计数 | 先保留绝对 Origin=0 作为可解释 baseline；再做 Origin-aware 单变量几何对照，必须同步 Feature/GT/decode |
| P1 | Formal mapping 的 Anchor center 误差不是零 | Torchvision shifts 从 0 开始；formal 当前 nearest origin0 的 slide-level mean 约 X=214、Y=197 px | 已证实，部分是网格量化的必然结果 | 对小目标和边界目标影响更大 | 不通过调 F1 选 Origin；用纯几何测试和 1-slide fit 验证 |
| P2 | Scatter Mean 对碰撞 Cell 有信息损失 | 1157/5,816,548 valid cells collision，最大 4 | 已证实但规模很小 | 少数局部位置可能混合不同 Patch 表征 | 当前 baseline 保留 Mean；后续单变量比较，不作为当前主因 |
| P2 | 1536→128（历史控制中也有 64）可能压缩表征 | `FeatureGridProjector` Linear 投影；无信息瓶颈实验 | 仅假设 | 可能限制类别区分和细节表达 | 在 mapping/mask/1-slide fit 通过后再做维度对照 |
| P2 | Patch-level Feature 对 Patch 内 TLS 细节有混合 | Feature 是整 Patch 的 H-Optimus 表征；GT 大小统计显示多数 TLS 跨多个 stride，但不等于细节充分 | 表征限制已知，影响未量化 | 可能造成小 TLS 漏检或 Primary/Secondary 混淆 | 后续比较 patch 尺度/多特征聚合，不先改主架构 |
| P2 | 后处理/置信度校准影响最终计数 | 历史诊断显示阈值改变会显著改变 FP/Recall | 已证实是结果因素，但不是 Adapter 正确性问题 | 影响 Test count 和 joint exact | 只用 Val 选择阈值；与 Adapter 修复分开记录 |

## 11. 对用户提出的八个核心问题的直接回答

### 11.1 当前 70% 空 Cell 是否合理？

作为全幅 WSI Grid 的全局统计，基本合理：全量平均 occupancy 29.91%，Feature 包围盒内为 34.02%。但因为没有可信 tissue mask，不能把它进一步解释成“70% 都是 WSI 背景”。真正需要修正的是空 Cell 被当作普通 Background 监督，而不是 occupancy 数字本身。

### 11.2 当前 Feature Grid 是否符合实际 Patch Sampling？

大方向符合：Grid 尺寸来自 H5 `level_dim`，stride 使用 PrePATH 的 nominal Patch extent，Patch 坐标是左上角 Level-0，Feature 和坐标逐行对应。

不完全规则的地方是 phase：PrePATH 每个 contour 使用自己的 bounding rectangle 起点，导致保留下来的坐标在全局 WSI 上有多个 phase。因此 Grid 的绝对坐标体系是合理的，但不能假定所有 Patch 都来自一个统一 `(0,0)` 规则 lattice。

### 11.3 师姐的 Feature Grid 方案能否直接复用？

Projector、H5 IO、Scatter Mean、Mask 构建可以复用；完整 FCOS/VFNet pipeline 不能直接复用。尤其不能直接把师姐的 `floor(top_left/stride)` 作为当前正式 TLS FCOS 映射，也不能直接使用单类别 Head、stride2 FPN 或 size=1 anchor 设置。

### 11.4 Origin=0 是否需要改变？

目前没有足够证据直接把 formal V1 的 Origin=0 改掉。Origin=0 是当前绝对 WSI 坐标和 FCOS decode 的可解释共同原点；当前 mapping 与 GT 使用一致。

但是，多 phase 和最佳 phase 几何诊断说明 Origin=0 不是所有 PrePATH contour 的采样 lattice 起点。它是一个值得做单变量实验的适配风险，而不是已经证明的全局错误。若改变，必须同时改变 Feature、GT 和 decode 的坐标恢复。

### 11.5 Scatter Mean 是否合理？

作为成熟、简单、可复现的 baseline 合理。当前 collision 只占有效 Cell 的约 0.02%，不支持把 Mean 判定为当前主要失败原因。后续可以做 Mean vs 其他聚合的单变量实验，但不应和 mapping/mask 同时改。

### 11.6 Validity Mask 应该参与哪些训练环节？

建议参与 Loss 的有效监督选择：

- 有效 Feature 的负样本：保留 Background classification；
- 空 Cell 的负样本：忽略 classification background；
- 有效 Feature 的正样本：保留 classification/regression/centerness；
- 空 Cell 的正样本：不参与正常三项 Loss；
- 无有效正样本支持的 GT：单独记录，不伪造支持。

不建议第一步就把空 Cell 从 FPN 输入中删除，也不建议改变官方 Target Assignment。

### 11.7 当前 TLS 的空间尺度是否适合 FCOS？

总体适合做一个 baseline：Primary/Secondary 的典型 BBox 尺寸大于一个 nominal Patch stride，官方 FCOS 单层也能得到多个正样本。少量 GT 没有有效支持，且 Patch Feature 是混合表征，说明仍有分辨率风险，但不是所有 TLS 都小于 64×64 或无法被监督。

### 11.8 中间适配层怎样整改才保证一致？

最小整改顺序：

1. 把 formal V1 的 Patch Center → nearest integer FCOS Anchor mapping 抽成唯一函数；
2. Feature、GT、decode 都从同一个 `GridSpec` 和同一个 absolute Origin/stride 定义派生；
3. 保留 Projector、Scatter Mean、Mask input channel 不变；
4. 在独立模型副本中添加 valid-anchor mask，只改变 Loss 的监督有效性；
5. 单独输出 uncovered/no-valid-positive GT 清单；
6. 通过 1-slide 学习能力验收后，再扩展 4-slide、12-slide，最后才考虑全量。

## 12. 下一步实施顺序和验收标准

### Step 1：统一 mapping 入口，不训练

新建独立实验代码，不能覆盖 Baseline V1：

- 只保留一份 `patch_center_to_anchor_index()`；
- 显式记录 `origin=(0,0)`、`stride=patch_size_level0`、Patch 左上角语义；
- 对 Torchvision 0.18 实际 Anchor 做单元测试：Cell `(r,c)` 的 Anchor Center 必须是 `(c*stride,r*stride)`；
- 检查 Feature/GT/decode 三者的 absolute coordinate round-trip；
- 检查 collision 和每 GT 的 valid positive 支持。

验收：不改变原始输入，mapping 结果可复现；base formal mapping 与独立函数完全一致。

### Step 2：建立 uncovered GT 清单，不训练

输出每个 GT：

- split、slide_id、类别、BBox；
- Patch 矩形交集数量；
- center cell 是否有 Feature；
- 官方正样本数；
- 有效 Feature 正样本数。

验收：134 个 no-valid-feature-positive GT 和 8 个 no-positive GT 可逐项追踪；它们不被误写成正常 Background。

### Step 3：实现 Empty-Cell Loss Mask 的独立副本和单元测试

保持：Feature Adapter、mapping、Origin、stride、Head、Target Assignment、Decode、NMS、优化器和数据不变。

验收：

- 全 1 mask 与官方 FCOS Loss 数值一致；
- 全 0 mask 无 NaN、可 backward；
- 单有效正样本测试符合预期；
- no-valid-positive GT 被记录，而不是被伪造。

### Step 4：1 张 WSI 可学习性实验

这一步是后续训练，不属于本轮审计。建议从一张 GT/Feature 支持完整、无严重 collision 的 WSI 开始：

- 不使用数据增强；
- 固定 FP32；
- 固定更新次数；
- 同时记录 loss 三分量、正样本数、有效正样本数、梯度、预测分数、TP/FP/FN；
- 分别对“全部 GT”和“可实现 GT 子集”统计。

验收重点不是单一 F1，而是可实现 GT 是否能稳定得到正确类别和数量，且预测位置集中到 GT 附近。

### Step 5：4 张、12 张 WSI 逐级扩展

只有 Step 4 通过后，再分别做 4 张和 12 张；每一级都只改变样本数量，不同时改模型结构或维度。

### Step 6：重新评估全量泛化

只有小规模可学习性通过后，才使用 195/57/29 正式 Split 做新的全量对照。Test 只做最终独立报告，不用于反复调 Origin、阈值或 Loss。

## 13. 最终判定

当前中间适配层不是“完全错误”，也不是“已经完全验证”。准确的判定是：

```text
Feature 提取和逐行配对：通过
H5 坐标定义和 Patch 覆盖语义：通过
nominal Patch size/step 来源：已确认
全局单一规则网格假设：不成立，存在 contour-local phase
formal V1 当前 Feature/GT/Anchor absolute mapping：基本一致，但存在量化和 phase 风险
Projector/Scatter Mean：与成熟师姐实现基本相同，可复用
FCOS 核心：Torchvision 0.18 原生核心已复用
Validity Mask 参与 Loss：未实现，已确认是训练监督缺口
“所有 GT 都可被当前监督完整学习”：不成立，至少 134 个 GT 缺少有效 Feature 正样本支持
```

因此，当前最可能的瓶颈顺序是：

1. 空 Feature Cell 被作为普通监督位置使用；
2. mapping 代码重复以及多 contour phase 带来的空间量化风险；
3. 部分 GT 在当前采样/Anchor 体系下不可实现；
4. Patch-level Feature 对 TLS 细节的表征限制；
5. 后处理和置信度校准；
6. 最后才是 64/128 投影维度或更大的架构优化。

本轮结论支持的下一步不是重新提取 Feature，也不是直接再跑全量，而是先做独立的 mapping consolidation + Empty-Cell Loss Mask 单变量验证，再进入 1 张 WSI 的可学习性验收。

## 14. 审计产物

服务器上的只读产物：

- `/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v2/feature_adapter_audit_20261119/feature_sampling_grid_stats.csv`
- `/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v2/feature_adapter_audit_20261119/feature_sampling_grid_summary.json`
- `/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v2/feature_adapter_audit_20261119/formal_manifest_integrity.json`
- `/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v2/coordinate_mapping_audit_20261119/coordinate_mapping_summary.json`
- `/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v2/coordinate_mapping_audit_20261119/coordinate_mapping_slide_stats.jsonl`
- `/data2/lyt/TLS_Detection_Starter/experiments/fcos_standard_control_v1/diagnostics_v2/empty_cell_loss_mask_plan.md`

本报告：

`/data2/lyt/TLS_Detection_Starter/reports/diagnostics/feature_adapter_system_audit.md`
