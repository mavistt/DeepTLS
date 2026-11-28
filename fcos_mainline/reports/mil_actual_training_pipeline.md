## Material Passport

- 目的：准确说明 E11 + MIL v2 的输入、候选生成、bag 构造、训练隔离和融合，避免把 MIL 说成端到端联合训练。
- 范围：当前单层 stride-1 主线；明确排除多尺度 FPN、GFL、HookNet。
- 证据优先级：源码与 checkpoint provenance > 已保存日志/预测 > 本轮只读推理。
- 生成时间：2026-11-23；本轮未修改历史代码、Feature、XML、Coordinates、Split 或 checkpoint，未启动训练。
- 结论标签：`[FACT]` 为代码/文件直接证实；`[INFERENCE]` 为基于证据的解释；`[NOT PROVEN]` 表示现有材料不能定量支持。

# MIL 实际训练流程


## 完整流程图

```text
E11 FCOS checkpoint（已单独训练，推理时冻结）
        │
        ├─ FCOS candidate score ≥ 0.20
        │   NMS 已在 FCOS 内部执行；每 WSI 最多100候选
        │
        ├─ 读取同一 WSI 的 XML Polygon
        │   point-in-polygon：候选框 center 命中 → Primary/Secondary
        │   不命中但靠近 GT → uncertain background；其余 → background
        │
        ├─ 候选框扩展 0.5×自身宽高
        │   取 center 落在扩展框内的原始 patch rows
        │   空 bag → 最近最多8个 patch fallback
        │
        ├─ Raw H-Optimus Feature [N,1536] 按 bag_indices 切片
        │   不经过 128 projection，不经过 FPN，不读 FCOS hidden map
        │
        ├─ TLSCandidateMIL
        │   Linear 1536→256 → GELU → Dropout(.1)
        │   gated attention: tanh(value 256→128) × sigmoid(gate 256→128)
        │   score 128→1；每个 bag 内 softmax attention 加权池化
        │   Linear 256→3 → Background / Primary / Secondary
        │
        ├─ CrossEntropy(weight=[0.5,1,1])，只更新 MIL 参数
        │
        └─ 系统输出 fg_score = FCOS candidate score × max(P(Primary),P(Secondary))
```

## 源码事实

**[FACT]** 候选构建：`build_mil_dataset_e11.py:13-18,41-67,76-119`。E11 v2 实际使用 threshold=0.20、uncertain radius=1.0×patch、neighbor expansion=0.5、fallback=8、background ratio=3.0。训练集保留所有 positive，再取 safe background；uncertain background 不作为 Train negative。

**[FACT]** E11 v2 数据审计：Train 195、Val 57，candidate_total=4697；Train used candidates：Background 1047、Primary 1611、Secondary 664；Val candidates：Primary 306、Secondary 168、Background 510、Uncertain 72。候选 bag 中的特征是原始 H-Optimus 1536-D。

**[FACT]** MIL 网络：`src/tlsdet/model.py:234-307`。Gated ABMIL 具体为 value `Linear(256,128)+Tanh`、gate `Linear(256,128)+Sigmoid`、score `Linear(128,1)`，对每个候选的 ragged bag 单独归一化，再 `Linear(256,3)` 分类。

**[FACT]** 训练：`train_mil_v2.py:29-70`。每个 WSI cache 一次处理；AdamW lr=1e-4、wd=1e-4、seed=42、梯度裁剪10、最大30 epochs、Val Macro F1 early stopping patience5。E11 MIL v2 的 best epoch=6，Val Macro F1=0.549885；test 在该 run 中 deferred，没有写入 test metric。

**[FACT]** FCOS 没有在 MIL 训练脚本中被加载或反向更新；脚本只从 cache 的 `feature_path`/`coords_path` 读原始 features，然后优化 `TLSCandidateMIL`。因此“Single-class + MIL”不是端到端联合训练。

## MIL 错误归因

1. **第一阶段漏检**：GT 没有进入 E11 candidate 集，MIL 永远无法恢复；需先看 candidate recall。
2. **第二阶段背景过滤**：candidate 有了但被 MIL 判 Background，表现为 detector proposal recall 尚可而 foreground probability 低。
3. **Primary/Secondary 混淆**：candidate 被保留但 argmax 选错前景类；看 confusion matrix，而非只看最终框数量。
4. **分数融合/阈值**：系统最终使用 FCOS score 与 MIL foreground probability 的乘积；任何工作点变化都会改变 Precision/Recall，但不等于网络结构变化。

当前 E11 v2 run 的 Val MIL confusion matrix 为 `[[213,209,160],[47,238,21],[16,23,129]]`（行是真实类，列是预测类），说明 Background rejection、Primary/Secondary confusion 和第一阶段 candidate coverage 必须分开汇报。

## 与其它 MIL 分支的边界

`stage2_mil_v2_hard_background` 是后续 hard-background 分支，不应和这里的 E11 `mil_data_e11_thr020 / mil_v2_run_v2` 混为一个实验；它改变了候选/背景政策，不能拿来证明原始 E11 MIL 的行为。
