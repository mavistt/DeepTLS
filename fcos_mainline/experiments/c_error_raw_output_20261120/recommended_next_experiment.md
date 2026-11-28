# Recommended Next Experiment

## Decision

先不改 Grid、Target Assignment、Feature 提取、NMS、Adapter 或官方 FCOS Head/Loss。下一轮唯一优先实验是：用相同 seed、相同数据、相同代码和相同配置，把正式 Baseline 完整执行到 40 Epoch，再重新做 C 类原始输出审计。

## Evidence

- C 类 GT：165。
- 正样本最高联合分数低于 0.4：159。
- 明确的 NMS/阈值过滤证据：1。
- 正常 TP 对照：247。
- 正式配置为 40 Epoch，但当前 history/checkpoint 只到 Epoch15，且 checkpoint 没有 optimizer/scheduler state；因此当前性能不能视为完整训练基线。

## Controlled Plan

1. 独立保存新的 40-Epoch run；不覆盖 Epoch15 Baseline。由于旧 checkpoint 没有优化器状态，不能宣称无损续训，应按原初始化策略重跑。
2. 先跑 1-slide、4-slide、12-slide 回归，确认基础记忆能力不退化。
3. 再用 10 张困难 Train 和 7 张未见困难 Val 比较 C 类分数、Count MAE、Joint Exact、FP/FN。
4. 若完整训练后低联合分数明显改善，根因主要是训练未完成；若仍然存在，再只修改一个 Loss/优化变量。
5. 若高分但回归框仍偏离，再单独设计回归尺度实验；若只有少量候选被删除，再做后处理对照。

## Stop Rules

不使用 Test 调阈值，不同时修改多个模块；若 1/4/12 回归退化，保留冻结 Baseline，不进入全量训练。
