# 本轮结论与可复现实验索引

本轮实际完成了 Attention/Footprint 诊断、训练 Smoke Test、三个单 Seed 对照，以及筛选后 WSI-balanced 方案的三个 Seed 训练。模型均保持现有 Gated ABMIL，候选池保持 Joint FCOS E4 的1964个真实候选；Test未读取。GPU4有约10GB余量时启动，无需等待整卡空闲。

## 最终系统结果

| 系统 | TP | FP | FN | Recall | Precision | F1 | FP/WSI | Count MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 原始 Binary ensemble，无新增去重 |388|714|161|70.67%|35.21%|0.4700|12.53|10.89|
| 历史 Center connected-component 1×Patch |386|620|163|70.31%|38.37%|0.4965|10.88|9.46|
| 新 B6 ensemble + Box NMS 0.50，阈值0.37 |387|507|162|70.49%|43.29%|0.5364|8.89|7.42|
| 旧 ensemble + Box NMS 0.50，阈值0.37 |378|452|171|68.85%|45.54%|0.5482|7.93|6.51|

Recall-first选择新B6方案，相对原始无去重系统少1个TP、少207个FP，Count MAE减少3.47。Balanced继续保留旧ensemble+NMS。新方案比旧NMS多找回9个TLS，也多55个FP，没有构成全面Pareto优势。不要将所有收益归因于训练：去重本身已有明显贡献。筛选中的B0同样使用去重和固定网格选择，B6相对同Seed B0的F1仅提高约0.012；B1仅提高约0.006且Recall略降，暂不扩展该方向。

## Attention提供的证据

对73个Binary rejected FN，冻结Seed42模型中，TLS Polygon内Patch平均占Bag的21.90%，却获得56.42%的Attention；59/73个候选高于均匀注意力的期望比例。全部73个Bag都有中心法未计入、但Footprint与Polygon相交的Patch。因此不能把这组漏检全部解释为没有关注TLS，或把中心在Polygon外的Patch当作纯背景。Attention分析是单模型描述性证据，不证明Feature不可分，也不证明Attention监督会改善检测。

背景FP的“真背景”仍是现有空间标注规则下的几何分类，未进行组织学复核。本轮没有把278个Validation FP加入训练；B6只使用原有干净Train Background，按WSI均匀选择，再在WSI内抽Bag。未重复旧Top20%+25%的Phase2方案。

## 稳定性及不确定性

B6三个Seed各自Recall-qualified选点：Recall均值74.38%±2.94个百分点，F1均值0.5310±0.0020，AUROC 0.7698±0.0073，AUPRC 0.6498±0.0123。这里是各自工作点的均值，不等于ensemble工作点。Recall-first ensemble的WSI bootstrap 95%区间：Recall [64.64%,75.19%]，F1 [0.4763,0.5900]。区间较宽，尚不能宣称训练改善具有独立测试集上的确定收益。

## 代码审计发现与限制

历史Phase2调用load_binary_model时排除了classifier参数，因此旧Phase2实际上重置了二分类层。历史结果未改写。本轮从相同Region-Augmented初始化比较Phase1采样策略，冻结二分类诊断则strict=True加载完整权重。

新实验支持last.pt恢复模型、optimizer、随机数状态；每张WSI Feature在进程中首次读取后缓存，Validation Bag加载一次，避免每Epoch重复磁盘读取。首次实验因缺少shapely在训练前失败，安装依赖后重启，失败日志保留。Shapely版本2.1.2。

本轮限定6 Epoch、Patience2；B0/B1为Seed42筛选，B6扩展到42/43/44。没有执行B2-B5、上游候选参数扫描或FCOS重新训练，这是控制本轮范围与成本的主动选择。现有54个近邻proposal miss仍无法由下游采样解决。最终逐GT状态见final_gt_trace.csv；支持不足归因仍需与attention_forensics.csv联合解释，不能将所有Binary rejection都视为聚合缺陷。

## 模型位置

Recall-first使用三模型概率平均，均为：

`/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/tls_detection_iteration_20261130/B6_wsi_balanced/seed_{42,43,44}/best.pt`

对应best epoch为4、1、5。Balanced使用历史seed42 Phase2、seed43 Phase1、seed44 Phase2的best.pt组成旧ensemble。所有工作点配置、Hash和bootstrap区间保存在model_index.json；原始实验checkpoint只保留在HPC。

下一步最值得验证的是Train-only的、具有明确Patch Footprint支持的低权重Weak Positive，对照现有B6采样；动机来自73个rejected FN已有较强TLS Attention，以及中心支持遗漏实际交叠Patch。应该保留当前两个系统工作点进行对照，并先单Seed筛选。当前没有足够证据支持更换模型或重新训练FCOS。
