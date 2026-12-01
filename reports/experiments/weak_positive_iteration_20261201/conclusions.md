# Weak Positive Learning：最终结论

本轮已完成Train几何审计、加权训练Smoke Test、同初始化B6/WP25/WP50单Seed筛选、WP50三Seed训练、冻结Encoder/Attention的Classifier-only对照、固定工作点评价、逐GT变化和WSI配对Bootstrap。未读取Test，未改变FCOS、Feature、旧Manifest或旧checkpoint。

## 数据是否可用

在8844条Train proposal记录中，去除重复Bag、明确不确定样本、多GT歧义、与现有Background Bag冲突的记录后，得到749个保守Weak Positive：真实FCOS 395个，GT-derived 354个。主训练仅使用395个真实FCOS，覆盖323个GT、114张WSI；其中219个GT原本没有Strong Positive。中等门槛可得到455个真实FCOS和358个GT-derived，但本轮没有为了增加数量而放宽主实验。

保守门槛要求最大单Patch交叠比例及Bag Footprint并集覆盖GT Polygon的比例均不低于0.25。Union覆盖不重复累计重叠Patch面积。真实FCOS保守样本的平均Polygon覆盖为86.95%，中位Bag Size为28；它们虽未满足旧中心支持门槛，仍有明确几何证据。几何支持不等于组织学纯度。

Strong保持原规则。主实验每epoch沿用1600个原GT采样位置，再加入192个随机Weak-only GT；每个GT最多一次，正负各1792个Bag。WP25/WP50对新增Weak分别赋0.25/0.50权重，按sum(weight*CE)/sum(weight)计算。原B6强样本和背景前缀保持一致。因总步数从50增至56，收益不能完全归因于权重参数本身。

## 三Seed Ensemble：同阈值、同NMS的变化

| 方法 | 阈值 | TP/FP/FN | Recall | Precision | F1 | FP/WSI | Count MAE |
|---|---:|---|---:|---:|---:|---:|---:|
| B6 ensemble |0.25|412/614/137|75.05%|40.16%|0.5232|10.77|9.28|
| WP50 ensemble |0.25|418/594/131|76.14%|41.30%|0.5356|10.42|9.07|
| B6 ensemble |0.37|387/507/162|70.49%|43.29%|0.5364|8.89|7.42|
| WP50 ensemble |0.37|390/473/159|71.04%|45.19%|0.5524|8.30|6.91|

全部使用Box NMS IoU=0.50，1964个真实FCOS候选、57张WSI、549个GT，以及原greedy中心距离<=2×Patch匹配规则。因此这张表中的变化来自训练后分数变化及其排序对同一NMS的影响，不是新增后处理搜索。

0.37下新增检出11个GT，同时丢失8个，净增3个；FP减少34个。配对WSI Bootstrap的F1差值95%区间为[0.0046,0.0284]，Recall差值区间为[-0.0117,0.0226]。当前证据更支持精度/F1改善，尚不足以认定Recall稳定提高。模型选择与Bootstrap复用了Validation，不能替代独立Test结论。

历史候选标签口径下，WP50 ensemble AUROC=0.7831、AUPRC=0.6648；B6为0.7766、0.6554。去除不确定/ROI-overlap候选后的可靠标签指标与Confusion Matrix另见candidate_classification_metrics.csv，不能与全候选指标混用。

## WP25和分类头对照

WP25修正后在Seed42最佳Recall-qualified epoch为3，F1=0.5341，仅比Control的0.5331高0.0010，不扩展Seed。原selector在某epoch无Recall合格工作点时会回退到无约束最高F1，导致低Recall epoch覆盖合格checkpoint。已修正评分，并仅在独立WP25_recall_guard目录重跑；旧WP25全部保留。WP50与B6最终选中epoch均满足Recall门槛，此修正不改变它们的checkpoint。

Classifier-only保持B6 Seed42 Encoder/Attention冻结，继续训练线性分类层。最佳F1约0.5331，没有超过原B6的0.5331，AUPRC从0.6636降至0.6549；未发现仅调整分类头就能解决问题的证据，停止该方向。没有新增复杂模型。

## 原73个强支持FN的结论

它们不是Weak Positive。在B6 Seed42上，这组样本平均logit margin为-1.789，P(TLS)均值0.209；只有22个处于|margin|<=1，68/73的embedding更靠近几何背景中心。部分候选Attention已经集中于TLS，但聚合表征/分类得分仍呈背景特征。描述性中心距离不能证明原始Feature不可分，更不能证明信息不可恢复。

同阈值0.37下，B6 ensemble和WP50 ensemble在原73个GT中都只检出13个，仍有60个Binary rejection。因此Weak Positive带来的整体改进没有解决这组主要分类难例。单纯改阈值或再训练线性头目前证据不足。

## 最终配置与限制

推荐保留WP50三Seed概率平均，默认threshold=0.37、Box NMS=0.50；需要更高召回时使用0.25，并接受FP/WSI升至10.42。单模型在0.37下的Recall范围63.02%–71.40%，阈值稳定性仍不足，不建议用任一单Seed替换ensemble。所有原有B6和更早Balanced基线继续保留。

Checkpoint为HPC：

`/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/weak_positive_iteration_20261201/WP50/seed_42/best.pt`

`/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/weak_positive_iteration_20261201/WP50/seed_43/best.pt`

`/data2/lyt/TLS_Detection_Starter/experiments/fcos_adapter_repair_v1/weak_positive_iteration_20261201/WP50/seed_44/best.pt`

Best epoch分别为3、1、5。准确Hash、配置、固定阈值指标与变异度见model_index.json、training_config.json和seed_statistics.json。73个Bag原始Patch Feature、Attention和全部候选Embedding仅保留在HPC的validation_representations.pt，不上传GitHub。

下一轮应针对原73类强支持但被拒绝的情况，先用Train中的对应困难正样本做低权重Instance辅助监督的小规模对照；同时补齐相同更新步数的Control，以区分数据覆盖和训练预算的作用。当前没有证据支持重新训练FCOS或更换MIL架构。
