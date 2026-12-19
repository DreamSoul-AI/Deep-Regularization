# 512 维 Gate Flow Matching

六个既有输入折上，模型训练完给 512 列的分数全部为 0。移除可见数值前后，每折的速度 MSE 也完全相同。这版模型没有利用其他已知列来预测隐藏列。

## 方法

使用既有 Ring/XOR 的六个输入折，数据种子 1、2 各取第 0、2、4 折。两任务的输入、置换和真值位置相同，每个输入折只训练一次。训练行和标准化沿用对应数据折，标签真值只用于事后核对排名。

训练时随机把一行分为可见列和隐藏列。可见列先乘共享 gate，再经过已有 GatedMLP 的首层投影。对隐藏列，在高斯噪声与真实值之间线性插值，并让网络预测插值路径的速度。逐坐标的独立标准高斯速度为小模型提供初始边际路径，宽度 32 的网络学习剩余部分。训练时随机移除 20% 样本的全部可见数值，使同模型可以比较有无上下文。损失只计算隐藏列。本次门控随 Adam 学习，作为只替换生成目标与排名的初测。[Flow Matching 原论文](https://arxiv.org/abs/2210.02747)

终点从条件编码器直接读取每个原始列的 $A_j\lvert g_j\rvert$。同时记录未训练时的分数，以及外折固定掩码、噪声和时间下，移除可见数值前后的速度 MSE。后一项检验模型是否实际利用了可见列。隐藏列的插值状态是生成过程的状态，进入条件编码器的真实数值只来自可见列。

## 结果

模型有 68,768 个可训练参数，使用单线程 CPU、Adam、120 轮及原量级权重衰减 0.001。六折外折速度 MSE 范围为 1.5703–1.5832，逐折上下文增益均为 0。终点分数全同，AP 恒为正类比例 $2/512$。按固定列序打破并列时 Recall@2 都是 0%，这个数只反映并列规则下的位置。

这里的“重要”是指某原始列能帮助生成其他列。现有 Ring/XOR 的 $X$ 各列独立同分布，真列的特殊性出现在 $y$ 中。因此条件生成的最优解本来就无需跨列上下文。实测结论只覆盖这版网络、条件规则和训练配置。此次的诊断指标是速度预测误差，样本生成质量需要另外评价。[数据生成器](<../../../src/deep_regularization/feature_selection_data.py#L27>)

## 复跑

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -m studies.feature_ranking.ranking_flow_matching --output .tmp/ranking-flow-matching-replay
```

[运行脚本](<../../../studies/feature_ranking/ranking_flow_matching.py>) · [逐折分数、数据摘要与上下文误差](<20261130-flow-matching-ranking/results.json>)
