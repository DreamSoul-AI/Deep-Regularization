# 开关 dropout 后，四种任务的特征恢复率如何随维度变化

[打开交互式特征选择图谱](benchmark-explorer.html)。合成任务依次显示 XOR、RING、XOR+RING、XOR+RING+SUM。下载 HTML 后可离线打开。点击任一曲线或表中方法名，可查看对应的算法框架和实现入口。图谱包含四个合成任务、DAG 的两套标注和原 benchmark 的 11 个真实分类数据集。真实数据集使用已保存预测绘制 ROC，合成任务使用已核验的特征恢复率。[图谱生成入口](../../../../experiments/ours_vs_lasso/build_benchmark_explorer.py)

XOR+RING 在 128、256、512 维的最强外部神经网络对照是 LassoNet，依次为 50.00%、50.00%、33.33%。在 1024、2048 维，历史神经网络对照最高都为 4.17%（多种归因并列）；当前开 dropout 为 25.00%、29.17%，关 dropout 为 58.33%、41.67%。此处比较原 benchmark 的 16 种神经方法，128、512 维另含团队复现的 LassoFlexNet。各方法在原配置下测得。[LassoNet 原始结果](https://github.com/DreamSoul-AI/Deep-Regularization/blob/555ba11e8872bd6618cd721bd3b08f7128db9e6b/Feature-Selection-Benchmark/results/lassonet-ring+xor-1000.txt)

在同一有效 gate 上，dropout 的收益取决于任务。1024 和 2048 维时，打开 dropout 都能提高 RING 的恢复率，也都会降低 XOR+RING 的恢复率。XOR 在 1024 维只多找回 1 个真特征（六折共 12 次命中机会），到 2048 维两版六折均为 0。现有结果支持把 dropout 保留为可选配置，高维 XOR 的排名仍待解决。

![四种合成任务的维度与特征恢复率，绿线为开 dropout，红色虚线为关 dropout，灰线为 benchmark](dimension-recovery.png)

**图怎么读**。每个点是六折平均 Recall@K，即排名前 K 的特征找回了多少比例的真特征。K 等于各任务的真特征数。绿色空心圆为当前方法开 dropout，红色叉号为同一方法关 dropout。灰线显示原 benchmark 的 6 种神经选择器与 10 种神经网络归因，另用灰色虚线显示 RF、TreeSHAP、mRMR、MI、Relief 五种非 NN 参照；LassoNet 单列标识，另标出团队在 128、512 维完成的 LassoFlexNet 本地复现。两种有效 gate 在 256 维都没有测量点，穿过该位置的连线仅连接 128 和 512 维。[原始图点存档](points.json) · [本地 LassoFlexNet 说明](../../LASSOFLEXNET.md)

512 维的纯 XOR 与混合任务有不同的排序。纯 XOR 的 Top-2 恢复率为历史 LassoNet 100.00%、RF 16.67%；当前开 dropout 为 25.00%，关 dropout 为 0.00%。XOR+RING 的 Top-4 恢复率为历史 LassoNet 33.33%、RF 75.00%；当前两版分别为 20.83%、45.83%。2048 维纯 XOR 上，RF、LassoNet 和当前两版均为 0.00%。[RF 的纯 XOR 原表](https://github.com/DreamSoul-AI/Deep-Regularization/blob/555ba11e8872bd6618cd721bd3b08f7128db9e6b/Feature-Selection-Benchmark/results/rf-xor-1000.txt) · [LassoNet 的纯 XOR 原表](https://github.com/DreamSoul-AI/Deep-Regularization/blob/555ba11e8872bd6618cd721bd3b08f7128db9e6b/Feature-Selection-Benchmark/results/lassonet-xor-1000.txt)

真实数据 ROC 页按任务标明当前有效 gate 开、关 dropout 的预测是否可用。所用 11 个真实任务的历史预测文件中均无当前配方条目。早期 ADMM 输入组模型在 Madelon、Arcene、Gisette、Dexter 留有随特征预算变化的 AUROC 汇总；这些标量无法还原当前模型的逐样本 ROC。[真实数据预测存档](https://github.com/DreamSoul-AI/Deep-Regularization/tree/555ba11e8872bd6618cd721bd3b08f7128db9e6b/Feature-Selection-Benchmark/results/external-data) · [早期 ADMM 预算扫描](https://github.com/DreamSoul-AI/Deep-Regularization/blob/555ba11e8872bd6618cd721bd3b08f7128db9e6b/Feature-Selection-Benchmark/results/downstream/realworld_auroc_vs_k.json)

## 四任务等权平均

| 方法 | 128 维 | 256 维 | 512 维 | 1024 维 | 2048 维 |
|---|---:|---:|---:|---:|---:|
| 当前方法，开 dropout | 79.17% | — | 41.32% | 44.44% | 42.71% |
| 当前方法，关 dropout | 59.72% | — | 52.43% | 50.69% | 41.67% |
| LassoFlexNet，本地复现 | 28.47% | — | 17.01% | — | — |
| LassoNet | 51.39% | 54.17% | 45.14% | 13.19% | 8.33% |

1024 维的四任务平均，外部神经方法最高是 LassoNet 的 13.19%；2048 维是 Input × Gradient 的 9.38%。同一组历史数据中，LassoNet 在 512 维纯 XOR 做到 100%，当前开 dropout 是 25%，关 dropout 为 0%。外部方法与本轮数据、拟合过程未逐折配对，每档仅一个数据实例。这些结果适合定位任务差异，跨种子验证仍待完成。[固定版本的原始结果](https://github.com/DreamSoul-AI/Deep-Regularization/tree/555ba11e8872bd6618cd721bd3b08f7128db9e6b/Feature-Selection-Benchmark/results)

## 神经网络选择器的价值如何检验

单独看标准 XOR 的一列，标签的条件概率仍是二分之一；两列同时使用时，标签完全确定。能学习两列交互的预测网络有机会在训练中识别这组特征。LassoNet 用层级约束把输入列与隐藏通路绑定，STG 用可学习的随机门控制选列；两者都把特征选择与非线性预测放在同一训练目标里。当前方法在 2048 维纯 XOR 上两版都为 0%，网络能表示一种交互，与训练能否在有限样本中找到它，是两个需要分别验证的问题。[LassoNet](https://jmlr.org/papers/v22/20-848.html) · [STG](https://proceedings.mlr.press/v119/yamada20a.html)

当前最清楚的结果是对 RING 信号的恢复。模型显式提供中心化平方输入，与圆环的半径公式吻合；2048 维混合任务开 dropout 时，两组各有 12 次命中机会，RING 两列命中 5 次，XOR 两列仅 2 次。要判断有效 gate 的贡献，可以给 LassoNet 或 STG 同样的线性与平方输入，把同一原始列的两种表示作为一个选择单位，在相同新种子、训练预算和特征预算下逐折比较。面向实际应用，再用各方法选出的同样多的列重训同一 MLP，比较独立测试集上的预测表现。[当前模型](../../../../src/effective_gate.py) · [下游评价依据](https://proceedings.neurips.cc/paper_files/paper/2023/hash/82f39c7409155b74d15d73b048f06771-Abstract-Datasets_and_Benchmarks.html)

## 新增高维配对结果

| 任务 | 1024 维关 | 1024 维开 | 开 − 关（百分点） | 2048 维关 | 2048 维开 | 开 − 关（百分点） |
|---|---:|---:|---:|---:|---:|---:|
| XOR，K=2 | 0.00% | 8.33% | +8.33 | 0.00% | 0.00% | 0.00 |
| RING，K=2 | 91.67% | 100.00% | +8.33 | 75.00% | 91.67% | +16.67 |
| XOR+RING，K=4 | 58.33% | 25.00% | −33.33 | 41.67% | 29.17% | −12.50 |
| XOR+RING+SUM，K=6 | 52.78% | 44.44% | −8.33 | 50.00% | 50.00% | 0.00 |
| **等权平均** | **50.69%** | **44.44%** | **−6.25** | **41.67%** | **42.71%** | **+1.04** |

## XOR+RING 的四个真特征，哪些进了前四

混合任务只给一个标签。前两列落入圆环，或后两列满足 XOR 的符号和幅度条件，任一成立即为正例。与单项任务相比，圆环半宽从 0.1151 收窄到 0.0704，XOR 的乘积门槛从 0 提高到 0.0337。1024 维的 1000 个样本里，234 个仅满足 RING，198 个仅满足 XOR，88 个同时满足，480 个都未满足。另一组条件本身就足以让部分样本成为正例，因此每一组特征对混合标签提供的线索与单任务不同。[标签生成代码](../../../../src/feature_selection_data.py)

下表按每折保存的列置换，将前四名映回原始列号。箭头从关 dropout 指向开 dropout。每个维度做六折，每组两列，各有 12 次命中机会。最后一列是六折合计 24 个排名位置中落入噪声列的个数。

| 维度 | RING 命中（满 12） | XOR 命中（满 12） | 进入前四的噪声列 |
|---:|---:|---:|---:|
| 128 | 0 → 4 | 8 → 12 | 16 → 8 |
| 512 | 2 → 2 | 9 → 3 | 13 → 19 |
| 1024 | 9 → 5 | 5 → 1 | 10 → 18 |
| 2048 | 5 → 5 | 5 → 2 | 14 → 17 |

512 和 2048 维少掉的净命中都来自 XOR 组；1024 维两组各少 4 次。四档中四个真特征在每折的最终分数均大于零。下降发生在真特征与噪声列的相对排名上。一个可能的机制是，特征 dropout 每批以 0.6 的概率独立遮住每一列，一对特征同时通过这层掩码的概率只有 16%。这可能让模型更难从混合标签中学到 XOR 的两列交互。单任务训练也使用同样的掩码，现有结果只能定位排名变化，尚未分离标签组合、阈值变化与遮挡各自的作用。[dropout 实现](../../../../experiments/ours_vs_lasso/effective_gate_legacy_recipe.py) · [低维逐折结果](../results.jsonl) · [高维逐折结果](../highdim/results.jsonl)

## 比较条件与复核

每个任务、每档维度独立生成 1000 个样本，数据种子为 0。开关 dropout 在同一折共享训练数据、初始化和批次顺序，均使用 ReLU、240 轮全程 ADMM 和零 weight decay。每档只有一个数据实例，六折共享该实例。各档独立生成数据，跨维度的变化还可能包含样本差异。[当前方法配置](../PROTOCOL.md) · [高维实验协议](../highdim/PROTOCOL.md)

两档共新增 96 次拟合。已重载检查点核对分数，又根据每折选中特征与真实特征的交集重新计算恢复率。48 对高维结果全部通过核验，最终 Top-K 边界并列为 0。128、512 维的两版均复用已有结果。历史存档的 420 个点均已与原始文件核对，其中 16 种神经方法的 320 个点用于主要比较，5 种非 NN 方法的 100 个点一同展示。团队另有本地复现的 LassoFlexNet，在 128、512 维的结果见实验看板。[高维逐折结果](../highdim/results.jsonl) · [高维汇总](../highdim/summary.json) · [核验回执](../highdim/verification.json) · [128、512 维逐折结果](../results.jsonl) · [实验看板](<../../../实验看板 Deep Regularization.md>)

[实验入口](../../../../experiments/ours_vs_lasso/validate_highdim_dropout.py) · [环境与源码版本](../highdim/manifest.json) · [汇总脚本](../highdim/summarize.py) · [绘图脚本](../../../../experiments/ours_vs_lasso/plot_dimension_recovery.py)
