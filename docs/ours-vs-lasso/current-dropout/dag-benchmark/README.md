# DAG 当前方法与 benchmark 的特征恢复率

在 1000 个样本、2000 个特征的六折均值上，chain 的 Top-7，当前开 dropout 与 CancelOut sigmoid 按一位小数均为 16.7%；Top-14 时 CancelOut softmax 为 23.8%，当前开 dropout 为 21.4%。chain+fork 的 Top-81 和 Top-162，当前开 dropout 为 12.1% 和 17.7%，各预算下 16 种外部神经网络方法中的最高值分别为 9.9% 和 14.8%。

![DAG 的两档特征预算与六折平均恢复率](dag-recovery.png)

横轴是允许选入排名的特征数。左图的分母始终是 7 个 chain 标注特征，右图始终是 81 个 chain+fork 标注特征。每条线连接同一方法在两个已评价预算下的六折平均恢复率。浅灰实线显示其余 13 种神经网络方法，灰色虚线保留 5 种非 NN 参照，有些数值重合。

| 方法 | chain Top-7 | chain Top-14 | chain+fork Top-81 | chain+fork Top-162 |
|---|---:|---:|---:|---:|
| **当前方法 + dropout** | 16.7% | 21.4% | 12.1% | 17.7% |
| Saliency maps | 14.3% | 14.3% | 9.9% | 13.0% |
| Integrated gradient | 14.3% | 16.7% | 9.7% | 13.8% |
| DeepLift | 14.3% | 16.7% | 9.7% | 13.8% |
| Input × Gradient | 14.3% | 14.3% | 9.1% | 13.4% |
| SmoothGrad | 14.3% | 14.3% | 9.7% | 13.6% |
| Guided backpropagation | 14.3% | 14.3% | 9.9% | 13.0% |
| Deconvolution | 14.3% | 14.3% | 9.9% | 13.0% |
| Feature ablation | 14.3% | 14.3% | 9.1% | 13.6% |
| Feature permutation | 11.9% | 16.7% | 9.3% | 14.2% |
| Shapley value sampling | 14.3% | 16.7% | 9.1% | 13.6% |
| LassoNet | 14.3% | 14.3% | 6.8% | 11.1% |
| Concrete Autoencoder | 2.4% | 11.9% | 4.9% | 8.0% |
| FSNet | 0.0% | 0.0% | 3.9% | 9.3% |
| CancelOut (softmax) | 9.5% | 23.8% | 7.0% | 12.1% |
| CancelOut (sigmoid) | 16.7% | 19.0% | 9.7% | 14.8% |
| DeepPINK | 14.3% | 14.3% | 8.4% | 12.3% |
| Random Forest（非 NN 参照） | 21.4% | 40.5% | 12.8% | 17.9% |
| TreeSHAP（非 NN 参照） | 28.6% | 42.9% | 13.4% | 17.3% |
| mRMR（非 NN 参照） | 16.7% | 19.0% | 6.6% | 11.5% |
| Mutual information（非 NN 参照） | 14.3% | 14.3% | 7.0% | 10.3% |
| Relief（非 NN 参照） | 14.3% | 14.3% | 6.8% | 9.5% |

**数据来源与可比性**。16 种外部神经网络方法直接取自固定版本的 DAG 结果表，保留表中一位小数。benchmark 在全数据上做标准化、每折重新置换特征；当前方法用训练折标准化并沿用历史 DAG 的一次固定列置换。两边都使用普通六折，表中差异适合作为历史参照。benchmark 的双倍预算使用其保存的第二组评分，部分方法可随预算给出不同的分数。[benchmark 原表](https://github.com/DreamSoul-AI/Deep-Regularization/blob/555ba11e8872bd6618cd721bd3b08f7128db9e6b/Feature-Selection-Benchmark/tables/table-dag-1000.tex) · [评测实现](https://github.com/DreamSoul-AI/Deep-Regularization/blob/555ba11e8872bd6618cd721bd3b08f7128db9e6b/Feature-Selection-Benchmark/main-benchmark.py)

当前方法沿用已经确认的 dropout 配方。六个已保存检查点的哈希、输入身份和单倍预算选中列均已复核；从同一有效幅度排名读取双倍预算。六折合计命中分别为 7/42、9/42、59/486 和 86/486，四个读出均无边界并列。此次新增训练为零。[当前配方](../PROTOCOL.md) · [原逐折结果](../results.jsonl) · [作图数据](plot-data.json) · [绘图脚本](../../../../experiments/ours_vs_lasso/plot_dag_benchmark.py)

从仓库根目录运行 `python -m experiments.ours_vs_lasso.plot_dag_benchmark` 可用轻量数据重新作图。传入 `--refresh` 可从固定 Git 表及开、关 dropout 的六对本机检查点重新提取数据。
