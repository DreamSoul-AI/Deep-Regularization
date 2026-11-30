# 当前方法加 dropout 与 benchmark 的维度对照

在这一批结果中，当前方法在 128 维同时找回 XOR 和 Ring 的全部真特征。512 维时 Ring 仍有 91.67%，XOR 为 25.00%，两种混合任务低于图中三条外部基线。作为兼顾两种单任务的取舍有依据，高维混合任务的代价也较大。

![四种方法在四个任务上的维度与恢复率](dimension-recovery.png)

| 四任务等权平均 Recall@K | 128 维 | 512 维 |
|---|---:|---:|
| 当前方法 + dropout | 79.17% | 41.32% |
| Random Forest | 78.47% | 63.89% |
| LassoNet | 51.39% | 45.14% |
| TreeSHAP | 73.61% | 52.08% |

每个点均为 1000 样本下的六折平均。K 依次为 2、2、4、6。当前方法仅在 128 和 512 维有测量点；空心圆标出实际维度。不同维度独立生成数据。三条外部曲线延续 DAG 图的参照方法，直接读取原 benchmark 的 bestK 历史结果。它们与当前方法的输入文件及拟合过程没有逐折配对，不能由均值差异判断显著性。

来源：[当前方法逐折结果](../results.jsonl) · [固定 benchmark 的原始结果目录](https://github.com/DreamSoul-AI/Deep-Regularization/tree/555ba11e8872bd6618cd721bd3b08f7128db9e6b/Feature-Selection-Benchmark/results) · [四个任务的完整图点](points.json) · [绘图脚本](../../../../experiments/ours_vs_lasso/plot_dimension_recovery.py)。图中 60 个外部点与仓内已归档的逐点记录核对，8 个当前方法的点从保存的选中特征重算。
