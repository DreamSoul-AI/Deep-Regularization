# 二分类选列与原始随机森林评估

研究问题是在相同的真实数据划分和选列预算下，两个已有二分类实现交给同一个随机森林后排名如何。沿用 Passemiers 等人 [Feature-Selection-Benchmark 的运行入口](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/real-data-benchmark.py)和[制表方法](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/make-real-benchmark-table.py)。

| 数据集 | 随机森林训练行 | 缩量选列训练行 | 选列训练批量 | 验证行 | 输入列 | 选列数 |
|---|---:|---:|---:|---:|---:|---:|
| ARCENE | 100 | 75 | 64 | 100 | 10,000 | 7,000 |
| MADELON | 2,000 | 1,500 | 64 | 600 | 500 | 20 |
| DEXTER | 300 | 225 | 64 | 300 | 20,000 | 10,000 |
| DOROTHEA | 800 | 600 | 16 | 350 | 100,000 | 50,000 |
| GISETTE | 6,000 | 4,500 | 64 | 1,000 | 5,000 | 3,500 |

原始挑战赛的 train 用于拟合，valid 用于最终评价。为降低开销，两种选列器使用相同的分层 75% 训练子集，抽样种子 51966，按原顺序拟合，行号保存在分数文件。选列器的标准化仅使用该子集。下游随机森林仍在全部官方训练行上标准化、拟合并在官方验证集上评价。归档基线的选列器使用全量训练集，主表名次带有这一训练预算差异。缩量前已完成的全量实验在[全量对照](full/README.md)中单列。MADELON 是原挑战赛人工构造的任务，按原仓库的 real-data 清单纳入。

- **我们的方法**沿用 [32 通道条件去噪实现](https://github.com/diaoenmao/Deep-Regularization/tree/2c376cbf3d009ca5c660ea90db4f50028864bde6/docs/ours-vs-lasso/flow-dimension-dag/source/numerical)。五项统一使用实现默认的 XOR 正则强度和种子 0。输入预训练 1,500 步，联合预热 3,000 步，ADMM 6,000 步，按每列门控绝对值乘首层权重块范数打分。
- **LassoFlexNet**沿用[团队已有数值二分类复现](../LASSOFLEXNET.md)，用 `sequential_feasible` 顺序近端、种子 1，训练折内分层 80/20 选模。稠密预训练最多 200 轮，正则路径 12 点，每点最多 100 轮，早停耐心 20。选验证 BCE 最低的正则路径模型，取跳连系数绝对值。该行注明本地复现版本。[模型](../../../src/lassoflexnet.py) · [拟合实现](../../../experiments/ranking_lassoflexnet.py)
- 两种方法都按原脚本的 NumPy 排序规则选取末尾 K 列，保留列顺序。下游随机森林在原训练集上用所选列训练 500 棵树，种子为 51966（十六进制 CAFE）。主分数为 AUROC 与平均精确率的几何平均。按原表 float32 精度计算排名，同分并列，每格名次等于严格高于该分数的方法数加一。
- 既有方法使用原制表脚本列出的 21 种。各自归档缺失的格子留空。六个多分类数据集保留原分数。Mice Protein 和 COIL-20 的已存留出标签在不同方法间不一致，因此这两项只列成绩、不排跨划分名次。

两个新方法沿用现有训练环境生成每列分数。在该环境重放上游 RF 选列和 RF 预测时，ARCENE、DEXTER 和 DOROTHEA 的逐样本概率与归档有差异。[训练环境的重放记录](rf-replay.json)

最终选列排序与下游随机森林统一采用 NumPy 1.24.4、SciPy 1.10.1 和 scikit-learn 1.3.2。使用这个组合从头重跑五项上游 RF 选列及下游 RF，全部验证样本的预测概率与原始 JSON 完全一致。[最终评估环境的逐项核验](rf-evaluation-check.json)

输入文件和版本见 [运行清单](manifest.json)。[训练与随机森林评估入口](../../../experiments/ours_vs_lasso/real_benchmark.py) 接受原始数据根目录、上游原始结果目录、冻结源码缓存目录、输出目录、数据集和方法。[汇总入口](../../../experiments/ours_vs_lasso/report_real_benchmark.py) 用逐样本预测独立复算两项指标，用逐列分数复查选出的 K 列。

表中的批量是设定值。Flow 每步有放回抽样。LassoFlexNet 在内部训练折内无放回分批，ARCENE 的 75 行再分为 60 行拟合、15 行选模，因此实际训练批量为 60。缩量实验的内部验证按小批量前向，再拼接预测计算整个验证折的 BCE。

DOROTHEA 的两种方法均在完整的 10 万列上训练。Flow 最初在 CPU 上启动，显卡可用后结束尚未出分的 CPU 作业。12 月 5 日的 GPU 作业在第 5,000 步后中断。12 月 6 日从种子 0 重新开始，按 1,500、3,000 和 6,000 步运行三个阶段，分别在输入预训练和标签预热完成时保存检查点。

重跑时在主机内存中保存干净输入的空间基函数值及预热掩码，按批送入 GPU。计算公式、随机抽样顺序和优化器沿用冻结实现。用 34 行、71 列的小矩阵运行两种缓存方式，逐位核对了模型权重、门控、列范数、ADMM 状态和特征分数。正式评估只读取完整训练产生的列分数。

### 复核已有成绩

[分数与排名折线图](comparison.png)和[矢量版](comparison.pdf)只覆盖五项均已完成的二分类比较。在仓库根目录运行 `python experiments/ours_vs_lasso/plot_real_benchmark.py` 即可从逐样本预测和 [scores.csv](scores.csv) 重新核对 15 组分数和两种本地方法的名次，并生成两种格式的图。

在仓库根目录使用上述随机森林评估环境。将 `BENCHMARK` 替换为上游固定版本的目录，下列命令直接读取已保存的分数、行号和逐样本预测，生成可与主表比较的副本。

```text
python experiments/ours_vs_lasso/report_real_benchmark.py --benchmark BENCHMARK --profile reduced --run docs/ours-vs-lasso/real-benchmark/evidence --control docs/ours-vs-lasso/real-benchmark/evidence --out .tmp/real-benchmark-recheck
```
