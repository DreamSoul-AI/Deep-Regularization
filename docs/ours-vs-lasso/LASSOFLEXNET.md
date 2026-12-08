# LassoFlexNet：本地基线与实验口径

2026年11月30日核对。**已纳入本地复现版，复用茂哥已完成的24折，不新增训练。**
固定名称为 `lassoflexnet_reimpl_sequential_feasible`。它不是作者官方代码，
也不因纳入 baseline 就获得与论文实现等价的认定。

## 代码来源

论文已收录于 [ICML 2026 / PMLR](https://proceedings.mlr.press/v306/lui26a.html)。
[官方仓库](https://github.com/BorealisAI/lassoflexnet)目前只有 README，仍写着
“code coming soon”。我们采用团队现有的
[模型实现](https://github.com/DreamSoul-AI/Deep-Regularization/blob/453935af4a477966bd1e4af3a7e465a28fc222a2/src/lassoflexnet.py)和
[训练入口](https://github.com/DreamSoul-AI/Deep-Regularization/blob/453935af4a477966bd1e4af3a7e465a28fc222a2/experiments/ranking_lassoflexnet.py)，
保留源码哈希和原始记录，不另写一套近似模型。

## 与 Feature-Selection-Benchmark 的真实数据集交集

2026 年 12 月 5 日核对。Passemiers 等人（Scientific Reports 2024）的 `Feature-Selection-Benchmark` 真实数据结果表包含下列 11 项。逐项对照 LassoFlexNet 的三组实验，按公开的数据集名称、来源和任务，能确认的共同数据集为 **0 个**。[作者的制表清单](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/main/make-real-benchmark-table.py) · [LassoFlexNet 定稿](https://proceedings.mlr.press/v306/lui26a.html)

| Feature-Selection-Benchmark 数据来源 | 数据集 | 选列与评价 |
|---|---|---|
| NIPS 2003 Feature Selection Challenge | ARCENE、DEXTER、DOROTHEA、GISETTE、MADELON | 分别保留 7,000、10,000、50,000、3,500、20 列，在挑战赛的验证划分上评估。MADELON 是人工构造的数据，计入原仓库这张表。 |
| 其他公开分类任务 | MNIST、Fashion-MNIST、ISOLET、COIL-20、Mice Protein、UCI HAR | 保留约一半输入列。图像、语音、蛋白表达及人体活动的具体数据版本与划分见加载脚本。 |

这 11 项均在所选特征上训练 500 棵树的随机森林，按测试或验证集的 AUROC 与平均精确率（AP）的几何平均值排名。运行入口当前默认只启用 DEXTER，制表入口列出全部 11 项。[运行入口](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/main/real-data-benchmark.py) · [论文的真实数据评价](https://doi.org/10.1038/s41598-024-82583-5) · [挑战赛对数据来源的说明](https://proceedings.neurips.cc/paper_files/paper/2004/file/5e751896e527c862bf67251a474b3819-Paper.pdf)

| LassoFlexNet 实验 | 对照的公开数据清单 | 与上述 11 项的交集 |
|---|---|---|
| §7.1 特征选择，12 项 | ALOI、California Housing、Covertype、Eye Movements、Gesture Phase、Helena、Higgs 98k、House 16H、Jannis、Microsoft、Otto、Year | 0。Gesture Phase 和手机活动识别 UCI HAR 是不同任务。 |
| §7.2 TabZilla，35 项 | 作者从 TabZilla 的 36 个 hard 分类任务中取 35 项。核对原始 36 项清单即可覆盖该子集。 | 0。以作者选用的 hard 子集为准。 |
| §7.3 TabReD，8 项 | ecom-offers、homecredit-default、homesite-insurance、cooking-time、delivery-eta、maps-routing、sberbank-housing、weather | 0。 |

§7.1 直接沿用 Cherepanova 等人的 **NeurIPS 2023** 特征选择 benchmark，与该文共享全部 12 项。上述 11 项出自另一套 benchmark。LassoFlexNet 的原表没有这 11 项的成绩；若把它加入 Passemiers 的真实数据主表，需要在相同划分与选列预算下产生排名，再交给同一随机森林评价。单独标明使用的 LassoFlexNet 实现即可区分作者成绩和团队复现。[12 项清单及数据版本，附录 B.1](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=15) · [TabZilla 官方 hard 任务清单](https://github.com/naszilla/tabzilla/blob/main/scripts/HARD_DATASETS_BENCHMARK.sh) · [LassoFlexNet 定稿，TabReD 表 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lui26a/lui26a.pdf#page=9)

在 Passemiers 的五个二分类任务上，本次重新训练两种选列器，并在相同的下游随机森林上评价。[真实数据分数与名次](real-benchmark/README.md) · [折线图](real-benchmark/comparison.png)

2026 年 12 月 6 日补充了 [NeurIPS 2023 的 Higgs 98k 二分类试跑](neurips23-higgs/README.md)。[论文与本地复现对照](neurips23-higgs/COMPARISON.md)分别列出端到端和取前 28 列后重训 MLP 的结果。ICML 表 8 同时出现加噪副本和二阶特征两种描述，保留表号及原数，避免直接跨表排名。

## “后训练”指什么

2026 年 12 月 1 日复核。LassoFlexNet §7.1 直接沿用 Cherepanova 等人的 NeurIPS 2023 性能导向特征选择 benchmark。两者共享 12 个真实表格数据集。LassoFlexNet 主比较涵盖随机噪声和二阶额外特征，各占扩展后输入的 50% 或 75%。NeurIPS 原作还包含 corrupted features；LassoFlexNet 论文的 TabZilla、TabReD 则属于另两套实验。当前 XOR、Ring 和 DAG 所用的是 Passemiers 等人的合成特征恢复 benchmark。[LassoFlexNet §7.1](https://arxiv.org/html/2603.20631v1#S7.SS1) · [NeurIPS 2023 原文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/82f39c7409155b74d15d73b048f06771-Abstract-Datasets_and_Benchmarks.html) · [合成 benchmark 原文](https://www.nature.com/articles/s41598-024-82583-5)

可复用 NeurIPS 作者公开的数据增强、划分、下游训练及联合选参管线。两阶段对照按原始特征数 k 从增强后的所有列中取前 k，再用这些列训练 MLP 或 FT-Transformer；LassoFlexNet 的论文原生行直接预测并自行稀疏化。分类比较测试准确率，回归比较 RMSE。适合先用 Higgs 98k 的二分类、50% 随机噪声，在同一划分下比较全列 MLP、LassoNet 选列 + MLP 和当前方法选列 + MLP。完整 12 数据集对标还需覆盖多分类与回归、对齐两种噪声以及原表的下游模型及选参预算。当前方法的训练损失为二分类 BCE，团队已有 LassoFlexNet 基线也只覆盖数值二分类。现有 128、512 维记录为合成任务的排名结果；本次未运行这套 12 数据集实验。[上游代码和数据入口](https://github.com/vcherepanova/tabular-feature-selection) · [项目下游实验计划](<../研究计划 Research Plan Deep Regularization.md>)

这里有两种不同过程。LassoFlexNet 自己先稠密预训练，再沿 lambda 路径继续稀疏训练；
论文中的部分比较方法先筛选特征，再训练下游 MLP / FT-Transformer。
该论文主要比较测试预测指标。下表记录的 XOR512 合成实验用 Top-K 评价已知真特征的恢复率。
参见 [论文 §7.1、附录 A.2 与 B.2](https://arxiv.org/html/2603.20631v1#S7.SS1)。

| 项目 | 论文设置 | 我们当前 ADMM 对照 |
|---|---|---|
| 问题 | 表格预测、噪声特征筛选 | 已知真特征的 XOR512 排名 |
| 指标 | 下游或端到端预测表现 | Recall@2 |
| 训练 | 预训练最多200轮；每个 lambda 最多100轮、早停 | 固定300次预训练、共24,000次更新 |
| 选参 | 验证集选参，特征选择部分100次 Optuna | 本轮固定配置，只改动量 |
| lambda 路径 | 幂指数0.95的路径 | 固定起点3.2768、倍率1.02 |
| 特征预算 | 两阶段对照得到真实 k；LassoFlexNet 自行稀疏化 | 评价统一固定 Top-2 |

论文训练阶段、选参预算及评价目标均不同，其预测优势不能直接解释成我们的真特征恢复优势。

## 团队本地版实现了什么

源码已包含逐特征分箱编码、逐特征嵌入、Mixer、共享特征系数与 hierarchy、
AdamW 后的顺序近端和 EMA 状态。当前只支持数值输入与二分类。

仍需明确的本地选择：固定结构而非论文完整搜索；内部80/20分割；12点 lambda 路径；
路径指数0.5；EMA系数0.99；以正 lambda 路径上的最佳验证 BCE 选择模型，
按该模型的绝对 skip 系数排名。它不是我们原生 LassoNet 的首次删除排名。
`sequential_feasible` 使用先收缩 skip、再约束首层的可行映射；源码另有
`paper_literal`，两者没有被混称为同一个算法。

历史字面算法验证报告保留了一次 hierarchy 违反，不能据此把字面版本当作已验证可行基线；
现用行是可行变体。上述差异不在本轮修改，避免改变已有成绩的含义。

## 复用结果

旧种子0、512维、四任务各六折；下面不是本轮新 ADMM 输入上的配对结果。

| XOR | Ring | Ring+XOR | Ring+XOR+Sum | 四任务平均 |
|---:|---:|---:|---:|---:|
| 0.00% | 25.00% | 12.50% | 30.56% | 17.01% |

已从原始逐折分数和支持集元数据重算 Top-K、核对数据哈希与完整24折，再核对汇总值。
没有加载模型重新推理或训练。[复用核验记录](lflex-reused-evidence.json)。

统一入口在仓库根目录运行：

```powershell
python experiments/ours_vs_lasso/baselines.py --list
python experiments/ours_vs_lasso/baselines.py --method lassoflexnet_reimpl_sequential_feasible
```

同一入口还支持 `--method lassonet` 和 `--method rf`，只读取同批旧成绩。
这两种旧记录没有逐行数据哈希，入口明确标为依据共享数据清单关联；
不会冒充 LassoFlexNet 已完成的24条逐记录哈希核对。

这个入口默认只复用已完成证据。只有需要新的、尚未做过的配对条件时，才另行固定协议，
调用已有训练入口。不能把本地版的17.01%当作官方充分调参后的结论。
