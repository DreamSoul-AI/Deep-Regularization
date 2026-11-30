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

## “后训练”指什么

2026 年 12 月 1 日复核。LassoFlexNet §7.1 直接沿用 Cherepanova 等人的 NeurIPS 2023 性能导向特征选择 benchmark。两者共享 12 个真实表格数据集。LassoFlexNet 主比较涵盖随机噪声和二阶额外特征，各占扩展后输入的 50% 或 75%。NeurIPS 原作还包含 corrupted features；LassoFlexNet 论文的 TabZilla、TabReD 则属于另两套实验。当前 XOR、Ring 和 DAG 所用的是 Passemiers 等人的合成特征恢复 benchmark。[LassoFlexNet §7.1](https://arxiv.org/html/2603.20631v1#S7.SS1) · [NeurIPS 2023 原文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/82f39c7409155b74d15d73b048f06771-Abstract-Datasets_and_Benchmarks.html) · [合成 benchmark 原文](https://www.nature.com/articles/s41598-024-82583-5)

可复用 NeurIPS 作者公开的数据增强、划分、下游训练及联合选参管线。两阶段对照按原始特征数 k 从增强后的所有列中取前 k，再用这些列训练 MLP 或 FT-Transformer；LassoFlexNet 的论文原生行直接预测并自行稀疏化。分类比较测试准确率，回归比较 RMSE。适合先用 Higgs 98k 的二分类、50% 随机噪声，在同一划分下比较全列 MLP、LassoNet 选列 + MLP 和当前方法选列 + MLP。完整 12 数据集对标还需覆盖多分类与回归、对齐两种噪声以及原表的下游模型及选参预算。当前方法的训练损失为二分类 BCE，团队已有 LassoFlexNet 基线也只覆盖数值二分类。现有 128、512 维记录为合成任务的排名结果；本次未运行这套 12 数据集实验。[上游代码和数据入口](https://github.com/vcherepanova/tabular-feature-selection) · [项目下游实验计划](<../研究计划 Research Plan Deep Regularization.md>)

这里有两种不同过程。LassoFlexNet 自己先稠密预训练，再沿 lambda 路径继续稀疏训练；
论文中的部分比较方法先筛选特征，再训练下游 MLP / FT-Transformer。
该论文主要比较测试预测指标。我们现在只评估 Top-K 真特征恢复，不执行下游再训练。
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
