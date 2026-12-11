# 七个多分类任务的固定列数对照

2026 年 12 月 10 日。沿用已锁定的本地下游 MLP 时，七个数据集等权的测试准确率为 Flow 70.04%、本地 LassoFlexNet 68.13%、Oracle 70.32%。Flow 在三项领先，平均差距主要来自 Eye Movements 和 Gesture。LassoFlexNet 在另四项领先 0.32 至 0.74 个百分点。本条件只覆盖 50% 独立高斯噪声。

| 数据集 | 选列数 k | Flow 选入噪声 | 本地 LassoFlexNet 选入噪声 | Flow → MLP | 本地 LassoFlexNet → MLP | 全部原始列 → MLP |
|---|---:|---:|---:|---:|---:|---:|
| Eye Movements | 26 | 1 | 12 | 60.19% | 50.82% | 59.41% |
| Gesture | 32 | 0 | 11 | 53.62% | 47.65% | 53.62% |
| Helena | 27 | 2 | 0 | 37.84% | 38.58% | 38.58% |
| Jannis | 54 | 22 | 20 | 71.10% | 71.42% | 71.08% |
| Otto | 93 | 14 | 5 | 79.01% | 79.57% | 79.63% |
| ALOI | 128 | 39 | 40 | 93.82% | 94.32% | 95.30% |
| Covertype | 54 | 6 | 5 | 94.68% | 94.58% | 94.65% |
| 七项等权平均 | | | | 70.04% | 68.13% | 70.32% |

换用基准自带的同一个默认 MLP，七项中 Flow 和本地 LassoFlexNet 的相对次序均保持相同。Flow、本地 LassoFlexNet 和 Oracle 的等权平均分别为 67.75%、66.70%、68.29%。Flow 对本地 LassoFlexNet 的平均优势从 1.90 缩至 1.04 个百分点（按未舍入数值计算）。本地复现受多分类扩展与训练预算制约，单次划分的平均领先也不能证明逐任务非劣或达到端到端 SOTA。[两套下游的逐项数字和配对检验](selector-comparison.csv)

Gesture 的 Flow 与 Oracle 逐行预测一致，使用相同下游配置时已经找齐可恢复的全部原始列。ALOI 的 Oracle 比 Flow 高 1.47 个百分点，两种选择器均有损失。Jannis 虽有 22 列噪声进入 Flow，换回全部原始列也几乎不影响本 MLP 的准确率。预测准确率接近与原始列恢复率高是不同的实验结论。论文表 7 的性能差距仍混合了选择器、预测器及调参预算的影响。[与论文原表的逐项对照](../oracle/README.md)

## 条件去噪和直接交叉熵

下表中的括号为入选的人工噪声列数。两种目标分别按自己的验证损失选点。两侧有相同的 37 次选择机会，MLP 配置沿用上一轮。这里的交叉熵分数均为选列后重训 MLP 的测试准确率。

| 数据集 | 条件去噪 → MLP | 直接交叉熵 → MLP | 去噪 / 交叉熵选点步数 | 两侧预测的配对 p |
|---|---:|---:|---:|---:|
| Eye Movements | 60.19%（1） | 59.41%（0） | 2,500 / 1,250 | 0.409 |
| Gesture | 53.62%（0） | 53.62%（0） | 2,750 / 1,750 | 1.000 |
| Helena | 37.84%（2） | 38.58%（0） | 9,000 / 3,250 | 0.006 |
| Jannis | 71.10%（22） | 71.36%（22） | 9,000 / 3,500 | 0.348 |

交叉熵在前三项都找齐了全部原始列；Jannis 上两种目标保留相同数量的原始列。Gesture 的预测逐样本一致。固定训练和评估协议后，四项任务中缺少去噪目标对选列质量有一致独立增益的证据。两侧都使用 Gate，且都允许在 ADMM 前选点，本消融不能估计 Gate 或 ADMM 自身的贡献。各个 p 值均为单个数据集的探索性检验。

用基准默认 MLP 再测相同支持集，直接交叉熵与去噪在 Eye 为 58.09% 对 56.63%，Gesture 为 51.14% 对 51.14%，Helena 为 36.31% 对 36.19%，Jannis 为 71.85% 对 71.22%。Eye 上哪种目标的选列得到更高测试准确率，随下游配置而反转。

## 端到端补充诊断

Jannis 三个初始化的直接预测准确率为 72.96%、73.23%、73.01%，均值 73.07%，样本标准差 0.15 个百分点。三个种子均在第 9,000 步选点，均使用 16 个噪声起点；原作者表 7 给出的 LassoFlexNet 为 73.0%，本列最高为 73.7%。这次复核覆盖同一划分上的模型初始化变化。

| 数据集 | 最低验证 MSE，1 次推理 | 最低验证 MSE，8 次 | 最低验证 MSE，16 次 | 最高验证准确率，16 次 | Flow 选列 → MLP |
|---|---:|---:|---:|---:|---:|
| Eye Movements | 54.34% | 55.03% | 54.89% | 55.90% | 60.19% |
| Gesture | 53.06% | 53.52% | 53.42% | 52.91% | 53.62% |
| Helena | 30.64% | 32.12% | 32.25% | 32.19% | 37.84% |

按验证准确率选点时，Eye 从 2,500 步移到 3,500 步，Gesture 从 2,750 步移到 2,500 步，Helena 从 9,000 步移到 8,500 步。平均多个噪声起点能改善 Helena 从单一起点推理的结果，仍与硬选列后的 MLP 有明显差距。Gesture 两种预测方式较接近。Jannis 的直接预测结果适合作补充能力说明。

## 评估口径

沿用 [NeurIPS 2023 基准的划分和数据](../../RUN.md)，本轮只比较 50% 独立高斯扩列。每个数据集有 k 个原始列和 k 个人工噪声列，各选择器选 k 列，按原列号递增交给同一 MLP。Oracle 先删去全部人工列。它给出当前 MLP 使用全部原始列的实测参考，其他模型或特征子集可能超过它。训练行、外部验证行和测试行在各方法间完全相同。支持集和检查点在测试前写入各方法的 selection.json。

下游有两组配对。第一组沿用[上一轮 Oracle 对照](../oracle/README.md)的每数据集配置。该配置曾在旧 Flow 管线上按验证准确率从五个候选中选出。第二组对所有方法、所有数据集使用基准自带的固定 MLP（两层各 100 个单元）。两组都用下游种子 1，按同一验证准确率规则选训练轮次。相同输入集合复用相同模型预测。两套下游结果在[逐项对照](selector-comparison.csv)中以 locked 和 default 区分。

Flow 在选择器内按训练列标准化。X 去噪预训练 1,500 步，标签预热 3,000 步，随后 ADMM 训练 6,000 步。初始化种子为 0，在 0 至 9,000 步上每 250 步记录一次，以验证集端点 MSE 最小值选点。直接交叉熵对照沿用相同初始化、样本次序、时间、预训练、特征遮挡、正则强度、ADMM、取列规则和选点机会；将含噪标签的输入位置零，并用同维单纯形对比坐标解码交叉熵分类分数，以验证交叉熵最小值选点。平局取第一次。[选择器和验证实现](../../../../../experiments/ours_vs_lasso/multiclass_oracle.py)

本地 LassoFlexNet 保留数值特征的树分箱、逐列嵌入、无仿射参数的 BatchNorm、Mixer，以及顺序近端更新与 EMA。原本地版本仅有标量输出。多分类扩展为每列一组类别跳连系数，减去该组均值后取 L2 范数，用于组软阈值、限制 Mixer 首层对应列及最终选列。组内用 Adam 二阶矩的均值计算组阈值。所有任务沿用相同架构，验证集以交叉熵选正则强度和检查点。作者代码仓库目前只列有发布说明。多分类系数形式、这一训练预算和导出固定 k 列均属本地实现选择。[模型与训练](../../../../../experiments/ours_vs_lasso/multiclass_flex_pair.py) · [作者仓库](https://github.com/BorealisAI/lassoflexnet) · [原论文](https://proceedings.mlr.press/v306/lui26a.html)

本地 LassoFlexNet 用全部基准训练行和相同外部验证集，初始化种子 1，批量 512。密集预训练最多 1,500 个更新，之后沿用本地已有的 12 档正则路径（从 1e−7 至 1e−3），每档最多 250 次更新。总计最多 230.4 万次有标签样本呈现，与 Flow 标签阶段相同。两侧算力和模型选择方式有差别。保留 200/100 轮的原有上限和 20 次验证无改进停止，验证间隔为一遍完整批次或 250 步中较短者，阶段结束也验证。每档从前一档的验证最优状态接续。大数据集每档可能不足一轮，尤其要把 Covertype 的结果限定在本预算内。每个数据集的 flex/selection.json 保留逐档预算、验证损失和约束误差。

端到端诊断使用去噪网络直接分类。原规则用 t=0 的 8 对正反噪声共 16 个起点取平均，单个样本的推理无需真实标签。Eye Movements、Gesture 和 Helena 在同一批 37 个检查点上也按 16 次推理的验证准确率选一次，平局取最早。固定这两种选点，各自在测试上评估 1 个起点、4 对和 8 对起点，三个预算共享相应的固定噪声。Jannis 固定 MSE 选点和 16 个起点，改变初始化种子 0、1、2，保留样本顺序与同一划分。[推理与选点](../../../../../experiments/ours_vs_lasso/multiclass_endpoint_check.py) · [推理对照](endpoint-check.csv) · [Jannis 各种子](jannis-seeds.csv)

## 运行与复核

在[记录的运行环境](../../RUN.md)中从仓库根目录执行。前四项 Flow 的种子 0 复用上一轮已归档预测。下列第一条可在新工作副本中生成全部七项。

```powershell
python experiments/ours_vs_lasso/multiclass_oracle.py eye gesture helena jannis otto aloi covtype
python experiments/ours_vs_lasso/multiclass_flex_pair.py flex eye gesture helena jannis otto aloi covtype
python experiments/ours_vs_lasso/multiclass_flex_pair.py direct_ce eye gesture helena jannis
python experiments/ours_vs_lasso/multiclass_oracle.py jannis --seed 1
python experiments/ours_vs_lasso/multiclass_oracle.py jannis --seed 2
python experiments/ours_vs_lasso/multiclass_endpoint_check.py eye gesture helena
python experiments/ours_vs_lasso/report_matched_selectors.py --default-head eye gesture helena jannis otto aloi covtype
python experiments/ours_vs_lasso/report_matched_selectors.py
```

[复核程序](../../../../../experiments/ours_vs_lasso/report_matched_selectors.py)按保存的标签、划分、逐行预测、分数与检查点重算选列、噪声计数、测试准确率和精确双侧 McNemar 检验。配对检验反映同一批留出样本上的预测差异。跨划分、方法初始化和多个任务的波动需另行估计。本轮各方法的训练和本地多分类扩展均不构成对作者 100 次搜索预算的复现。
