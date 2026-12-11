# 四个多分类任务的全原始列参考与端到端预测

2026 年 12 月 10 日。50% 独立高斯扩列时，四个任务的全部原始列交给当前本地 MLP 后，测试准确率均低于 LassoFlexNet 作者报告值。Helena 有可测的选列损失。Jannis 换回全部原始列几乎不改变 MLP 的结果，而同一个 Flow 网络直接预测达到 72.96%。[上一轮检查点研究](../checkpoint-study/README.md)

| 数据集 | Flow 选列 → MLP | 全部原始列 → 同一 MLP | Flow 直接预测 | 论文 LassoFlexNet | 论文表 7 本列最高 |
|---|---:|---:|---:|---:|---:|
| Eye Movements | 60.19% | 59.41% | 54.89% | 72.0% | 72.5%（XGBoost 选列 + FT） |
| Gesture | 53.62% | 53.62% | 53.42% | 60.9% | 60.9%（LassoFlexNet） |
| Helena | 37.84% | 38.58% | 32.25% | 39.6% | 40.0%（XGBoost 选列 + FT） |
| Jannis | 71.10% | 71.08% | 72.96% | 73.0% | 73.7%（RF 选列 + FT） |

![四个数据集上的本地预测准确率和表 7 成绩，虚线表示仅用全部原始列的本地 MLP](oracle.png)

Flow 统一在选择器内部对训练列做 StandardScaler，以原验证集的标签端点均方误差选检查点。Flow 选出的列与原始列参考均按原列号排列，送入同一个 MLP。每个数据集复用此前锁定的配置及种子 1。两侧使用相同的训练、验证、测试行和原下游预处理。主结果选择器种子为 0。Oracle 指已知哪些列是人工高斯噪声后，保留全部原始列的实测参考。有限样本下更换特征可以改变泛化，其他架构、超参数或特征子集都有可能超过这条参考线。[可复算对照表](comparison.csv) · [矢量图](oracle.svg)

## 选列解释了多少差距

| 数据集 | 选点（标签训练步） | 选入噪声 / 预算 | 全原始列比 Flow 选列高多少 | 全原始列 MLP 距论文 LassoFlexNet |
|---|---:|---:|---|---:|
| Eye Movements | 2,500 | 1/26 | Flow 高 0.78 个百分点 | 12.59 个百分点 |
| Gesture | 2,750 | 0/32 | 同一组列，逐样本预测相同 | 7.28 个百分点 |
| Helena | 9,000 | 2/27 | 全原始列高 0.74 个百分点 | 1.02 个百分点 |
| Jannis | 9,000 | 22/54 | Flow 高 0.02 个百分点 | 1.92 个百分点 |

Eye 此次只遗漏从零编号的原始列 1。此前终点低估的第 16 和 18 列，在当前检查点分别排第 13、23，均已选中。Eye、Helena、Jannis 的 Flow 和 Oracle 逐样本双侧精确 McNemar 检验 p 值分别为 0.409、0.00636、0.947。这些检验针对同一留出集上的预测差异，未做多重校正，不反映跨划分或跨训练种子的方差。

Helena 的主结果遗漏原始列 13 和 24。补充实验预先取模型初始化种子 0、1、2，固定样本、特征遮挡、正则和下游 MLP。各自按验证损失选点，将每个种子的有效分数（绝对 gate 乘以首层列权重范数）归一化至总和为 1，三组等权平均后截取前 27 列。三个单种子各选入 2、3、4 列噪声，任意两组选列重合 22 至 24 列。聚合准确率为 38.17%，主种子为 37.84%，全原始列为 38.58%。聚合仍遗漏 13、24 两列，且其与主种子的配对差异 p=0.205。Jannis 虽遗漏 22 列原始列，换回全部原始列后的 MLP 得分几乎相同。本轮只在存在明确选列损失的 Helena 增加种子。[Helena 的各次选列](helena/stability/lock.json) · [聚合结果与集合重合度](helena/stability/result.json)

## 如何直接用 Flow 预测

现有选择器由共享特征 gate、逐列基函数和标签去噪网络组成。对于全新的样本，给模型输入全部扩展特征，把时间设为 0 并从独立高斯抽取标签噪声，以同一固定的 8 对正反噪声起点预测 16 个干净标签向量。取均值，再选内积最大的类别单纯形顶点。该推断只用输入特征与固定噪声，复用同一验证选点的权重，也没有额外拟合分类头。

两步法强制选 k 列再拟合 MLP。直接预测允许模型在全部 2k 个输入上使用学到的 gate。作者表 7 也注明 LassoFlexNet 直接训练，没有外部选列预筛。硬 top-k 管线与模型内稀疏门控回答不同的性能问题。Eye 和 Gesture 的检查点在第 3,000 步 ADMM 启动之前，Helena 和 Jannis 均在其后。这里的得分不能独立证明 ADMM 的贡献。Jannis 的直接预测与论文 LassoFlexNet 在报告的三位小数精度均为 0.730。作者使用 100 次搜索和十个初始化，本地为单个选择器初始化和固定推断规则，不能据此判断统计等效或取得全表最优。[作者定稿与实验协议](https://proceedings.mlr.press/v306/lui26a.html) · [表 7 及其表注](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lui26a/lui26a.pdf#page=19)

NeurIPS 原 benchmark 对硬选列方法取 k 等于扩列前的维度，本试验遵循同一预算。该等量约束不能直接套用到作者 LassoFlexNet 的活动特征数量。已将本地原表转录与定稿 PDF 逐项比对。[原 benchmark 的选列预算](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=8) · [本地已核验的原表对照](../../paired/paper-report/icml.md)

## 运行与证据

沿用[环境与数据说明](../../RUN.md)。每个数据集的选择记录、逐列分数和预测分别保存在 [Eye](eye/seed-0/selection.json)、[Gesture](gesture/seed-0/selection.json)、[Helena](helena/seed-0/selection.json)、[Jannis](jannis/seed-0/selection.json) 同目录下。种子 0 的选择记录在下游测试前写入。检查点包含从 0 到 9,000 步、步长 250 的 37 次观测。相同列集合复用同一 MLP 预测，避免将重新初始化混入对照。

```powershell
python experiments/ours_vs_lasso/multiclass_oracle.py eye gesture helena jannis
python experiments/ours_vs_lasso/helena_gate_stability.py
python experiments/ours_vs_lasso/helena_gate_stability.py --verify-only
python experiments/ours_vs_lasso/report_multiclass_oracle.py --pdfs .tmp/claim-neurips23.pdf .tmp/neurips23-lui26a.pdf
```

[选择器与端到端评估](../../../../../experiments/ours_vs_lasso/multiclass_oracle.py) · [Helena 稳定性](../../../../../experiments/ours_vs_lasso/helena_gate_stability.py) · [预测复算与原表核验](../../../../../experiments/ours_vs_lasso/report_multiclass_oracle.py)
