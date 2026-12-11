# Gesture 与 Eye Movements 的选列诊断

[七个多分类任务的固定列数对照](matched-selectors/README.md)在 50% 高斯扩列上比较 Flow、本地多分类 LassoFlexNet 和全部原始列，另有四项直接交叉熵消融及端到端推理检查。

[固定下游 MLP 的 Auto ADMM 正则搜索](auto-admm/README.md)在相同七项任务上复核了自动生成的 C 档位及两种验证选法。

[全原始列 MLP 与端到端预测](oracle/README.md)比较四个多分类任务的 Flow 选列、已知噪声列时的本地参考及 LassoFlexNet 表 7，另记录 Helena 三种子聚合的结果。

[后续的验证选点与调度对照](checkpoint-study/README.md)测量了提前选列后的下游准确率，包含 Eye 的四格消融、Gesture 的两种输入、Helena 和 Jannis 的迁移结果。

2026 年 12 月 9 日。选用表 3 的独立高斯噪声 50% 条件。Gesture 的尺度处理改变了选列，但在选择器内部做标准化，只多判对 9 个测试样本。Eye Movements 在两种训练目标下都出现了后期过拟合，且两者遗漏了相同的部分低基数原始列。[原表 3](../paired/table3.md)

## Gesture 的三组尺度处理

选择器固定种子 0、原始正则强度和 1,500 / 3,000 / 6,000 步日程。模型每组均选 32/64 列。只改进入选择器的矩阵，X 预训练和后续基函数使用同一矩阵。下游始终从原始 benchmark 数据按所选列调用原版预处理（含拟合扰动），沿用之前由验证集锁定的第 1 号 MLP 配置和种子 1。原始臂复现了存档的逐样本预测。[既有参数选择](../paired/search/gesture/random_feats-50/lock.json) · [原版预处理](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/deep_tabular/utils/data_tools.py#L227-L247)

| 选择器输入 | 选中原始列 / 32 | 验证准确率 | 测试准确率 | 测试判对 / 1,975 |
|---|---:|---:|---:|---:|
| 原 benchmark 输出 | 8 | 45.98% | 44.46% | 878 |
| 原输出上按训练列做 StandardScaler | 17 | 45.24% | 44.91% | 887 |
| 仅关闭分位数映射拟合时的扰动 | 25 | 48.01% | 48.66% | 961 |

随机选列期望保留 16 列原始特征。内部标准化相对原始臂的配对精确 McNemar 检验为 p=0.703，关闭扰动相对原始臂为 p=0.000196，两种处理相互比较为 p=0.000473。检验单位为同一留出集上的样本，均为双侧、未做多重校正。单个选择器与 MLP 种子下，不能据此估计跨种子方差。[逐样本配对计数](paired-tests.csv)

在原选择器输入中，以噪声列标准差中位数除以原始列标准差中位数，Gesture 在 50% 和 75% 两档分别为 45.5 和 45.9。其余六个数据集中，Otto 为 1.51，其余五项在两档下均约 1。尺度处理对 Gesture 的选列有实际影响，但标准化和重拟合分位数映射的测试表现不同。当前证据支持把内部标准化留作候选。分位数映射形状、X 预训练及非线性基函数也会随输入变化，不能把倍数直接解释为 gate 梯度或惩罚的变化倍数。[七个数据集、两种噪声占比的输入复算](scales.csv)

## Eye Movements 的选列与预测信号

两种目标共用同一个 X 预训练终点、时间基函数、批次、掩码、AdamW、正则强度和 ADMM。去噪模型从带噪标签预测干净的 K−1 维正单纯形端点，用均方误差训练。直接预测模型将标签输入置零，把同一 K−1 维输出映为 K 个类别 logits，最小化交叉熵。两臂都保留时间采样和时间特征。下游使用验证集此前锁定的第 2 号 MLP 及种子 1。去噪臂重放了存档特征分数（容差 1e−6）、所选列及逐测试样本预测。

| 目标 | 低基数原始列（9） | 其余原始列（17） | 噪声列（26） | 验证准确率 | 测试准确率 |
|---|---:|---:|---:|---:|---:|
| 条件标签去噪 | 3 | 10 | 13 | 54.05% | 53.47% |
| 直接交叉熵 | 3 | 12 | 11 | 53.69% | 54.25% |

直接预测在 2,188 个测试样本中多判对 17 个，两臂共同选中 20/26 列，配对 p=0.479。两种目标均选进了大量噪声。低基数按训练集中最多十个不同取值定义，其余原始列可能仍含重复值。

单列深度 3 决策树、256 棵树的随机森林均只用训练集拟合。将每个验证列分别打乱八次衡量 RF 准确率变化。低基数、其余原始、噪声三组的单列平均验证平衡准确率分别为 36.20%、35.87%、33.43%（三分类机会基准 33.33%）。RF 置换重要性前五的原始列均进了 Flow 的前五，其中第 23 和 24 列为低基数。两臂也都漏掉了有预测信号的低基数列。按从零开始的列号，第 16、18 列置换重要性排第 7、11，Flow 排第 45、50，直接预测排第 42、48。该诊断反映指定预测器在当前验证集上对各列的依赖，相关列可以分摊重要性。[全部 52 列、两种目标与验证重要性](eye-columns.csv) · [随机森林与多数类基线](eye-signal.json)

## 训练过程中何时开始纳入噪声

横轴从共同的 X 预训练终点开始。每 250 次标签参数更新评估一次，训练损失取固定的 1,641 行，验证损失取全部 1,641 行。每行各有四组固定时间与噪声。监测采用各目标自身的无惩罚损失。所有下游结果均取固定训练终点。图中圆点标出记录到的最低验证损失，竖线处同时结束特征 dropout 并开始 ADMM。

![Eye Movements 训练及验证损失、三组平均绝对 gate、Top-26 中的列数](eye-trajectories.png)

| 目标 | 最低验证损失所在步 | 此时 Top-26 的噪声数 | 预热结束噪声数 | 训练终点噪声数 | 验证损失从最低点到终点 |
|---|---:|---:|---:|---:|---|
| 条件标签去噪 | 2,500 | 1 | 3 | 13 | 0.3703 → 0.7099（MSE） |
| 直接交叉熵 | 1,250 | 0 | 7 | 11 | 0.9048 → 5.6444（交叉熵） |

共同预训练结束时，两臂前 26 名均为原始列。之后训练损失继续下降，验证损失恶化，噪声逐渐进入高排名。两臂噪声列的平均绝对 gate 从 1 降至 0.427 和 0.609。实际排序使用首层列权重范数乘以绝对 gate。观测支持后期过拟合和相对排序退化，尚不能证明网络逐例记忆噪声，也无法单独归因于 ADMM 或停止 dropout。这些检查点没有用于挑选主表结果。[去噪轨迹](eye-denoise-trace.csv) · [直接预测轨迹](eye-direct_ce-trace.csv) · [矢量图](eye-trajectories.svg)

## LassoFlexNet 的尺度处理

ICML 定稿第 4.2.1 节写明，数值特征采用逐变量分箱及嵌入，每个特征最后的嵌入经过不带可学习仿射参数的 BatchNorm，以批内均值和方差归一化。决策树用于确定单列分箱边界。附录 C.2 报告相同划分、100 次搜索及十次初始化。论文表 7 的 Gesture 50% 为 60.9%。嵌入归一化是对尺度较稳健的一种可能机制。作者公开仓库目前只有 README，无法核实 Gesture 训练时实际送入的矩阵、BatchNorm 统计量或该设计对这项成绩的独立贡献。[论文架构](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lui26a/lui26a.pdf#page=4) · [论文表 7](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lui26a/lui26a.pdf#page=19) · [作者仓库](https://github.com/BorealisAI/lassoflexnet)

## 复算入口

从仓库根目录使用[原实验环境与数据准备](../RUN.md)。选择器与下游 MLP 使用 RTX 3060 Ti，随机森林和尺度检查使用 CPU。实验基于 `996f221b4` 的原表，训练日期为 2026-12-09。主表原有配置保留。本页为已知薄弱条件的单划分诊断。

```powershell
python experiments/ours_vs_lasso/multiclass_p0.py gesture
python experiments/ours_vs_lasso/multiclass_p0_eye.py signal
python experiments/ours_vs_lasso/multiclass_p0_eye.py objectives
python experiments/ours_vs_lasso/multiclass_p0.py scales
python experiments/ours_vs_lasso/report_multiclass_p0.py
```

[Gesture 实验与输入审计](../../../../experiments/ours_vs_lasso/multiclass_p0.py) · [Eye 的配对训练与验证集信号探查](../../../../experiments/ours_vs_lasso/multiclass_p0_eye.py) · [预测、排名、轨迹复核及绘图](../../../../experiments/ours_vs_lasso/report_multiclass_p0.py)
