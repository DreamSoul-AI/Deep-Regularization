# Mice Protein 和 COIL-20 的文献排名与划分核查

复算原表时，Mice Protein 的 Flow 得分为 0.999903，在 22 种方法中排第一。COIL-20 得分为 1.000000，在 20 种有成绩的方法中与 mRMR、CancelOut (sigmoid) 并列第一。这两个名次可作为与已发表结果的对照，须注明各方法使用的测试样本有差异。

| 数据集 | 本地 Flow | 最高已有分数 | 按原表规则插入 | 原始结果的测试标签分组 | 与本地标签顺序相同 |
|---|---:|---:|---:|---|---:|
| Mice Protein | 0.999903 | 0.999736 | 1/22 | 18、2、1 | 18/21 |
| COIL-20 | 1.000000 | 1.000000 | 并列 1/20 | 15、2、1、1 | 2/19 |

分母含 Flow，只数有分数的方法。COIL-20 有两项缺失。原表对缺失方法赋予最低名次，不影响其他方法排在第一的判断。此处使用原始精度，Mice Protein 的 0.999903 与 0.999736 若按论文显示到三位小数都会变成 1.000。

## 论文和公开实现

[Passemiers 等人的 Scientific Reports 2024 论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11682240/)在真实数据评估方法中说明了六个任务选取一半特征，使用随机森林评估。[表 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11682240/#Tab3)确实将这两项纳入 11 个数据集的平均排名。正文没有提供每个方法的留出行号，无法从表中确认测试样本完全相同。

- 上游 [Mice Protein](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/real-data-benchmark.py#L165-L174) 和 [COIL-20](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/real-data-benchmark.py#L190-L201) 均随机留出 30%，调用时没有指定随机种子。每次执行在方法循环外划分一次，同一次执行的多个方法可以共享划分。公开归档没有逐次运行的行号或完整随机状态，无法进一步锁定差异发生在哪次执行。
- [评估与归档](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/real-data-benchmark.py#L272-L299)将种子 51966 用于 500 棵树的随机森林，保存真实标签与预测概率。[制表程序](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/make-real-benchmark-table.py#L38-L64)直接读入各方法分数，以宏平均 AUROC 和 AP 的几何平均排名，未按行号匹配。此次仅纳入原表的方法，不含仓库另存的 random。
- [复算程序](../../../../experiments/ours_vs_lasso/check_multiclass_rf_search.py)从原始留出预测重算 40 个有效分数。与论文表 3 逐项核对，四舍五入后三位小数全部一致，另两项缺失也对应。分组、类别计数、方法名和未舍入数值见[核查记录](split_audit.json)。

## 哪些差异可以确认

Mice Protein 的 324 条测试样本中，CAE、FSNet、MI 的第一个类别分别有 42、46、40 条。COIL-20 的 432 张测试图像中，CAE 和 CancelOut (sigmoid) 的第一个类别分别有 25 和 24 张。仅改变行顺序不会改变这些计数，因此可以确认不同方法使用的测试集存在差异。即使标签序列一致，同一类别内也可能换了样本。

[本地评估](../RUN.md)固定种子 51966 做 70/30 划分，并保存行号。Mice Protein 只以训练集的列中位数填充缺失值，原脚本在划分前填充。COIL-20 按文件名排序，原脚本直接遍历目录。上述参考名次单列，不混入要求测试行一致的平均排名。
