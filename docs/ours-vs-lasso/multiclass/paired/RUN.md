# 低成本多分类验证与调参记录

2026 年 12 月 9 日 · [结果摘要](README.md) · [表 2](table2.md) · [表 3](table3.md) · [原始数据与环境](../RUN.md)

## 实验范围

训练环境、输入版本、划分和评分方式沿用[首轮多分类实验](../RUN.md)。本轮针对首轮已经观察到的结果补做诊断和验证集选参。同一批测试集此前已用于报告首轮表现，本轮属于探索性复查，没有独立的新测试集。没有改变 Flow 结构、选列预算或 ADMM 训练时长，也没有做组件消融。二分类、回归和外部方法没有重训。

### 原始分类任务

[选参程序](../../../../experiments/ours_vs_lasso/multiclass_rf_search.py)在 ISOLET、Fashion-MNIST 和 MNIST 各自的原训练集内按类别分层，种子 51966，取 80% 拟合、20% 验证。标准化器只在内部训练行拟合。每个任务训练三次选择器，种子均为 0。按 1、0.25、4 倍的固定顺序比较正则强度，基础值为 0.021935347467660904。其余参数沿用首轮。

原规则取前半数列，排序和舍入不变。内部验证固定 128 棵树，按宏平均 AUROC 和逐类 AP 均值的几何平均选优，平分保留较早的配置。选定 C 后用完整训练集拟合，再用原来的 500 棵树、种子 51966 计算测试成绩。若默认配置获胜则复用首轮结果。即使测试分数降低也不回选首轮。训练、验证和外部预测分别保存于 [fsb](fsb/)。[划分核查](splits.md)另列 Mice Protein 和 COIL-20 的参考排名。

### 扩列任务

[全列对照](../../../../experiments/ours_vs_lasso/multiclass_full.py)逐项读取原输入，核对行号、标签、训练矩阵摘要、标准化或分位数变换、MLP 配置和种子，并在相同的扩列数据上保留全部列。旧记录中所选的列数等于扩列前的维度。固定配置对照复用 42 次既有选列模型，并新训 42 个全列模型。两侧输入层宽度随列数改变，其余 MLP 超参数相同。

[联合搜索](../../../../experiments/ours_vs_lasso/multiclass_mlp_search.py)采用[固定候选表](search/plan.json)，两侧各 5 个配置。每侧的第 0 个配置复用已经完成的默认评估，其余 4 个在训练和验证行上拟合。每个输入另训一次 0.25 倍 C 的选择器，同一 C 在不同 MLP 配置间共享所选列。每个条件总计两侧 10 个 MLP 配置，42 个条件共 420 份验证结果。这一预算包含首轮 42 个 MLP 和本轮配对的 42 个全列 MLP，新增搜索 336 个。

| 编号 | MLP 隐藏层 | Dropout | 峰值学习率 | 权重衰减 | Flow 的 C 倍数 |
|---|---|---:|---:|---:|---:|
| 0 | 100、100 | 0.10 | 0.001 | 0.0002 | 1 |
| 1 | 256、128 | 0.10 | 0.003 | 0.00001 | 1 |
| 2 | 512、256、128 | 0.20 | 0.001 | 0.0001 | 1 |
| 3 | 128、128 | 0 | 0.0015 | 0.0001 | 0.25 |
| 4 | 384、256、128 | 0.15 | 0.002 | 0.00001 | 0.25 |

- Flow 只用训练行，选择器种子 0。每个条件使用相同的 1,500 / 3,000 / 6,000 步训练日程，批量 256。下游 MLP 使用种子 1 和批量 512，AdamW、5 轮线性预热、40 与 80 轮学习率衰减。最多 200 轮，验证准确率超过 20 轮未改善即结束。
- 两侧分别按最高验证准确率选择模型，平分取首次达到最大值的轮次和最小配置编号。新增候选的训练函数只接收训练与验证数据。每组在 `trials.json` 保存所有验证曲线，将两侧胜出编号和验证记录的 SHA-256 写入 `lock.json` 后，才计算新获胜模型的测试分数。若默认配置获胜则直接使用对应原预测。验证结果较低的新增候选不做测试。
- 等预算指同等的 MLP 候选数量。不同的输入维度和特征选择成本会影响实际耗时。Flow 的 C 和 MLP 配置联合变化，不能从本轮分离正则的独立贡献。只有固定配置一栏将两侧下游超参数完全配对。与 [NeurIPS 2023 附录中的 100 次搜索和 10 个初始化](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=17)仍有预算差异。论文中不应将前后两种口径择优拼接。

## 复算与运行

[原论文对照](paper-report/README.md)使用 NeurIPS 2023 表 1–3、13–15 和 ICML 2026 表 7、8。数字按数据集、输入和预测器匹配。表中本地分数来自既有测试预测，此次文献比较没有重新训练。运行 `python experiments/ours_vs_lasso/paper_table3.py` 可重建文献附表，`--pdfs` 选项用于独立核对两份原始 PDF。

从工作区根目录执行。解释器和 `$base` 的含义见[首轮环境说明](../RUN.md)。训练使用 PyTorch 2.5.1+cu121，图形由 Matplotlib 绘制。原版随机森林及其复核使用 NumPy 1.24.4 和 scikit-learn 1.3.2。原始文件不在报告中复制。

```powershell
$src = 'experiments/ours_vs_lasso'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$old = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $base '.tmp/fsb-real-20261205/rf-replay-env'
    & $py "$src/check_multiclass_rf_search.py" --base $base --rf
} finally {
    $env:PYTHONPATH = $old
}
& $py "$src/check_multiclass_mlp_search.py"
& $py "$src/report_multiclass_search.py"
```

[RF 复核](../../../../experiments/ours_vs_lasso/check_multiclass_rf_search.py)在不提供原公开基线预测目录时可只传 `--rf`。程序从各组预测重算内部验证成绩、核对分层划分和入选列，再重算外部得分及名次。[MLP 复核](../../../../experiments/ours_vs_lasso/check_multiclass_mlp_search.py)检查输入与划分、逐配置的验证预测及最优轮次、锁定记录、所选列和获胜模型测试成绩。[报告生成程序](../../../../experiments/ours_vs_lasso/report_multiclass_search.py)使用复核后的两份汇总。

从原始数据复跑时，在独立工作区保留首轮记录和[输入清单](../inputs.json)。运行入口跳过已完成的结果。先完成全列对照。在 Gesture 高斯 50% 条件上重放两侧默认模型，核对验证曲线、验证预测和测试预测完全一致后，再执行搜索。

```powershell
& $py -u "$src/multiclass_full.py"
& $py -u "$src/multiclass_rf_search.py" --base $base
& $py -u "$src/multiclass_mlp_search.py" --names gesture --cases 0 --check
& $py -u "$src/multiclass_mlp_search.py"
```

本机日志位于 `.tmp/multiclass/paired-{full,rf,check,search}.log`。选择器和逐条件的验证记录支持断点恢复。已存完整预测位于 [full](full/)、[fsb](fsb/) 和 [search](search/)。
