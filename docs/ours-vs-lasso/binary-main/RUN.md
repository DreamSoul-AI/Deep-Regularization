# 运行记录 · 2026 年 12 月 7 至 8 日

本轮由本地二分类实现生成[三张主表](README.md)。12 月 7 日 23:05 启动宽数据训练，12 月 8 日 04:49 完成最后的合成 LassoFlexNet 路径。使用单张 RTX 3060 Ti 8 GB，主机 64 GB。总经过时间约 5 小时 44 分钟，CPU 和 GPU 有并行工作。此前 Higgs 搜索和 512 维存量实验不计入这段时间。

## 版本、资源与计算分工

- 工作区起点为 `439bbb90a`，含已有本地修改。Flow 读取 Git 对象 `2c376cbf3d009ca5c660ea90db4f50028864bde6`，本轮没有修改数值实现。Python 3.10，PyTorch 2.5.1+cu121。一般训练使用 NumPy 2.2.6 和 scikit-learn 1.7.2。原划分 RF 使用[锁定环境](../real-benchmark/rf-evaluation-check.json)。
- 合成输入、对照与原数据归档来自项目里已有的 [Feature-Selection-Benchmark](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark) 副本。Higgs 采用[已固定的原仓库](https://github.com/vcherepanova/tabular-feature-selection/tree/a02a7ee6989549738ec5924ec006839007342771)以及原划分数据包。使用用户已有环境和本地缓存。原始数据、Python 环境与临时权重不在报告目录中。
- 任务目录为 `.tmp/binary-main/`。宽数据训练日志为 `wide.log`，可恢复阶段文件位于 `dorothea-full-seed0/`。顺序执行的子进程状态位于 `queue.jsonl`，终态均正常。并行 CPU 作业按方法写日志。排名结果另由独立程序逐列复核。表内的运行时间按任务记录，共用同一个网络的归因方法不应累加为总算力。

## 复核与运行入口

下列命令从项目根目录运行。变量 `$base` 指向包含 `data`、`Feature-Selection-Benchmark` 与既有缓存的本地数据工作区，`$py` 为训练环境解释器。命令按功能分组。复算已有成绩只需各段末尾的报告程序和对应输入，完整训练使用独立输出目录。复用缓存前保留已完成的分数文件，以免多次训练。

### 合成任务

```powershell
$bench = Join-Path $base 'Feature-Selection-Benchmark'
$src = 'experiments/ours_vs_lasso'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py "$src/main_synthetic.py" --benchmark $bench --methods forest mi relief attributions canceloutsigmoid canceloutsoftmax deeppink fsnet lassonet --dims 128 256 1024 2048
& $py "$src/main_cae.py" --benchmark $bench --dims 128 256 1024 2048
$env:PYTHONPATH = (Resolve-Path '.tmp/binary-main/mrmr-env').Path
& $py "$src/main_synthetic.py" --benchmark $bench --methods mrmr
Remove-Item Env:PYTHONPATH
& $py "$src/main_queue.py" --base $base --jobs synthetic flex
& $py "$src/main_ranking_report.py" --base $base --strict
```

实际将基线按方法分组并行。部分慢任务由[反向遍历程序](../../../experiments/ours_vs_lasso/main_reverse.py)从后向前取未完成折。结果按任务、维度、折和方法检查唯一性。mRMR 使用隔离安装的 pymrmre 1.0.7 及[已有的两个兼容补丁](../../../experiments/patch_pymrmre.py)。[完整列分数](ranking-scores.npz)包括新算的 2,256 个方法结果及开发样本的分数与支持集，复用的 504 个原记录见[512 维档案](../../ranking-dashboard/512/verified_results.jsonl)。

### 原数据分类

训练从[此前全量档案](../real-benchmark/full/evidence/)续跑。DOROTHEA 数据在已解压的本地缓存，其他四项在数据工作区的 `data`。宽数据脚本只用于指定的 DOROTHEA 全量 Flow，不能在其他任务或种子上复用它的阶段文件。

```powershell
$wide = Join-Path $base '.tmp/fsb-real-20261205'
$common = @('--archive', "$bench/results/external-data", '--cache', '.tmp/neurips23-cache', '--out', '.tmp/binary-main/new', '--profile', 'full')
& $py "$src/run_wide_full.py" @common --dataset dorothea --data $wide --method flow --batch 16
& $py "$src/real_benchmark.py" @common --dataset dexter --data "$base/data" --method flex --batch 64
& $py "$src/real_benchmark.py" @common --dataset gisette --data "$base/data" --method flex --batch 64
& $py "$src/real_benchmark.py" @common --dataset dorothea --data $wide --method flex --batch 16
& $py "$src/main_queue.py" --base $base --jobs full real refit
& $py "$src/main_real_extra.py" --base $base --dataset dorothea
$env:PYTHONPATH = (Resolve-Path '.tmp/binary-main/mrmr-env').Path
& $py "$src/check_mrmr_budget.py" --base $base
$env:PYTHONPATH = "$wide/rf-replay-env"
& $py "$src/main_real_extra.py" --base $base --dataset dorothea --evaluate
& $py "$src/main_real_report.py"
Remove-Item Env:PYTHONPATH
& $py "$src/main_uncertainty.py" --base $base
```

DOROTHEA 的当前环境初评为 0.842950，锁定 RF 环境为 0.841984。后者能按同一环境还原上游 RF 概率，是本轮采用的成绩。按新旧 NumPy 直接比较同分列序会失败，最终选列与 RF 均在锁定版本中核验。早期 GISETTE 档案没有单独的选择器行号字段，已核对 6,000 行训练日志、全量分数文件和训练标签摘要。

DEXTER 的 mRMR 全量尝试于 12 月 8 日 03:02 左右停止。12,249 个全零训练列使原版 Pearson 估计器的有效候选上限低于预算。[三组原生探针](dexter-mrmr-check.json)均复现标签列占位错误。试验性缓存未用于成绩。DOROTHEA 的 100,000 列两两计算时，单个 float64 方阵约 74.5 GiB。50,000 列选择预算下，CAE 的一张 100,000 × 50,000 单精度矩阵约 18.6 GiB，梯度和 Adam 状态还需额外空间。FSNet 也需要大规模稠密参数。保留四项官方缺口，未通过减少列数替代。

### Higgs 和论文原表

```powershell
& $py "$src/main_higgs.py" --methods univariate lasso rf xgb 1L AGL DeepLasso LassoNet
& $py "$src/main_queue.py" --base $base --jobs higgs-flex AM downstream
& $py "$src/main_tables.py"
```

[搜索复核程序](../../../experiments/ours_vs_lasso/report_higgs_hpo.py)使用既有 `.tmp/higgs-hpo/deps` 中的 Optuna 3.1.0。依次执行原评分函数和六组 `evaluate_case`，逐项比对历史汇总，1,200 次搜索和复评全部一致。没有重新执行整轮搜索。固定 MLP 的 207 组测试 logits 均从[预测文件](higgs/)重算 AUROC。两篇原表使用本地已校验 PDF，先核对文件摘要，再按模型名、表号和比例对应。1,788 个数值包含两篇论文中重复出现的对照，不能计为 1,788 次独立试验。
