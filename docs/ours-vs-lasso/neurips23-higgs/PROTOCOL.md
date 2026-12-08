# Higgs 98k 二分类试跑记录

2026 年 12 月 6 日在 Higgs 98k 上检验两个问题。输入混入额外列后，先筛到 28 列能否改善 MLP 的测试表现？相同的选列预算下，条件去噪、门控和 ADMM 组合能否超过单变量 F 检验？[结果表](README.md)

## 数据、划分与对照

- 使用 NeurIPS 2023 [官方代码的固定版本](https://github.com/vcherepanova/tabular-feature-selection/tree/a02a7ee6989549738ec5924ec006839007342771)和 [RTDL 2021 数据包](https://github.com/yandex-research/rtdl-revisiting-models#33-data)中的 `higgs_small`。仅提取该目录的六个数值和标签数组及元数据。拼接顺序为 train、val、test。下载包的 SHA-256 为 `1340e63285c9ae83667ada676deae831e6a0d40893b6adddb08999f89004b7df`。
- [上游数据代码](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/deep_tabular/utils/data_tools.py)先扩列，再以种子 0 分层划分。训练 63,732 行、验证 14,708 行、测试 19,610 行，沿用同一批样本。独立复原行号并逐行比对原始列与标签。训练集原始列有 9 个缺失值。第一次行号检查因 NaN 与自身不相等而中止。确认缺失位置完全一致后调整相等性检查，数据仍由上游流程按训练列均值填补。
- 按 [LassoFlexNet 第 7.1 节](https://arxiv.org/html/2603.20631v1#S7.SS1)的两类扩列设置，分别追加 28 或 84 列，额外列占 56 或 112 个总输入的 50% 或 75%。独立高斯列由标准正态分布抽样。二阶列由两个有放回抽取的原始列相乘得到，可能保留预测信息。这里的原始列数只描述选列构成。
- 全列对照保留所有输入。未扩列对照只用原始 28 列，单独计算一次。两种选列器均在完整训练划分上对所有输入列打分，按上游 `torch.topk` 取 28 列。筛选后重新拟合训练集分位数变换。验证与测试不参与填补参数、变换参数或列排名的拟合。
- 我们的选择器使用[冻结实现](https://github.com/diaoenmao/Deep-Regularization/tree/2c376cbf3d009ca5c660ea90db4f50028864bde6/docs/ours-vs-lasso/flow-dimension-dag/source/numerical)，每组固定种子 0 训练一次，批量 256，输入预训练 1,500 步、标签去噪预热 3,000 步、ADMM 6,000 步。沿用原实现的默认正则强度 0.02193535，未在 Higgs 上调参。记录中 `task=xor` 指正则预设。单变量对照采用[上游的分类 F 统计量](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/train_classical.py)。

## 下游训练和判读

各组从头训练同一 [MLP](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/deep_tabular/models/mlp.py)，使用[上游默认超参数](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/config/hyp_downstream/hyp_for_neural_network.yaml)。两个隐藏层各 100 个单元，dropout 0.1，AdamW 学习率 0.001，权重衰减 0.0002，批量 512，预热 5 轮，第 40、80 轮学习率乘 0.1，最多 200 轮。这是下游评估模型的训练计划，和去噪选列器的训练计划分开。

[原论文](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=3)对分类任务写的是准确率，[公开测试代码](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/deep_tabular/utils/testing.py)对二分类返回 AUROC。这里以验证 AUROC 选择最佳轮次，连续超过 20 轮未提升时停止。只在载入最佳权重后计算测试 AUROC 和准确率，准确率用 logit ≥ 0 判为正类。

每组采用下游种子 0、1、2，每个种子用独立随机数生成器确定批次顺序，丢弃不满一批的尾部样本。训练循环使用内存中的张量替代上游 DataLoader，配对方法共享相同的行顺序。三个结果反映下游初始化、dropout 和批次顺序带来的变化。仅有一套划分，每组只生成一次特征排名。未运行完整超参数搜索、FT-Transformer 或其他 11 个数据集。

## 追加的本地 LassoFlexNet 对照

[论文与复现对照表](COMPARISON.md)把[本地实现](../../../src/lassoflexnet.py)的一次拟合用于两种评价。每种扩列设置先核对原始数据、扩列后的训练矩阵、各划分行号和测试标签，再调用项目已有的 [fit_flex](../../../experiments/ranking_lassoflexnet.py)。沿用默认种子 1、8 个分箱、两个 Mixer 块、批量 512、AdamW、EMA 0.99 和 `sequential_feasible` 近端更新。预训练最多 200 轮，随后沿 12 个正则强度继续训练，每段最多 100 轮，连续 20 轮未改善就早停。路径指数为 0.5，λ 从 10⁻⁷ 到 10⁻³。验证和测试前向按 512 行分批。

与我们的方法相同，选择器只接触外层训练集。本地 LassoFlexNet 沿用自己的内部切分，在 63,732 行上先拟合分位数变换，随后用 50,985 行训练网络和监督分箱，另 12,747 行按二元交叉熵选定正 λ 路径的最佳检查点。我们的去噪选列器直接用全部 63,732 行更新权重。两者使用相同的外层训练数据，实际用于更新选择器的样本量不同。

四组共训练 4 个端到端模型，另有 12 次固定 28 列后的 MLP 训练。重新载入四个端到端检查点，在 CPU 上按相同行号和预处理重新推理，各组均与 GPU 预测的分类标签完全一致。最大 logit 绝对差低于 0.000003。复核时从保存的逐样本预测重算两种指标，并逐列核对前 28 列和正则路径选模依据。

- **端到端预测**按最佳检查点直接在 19,610 行测试集上评价，每组一次。非零列数由该检查点决定。作者采用了超参数搜索和多次初始化，本地结果只代表项目固定配置。
- **固定 28 列**按同一检查点的绝对 skip 系数排序。取前 28 列后，重新拟合分位数变换，使用外层训练集、验证集和测试集运行与原试跑完全相同的三次 MLP 训练。该行用于比较选列方法，论文没有报告此适配行。

初次比较的四个条件均按随机 50%、随机 75%、二阶 50%、二阶 75% 排列。当时 NeurIPS 2023 表 2 的加噪副本只在文献数据中保留。ICML 2026 定稿表 8 的标签歧义、两套原表和原始精度见[对照表](COMPARISON.md)与[论文数值](published.json)。

新运行使用[拟合入口](../../../experiments/ours_vs_lasso/higgs_lassoflexnet.py)和[逐样本复核入口](../../../experiments/ours_vs_lasso/compare_higgs.py)。本地检查点保存在 `.tmp/neurips23-flex-checkpoints/`，日志为 `.tmp/neurips23-flex-fit.log` 和 `.tmp/neurips23-flex-mlp.log`。复算只需两组保存的预测和 [JSON 记录](flex/)。以下前两条命令将重训结果写入新目录，后两条命令从本报告的归档预测复算表格与图片。

```text
python experiments/ours_vs_lasso/higgs_lassoflexnet.py --phase fit --out .tmp/higgs-flex-recheck --cache .tmp/higgs-flex-recheck/weights
python experiments/ours_vs_lasso/higgs_lassoflexnet.py --phase mlp --out .tmp/higgs-flex-recheck
python -X utf8 experiments/ours_vs_lasso/compare_higgs.py
python -X utf8 experiments/ours_vs_lasso/plot_higgs_comparison.py
```

## 复核和重跑

实验环境为 Python 3.10、NumPy 2.2.6、scikit-learn 1.7.2、PyTorch 2.5.1+cu121。去噪选列使用 GeForce RTX 3060 Ti，下游 MLP 使用单线程 CPU。每个 [JSON](evidence/) 记录配置、输入哈希、逐列分数、入选列、逐种子测试结果及对应 NPZ 的 SHA-256。NPZ 包含划分行号、测试标签和预测。使用[复核入口](../../../experiments/ours_vs_lasso/report_neurips23_higgs.py)可离线核对分组、排名、测试预测和分差。

```text
python experiments/ours_vs_lasso/report_neurips23_higgs.py
python experiments/ours_vs_lasso/plot_neurips23_higgs.py
```

重跑时将上游 Git 仓库置于 `.tmp/neurips23-upstream`，确保含上述提交。将 RTDL 的 `higgs_small` 放进 `.tmp/neurips23-data/`。从项目根目录运行[试跑入口](../../../experiments/ours_vs_lasso/neurips23_higgs.py)。程序从固定 Git 对象载入上游数据处理、MLP 和预热模块，仅替换数据根路径并去掉未使用的 OpenML 导入。默认拒绝覆盖已有结果，以下命令输出到新目录。

```text
python experiments/ours_vs_lasso/neurips23_higgs.py --method original --out .tmp/higgs-recheck
python experiments/ours_vs_lasso/neurips23_higgs.py --method all --out .tmp/higgs-recheck
python experiments/ours_vs_lasso/neurips23_higgs.py --method univariate --out .tmp/higgs-recheck
python experiments/ours_vs_lasso/neurips23_higgs.py --method flow --out .tmp/higgs-recheck
```

## 2026 年 12 月 7 日补充比较

[本次结果](CLAIMS.md)直接使用 LassoFlexNet 定稿的 HI 列作为参照。本地 LassoFlexNet 复现的内部验证集不参与这次比较。论文[附录 C.2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lui26a/lui26a.pdf#page=18)说明以验证指标做 100 次 Optuna 搜索，并明确表 7 的测试结果来自 10 次模型初始化。我们固定选列器和 MLP 超参数，只重复下游初始化，未复现搜索。

补跑[上游的加噪副本](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/deep_tabular/utils/data_tools.py#L83-L92)。有放回抽取原始列，将该列和同标准差的独立高斯噪声各乘 0.5 后相加。新增列占总输入的 50% 或 75%。原四种输入沿用已存的选择器分数和排名，新两种输入分别训练一次选择器。六种输入各自比较选 28 列与全列两种 MLP。两者的训练、验证、测试行号和下游种子均配对。

每组使用种子 0 至 9。先核对原四种输入下两种方法的输入指纹、配置、样本行号及预测，再复用各自前 3 个种子。合计复用 24 份、新训练 96 份测试预测。保存的[分数、行号和预测](claims/)可用于复算。回放时把保存的逐样本 logit 交给原始测试函数，逐次核对返回的 score 与独立计算的 AUROC，并另算准确率。论文表格核对按占比、方法、下游模型和数据集名称对齐，比较印刷精度下是否完全相等。两篇论文的文件指纹和逐组计数见[核对记录](claims/table-audit.json)。

复核时用上文的固定上游版本，将[NeurIPS 原文](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf)及 [ICML 定稿](https://raw.githubusercontent.com/mlresearch/v306/main/assets/lui26a/lui26a.pdf)分别放到 `.tmp/claim-neurips23.pdf` 和 `.tmp/neurips23-lui26a.pdf`。解析原表需要 PyMuPDF。以下命令分别执行[跨表核对](../../../experiments/ours_vs_lasso/audit_higgs_tables.py)、[计分复核](../../../experiments/ours_vs_lasso/report_higgs_claims.py)和[绘图](../../../experiments/ours_vs_lasso/plot_higgs_claims.py)。

```text
python -X utf8 experiments/ours_vs_lasso/audit_higgs_tables.py
python -X utf8 experiments/ours_vs_lasso/report_higgs_claims.py
python -X utf8 experiments/ours_vs_lasso/plot_higgs_claims.py
```

本次[补跑程序](../../../experiments/ours_vs_lasso/higgs_claim_runs.py)使用与试跑相同的环境。每个 MLP 工作进程使用单线程。运行日志在本机 `.tmp/claim-{select,flow,corrupted,all}.log`。下列命令保留了本次的任务分组，并将重跑输出改到新目录以保护归档。

```text
python -X utf8 experiments/ours_vs_lasso/higgs_claim_runs.py --mode select --out .tmp/higgs-claims-recheck
python -X utf8 experiments/ours_vs_lasso/higgs_claim_runs.py --mode flow --cases 0 1 4 5 --jobs 4 --out .tmp/higgs-claims-recheck
python -X utf8 experiments/ours_vs_lasso/higgs_claim_runs.py --mode flow --cases 2 3 --jobs 2 --out .tmp/higgs-claims-recheck
python -X utf8 experiments/ours_vs_lasso/higgs_claim_runs.py --mode all --cases 2 3 4 5 0 1 --jobs 4 --out .tmp/higgs-claims-recheck
```

## 2026 年 12 月 7 日等预算联合搜索

本次研究限定在 Higgs 98k。六种输入与前一轮一致。比较全列 MLP 和 Flow + gate + ADMM 选 28 列再训练 MLP。两条管线分开搜索。原表中的 LassoFlexNet 是端到端模型，保留外部报告值。本地固定参数的 LassoFlexNet 不计入等预算排名。

### 选模与复评

- 按[原论文附录 C–D](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=16)和[全列](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/tune_baseline.py)、[联合搜索程序](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/tune_full_pipeline.py)分别调用原版 MLP 参数采样函数。使用 Optuna 3.1.0 的 TPESampler，种子 10。每种输入、每条管线以种子 1 完成 100 次验证集评估。每个候选最多 200 轮，按验证 AUROC 取最佳轮次，平分取最早。沿用上游代码中的停止条件，距离最佳轮次超过 20 轮时结束。原脚本声明 MedianPruner 但没有调用剪枝，本次同样不按中间成绩剪掉试验。
- MLP 有 1 到 8 个隐藏层，首层、中间层和末层分别采样 1 到 512 个单元，所有中间层共享宽度。dropout 从 0 至 0.5 采样，权重衰减从 10⁻⁶ 至 10⁻³ 对数采样，二者均允许改为零。学习率从 10⁻⁵ 至 10⁻² 对数采样。原有类别嵌入维数仍参与采样，纯数值 Higgs 不使用该参数。沿用 AdamW、批量 512、5 轮预热和第 40、80 轮各乘 0.1。
- 我们仅开放一个选择器参数。在原正则强度 0.021935347467660904 上乘以 0.25、0.5、1、2 或 4，与 MLP 参数在同一 trial 中采样。该范围是本研究的选择，原基准未提供 Flow 的参数。预先计算五个训练集排名，同一输入、相同种子与相同正则只拟合一次。预训练、去噪、门控、打分和 ADMM 更新方式固定。只用训练集拟合列排名与分位数变换。每次选列后按原列的入选顺序重新拟合变换。
- 选出验证 AUROC 最高的候选后锁定配置和搜索记录的 SHA-256。[复评程序](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/run_full_pipeline.py)给选择器和下游传入相同种子。两边均用 0 至 9，Flow 每个种子重新生成排名，种子 1 复用同一训练结果。10 个种子共用同一数据划分，不能解释为十折。搜索期不调用测试预测。该测试集此前用于试跑，属于已查看的数据。

### 固定排名的交叉对照

在每组输入的联合搜索配置锁定后，固定选择器种子 1，将原正则及最佳候选的正则分别与默认 MLP 和该候选的 MLP 交叉组合。每个组合重训 10 个同种子的 MLP。若正则相同，复用相同排名和预测。这个比较不另行寻找超参数，不通过测试集回选模型。比较同列下两种 MLP 的均值差可以衡量更换下游配置的影响；比较相同 MLP 下两套列的均值差可以衡量本次更换正则的影响。该对照只覆盖一个选列种子。

### 实现、日志与恢复

[数据和排名](../../../experiments/ours_vs_lasso/higgs_hpo_data.py)直接调用冻结的 Flow 实现。[联合搜索和复评](../../../experiments/ours_vs_lasso/higgs_hpo.py)沿用上游 MLP、搜索函数和数据处理，采用当前 PyTorch、单卡 FP32、独立的批次打乱生成器、融合 AdamW 和 CUDA Graph。批次在显卡上索引，每轮丢弃不满一批的训练尾部。验证、测试各自整批评分。相比上游的 DataLoader、逐批评估和软件版本，属于协议级对齐，不保证逐位相同。加速前以相同初值与批次核对六轮普通训练和图回放，dropout 为 0 和 0.1 时两者的验证预测均逐项一致；独立核对了学习率日程与含并列分数的 AUROC。

在上文环境的临时目录另装 Optuna 3.1.0、Alembic 1.9.2、cmaes 0.9.1、Mako 1.2.4。运行时将 `.tmp/higgs-hpo/deps` 加入 PYTHONPATH，并将 OMP、MKL、OpenBLAS 线程数各设为 1。每个数据设置的[记录目录](tuned/)内有选择器分数、按方法保存的逐候选验证曲线、锁定的配置及复评预测。搜索中断后使用相同环境执行同一命令，重放每一次提议和验证值，只有完全匹配已存配置才续跑。日志在 `.tmp/higgs-hpo/selectors.log` 和 `.tmp/higgs-hpo/studies.log`。

```text
python -B -u -X utf8 experiments/ours_vs_lasso/higgs_hpo_data.py
python -B -u -X utf8 experiments/ours_vs_lasso/higgs_hpo.py --methods all flow --stage both
python -B -u -X utf8 experiments/ours_vs_lasso/higgs_hpo_cross.py --wait
python -B -u -X utf8 experiments/ours_vs_lasso/report_higgs_hpo.py
python -B -u -X utf8 experiments/ours_vs_lasso/plot_higgs_hpo.py
```

本次排名预计算与全列搜索并行。[交叉对照程序](../../../experiments/ours_vs_lasso/higgs_hpo_cross.py)等到对应输入的联合搜索配置锁定才开始，日志位于 `.tmp/higgs-hpo/cross.log`。[复核程序](../../../experiments/ours_vs_lasso/report_higgs_hpo.py)从头重放 Optuna 提议，复查验证曲线、早停、最终排名和预测文件哈希，调用原版测试函数重新计算分数。参数 `--cases 0` 只检查第一组，不改写全表。六组齐备后不传该参数即可生成完整汇总。

预检曾因调用学习率函数时漏传初始学习率而在第一轮前退出。补齐传参后重跑学习率和图回放检查，再开始正式搜索。原始输入和检查点留在本地，当前实验只覆盖 MLP。
