# 512 维 Ring 与 XOR Flow Matching 完整复跑

四个已有配方从头重跑后，**仅在 $Y$ 预热使用 60% 列 dropout 的 32 通道 MLP** 得到 Ring 12/12、XOR 10/12。后续在预热使用 50% 列 dropout，ResNet 追平这组前二命中数。固定 50% 时，ResNet 的 XOR 命中比 MLP 多一个 Fold。 [50% 配对结果](#50-预热-feature-dropout)

## 排名与剪枝结果

| 配方 | XOR 两列都进前二 | Ring 两列都进前二 | XOR 两列都在 $Z$ | Ring 两列都在 $Z$ |
| --- | ---: | ---: | ---: | ---: |
| 32 通道 MLP，仅预热启用列 dropout | 10/12 | 12/12 | 12/12 | 12/12 |
| 32 通道 ResNet，恒定学习率 | 6/12 | 12/12 | 9/12 | 12/12 |
| 32 通道 ResNet，余弦学习率 | 4/12 | 12/12 | 7/12 | 12/12 |
| 原始列 MLP，延迟软阈值 | 11/12 | 0/12 | 11/12 | 0/12 |

32 通道 MLP 的 XOR 两个失手点是种子 4 的 Fold 1、2，终点 $Z$ 分别有 16、14 列。它与原始列 MLP 的 XOR Recall@2 同为 91.67%。前者有两个 Fold 各漏一列，后者有一个 Fold 漏两列。32 通道 MLP 的终点 $Z$ 非零列数中位数在 XOR 是 14、Ring 是 33.5，24 个任务 Fold 均留有额外列。原始列 MLP 在 XOR 有 8/12 个 Fold 的 $Z$ 恰好只留两列真值。

与同骨干余弦对照相比，恒定学习率把 XOR 的终点前二命中从 4/12 提高到 6/12，最后 32 次 ADMM 更新中，真值在 $Z$ 中的状态切换从 296 次降到 0。32 通道 MLP 的比较还涉及骨干、预训练和 dropout 调度，不能把差距归因于单个开关。

![每个 Fold 在前二找回的真值列数](<20261203-flow-ranking-replay/top-two-by-fold.png>)

[逐 Fold 名次和支持集](<20261203-flow-ranking-replay/folds.csv>) · [指标汇总](<20261203-flow-ranking-replay/metrics.csv>) · [完整终点分数及环境](<20261203-flow-ranking-replay/summary.json>) · [可编辑 SVG](<20261203-flow-ranking-replay/top-two-by-fold.svg>)

## 数据与指标

Ring 和 XOR 各用数据种子 4、5，编号从 0 开始的 Fold 0–5 全部覆盖。每个种子 1,000 条原始样本。各配方在每个「任务 × 种子 × Fold」使用同样的拟合行、验证预留行和留出行，分别为 705–706、128、166–167 条。列顺序和标准化跟随各自的历史配置，比较以原始列编号对齐。每个 Fold 都从头训练。

用于排名的 $Y$ 训练阶段只对标签加噪，各组均以干净的 $X$ 作条件并预测干净 $Y$。每个原始输入特征的最终分数为 $A_j|g_j|$，其中 $A_j$ 是对应首层投影权重的范数。名次从 1 开始。主指标是两列真值同时进前二的 Fold 数，Recall@2 也给只找回一列的 Fold 计分。训练结束后另核对 $Z$ 保有的真值及总列数。

## 配方

| 配方 | 骨干与训练 |
| --- | --- |
| 32 通道 ResNet，余弦学习率 | 128 宽 ResNet、全 1 gate、无 dropout。1,500 步无标签 $X$ 预训练、3,000 步 $Y$ 预热、6,000 步 ADMM。$Y$ 阶段 AdamW 从 0.001 余弦降到 0.00003。 |
| 32 通道 ResNet，恒定学习率 | 与上组在同一个 Fold 共用 $X$ 骨干，$Y$ 预热和 ADMM 全程固定 0.001。 |
| 32 通道 MLP，仅预热启用列 dropout | 128 宽 SiLU MLP。无 $X$ 预训练，$Y$ 前 3,000 步使用 60% 列 dropout，后 6,000 步 ADMM 关闭列 dropout。$Y$ 阶段沿用余弦学习率。 |
| 原始列 MLP，延迟软阈值 | 历史宽度 32 的小 MLP，保留其训练 Fold 标准化、60% 列 dropout、逐 Fold 冻结的 $C$ 和 Adam。前 420 轮跟踪 ADMM 并关闭软阈值，之后开启至第 800 轮。 |

三个 32 通道配方每 32 步做近端更新，沿用既定的 $\rho=0.03$，XOR 的 $C=0.021935347$，Ring 的 $C=0.020435508$。这两个 $C$ 来自之前的实验。本次结果比较既有配方，需要新数据种子才能独立验证择优结论。两条 ResNet 的比较只改 $Y$ 学习率，其余两条配方保留各自的骨干、输入和训练配置。

共核对 96 条配方结果，两个运行入口每个任务 Fold 的数据和划分哈希一致。与历史可比结果核对，原始列 24 条、ResNet 24 条、仅预热启用 dropout 的宽 MLP 4 条均逐分数精确复现。

## 50% 预热 feature dropout

沿用上面相同的种子、Fold、拟合样本、$C$ 和终点评分，给两种 32 通道骨干各重训一组。MLP 只把预热时的 60% 改成 50%，保留原余弦学习率和无 $X$ 预训练的设置。ResNet 保留 $X$ 预训练及 $Y$ 阶段恒定 0.001，只在 $Y$ 预热加 50% feature dropout。两条线都在进入 ADMM 时关闭 dropout。两组 $Y$ 阶段继续用 3,000 步预热及 6,000 步 ADMM。

预热中，每步为 512 个原始特征独立抽取保留掩码。一条原始特征对应的 32 个输入通道和批内各样本共用这一位掩码。保留的特征按 $1/(1-p)$ 缩放，50% 时是乘 2。掩码随机流与模型初始化、批次、时间、标签噪声的随机流独立。此配置训练时直接屏蔽展开后的整列，模型 gate 仍由优化器学习。

| 配方 | XOR 两列都进前二 | Ring 两列都进前二 | XOR 两列都在 $Z$ | Ring 两列都在 $Z$ |
| --- | ---: | ---: | ---: | ---: |
| MLP，预热 dropout 60% | 10/12 | 12/12 | 12/12 | 12/12 |
| MLP，预热 dropout 50% | 9/12 | 12/12 | 12/12 | 12/12 |
| ResNet，恒定学习率、无 dropout | 6/12 | 12/12 | 9/12 | 12/12 |
| ResNet，恒定学习率、预热 dropout 50% | 10/12 | 12/12 | 11/12 | 12/12 |

MLP 从 60% 改到 50% 后，种子 4 的 Fold 1、2 都从第 3、1 名升到第 2、1 名。种子 4 的 Fold 3、5 和种子 5 的 Fold 0 则各有一列掉到第 3 名。三处排名退步时，两列仍都保留在 $Z$。

ResNet 加 50% 后，XOR 原先找齐的六个 Fold 全部保持，再找回四个。剩下两个未命中点分别是种子 4 的 Fold 5（第 156、345 名，$Z$ 两列均为零），以及种子 5 的 Fold 0（第 1、3 名，两列仍在 $Z$）。ResNet 的 50% 配方与 MLP 的 60% 配方在两列前二的 Fold 数上打平。MLP 60% 的 XOR Recall@2 是 91.67%，ResNet 50% 是 87.50%，差别来自后者有一个 Fold 漏掉两列。

本轮新增 48 次训练，GPU 和 PyTorch 版本与上轮一致，按数据及样本划分哈希配对。用于比较的 0% ResNet 和 60% MLP 来自同批数据的上轮完整复跑。两种骨干还保留各自的学习率和 $X$ 预训练配置，跨骨干成绩属于整套配方比较。

将新 ResNet 入口的 dropout 概率设回 0，在 XOR 种子 4 的 Fold 2 核对，预热和终点的 512 个分数均逐值复现 0% 参照。加 50% 后该 Fold 从第 59、9 名变成第 2、1 名。 [0% 核对记录](<20261203-flow-ranking-dropout50/zero-control.json>)

![50% 预热 feature dropout 与各自参照的逐 Fold 命中](<20261203-flow-ranking-dropout50/top-two-by-fold.png>)

[逐 Fold 名次和支持集](<20261203-flow-ranking-dropout50/folds.csv>) · [指标汇总](<20261203-flow-ranking-dropout50/metrics.csv>) · [完整终点分数和运行配置](<20261203-flow-ranking-dropout50/summary.json>) · [可编辑 SVG](<20261203-flow-ranking-dropout50/top-two-by-fold.svg>)

## 复跑

使用同一台 Windows 主机和同一个项目解释器。三组 32 通道配方沿用 CUDA 图和融合 AdamW，小 MLP 沿用单线程 CPU。两个进程各限制为一个 CPU 计算线程，CUDA 只有一个训练进程。启动时 NumPy 先导入触发 `0xC06D007E`，调整为先导入 PyTorch 后，NumPy 矩阵运算和 CUDA 检查通过。共享 Anaconda 未修改。

从仓库根目录运行。历史入口仍由本地 `.tmp/ring-joint-flow` 提供，输出清单中保存了直接依赖和数据配置的哈希。换新的输出目录可从头复跑。

~~~powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$python = '.tmp/all-baselines-20261128/env/Scripts/python.exe'
$evidence = 'docs/研究记录 Research Record'
$root = '.tmp/flow-ranking-replay-20261203'
$replay = @('--legacy', '.tmp/ring-joint-flow', '--reference', "$evidence/20261130-ring-conditional-dimensions/x-pretrain-y-flow.json", '--archive', "$evidence/20261129-poly-auto-raw-512/fold_metrics.csv")
& $python -u -m studies.feature_ranking.replay_flow_rankings --lane wide @replay --out "$root/wide"
& $python -u -m studies.feature_ranking.replay_flow_rankings --lane compact @replay --out "$root/compact"
& $python -m studies.feature_ranking.report_flow_ranking_replay --source $root --out "$root/report" --plot
~~~

复跑 50% 预热 feature dropout，并与上面的 60% MLP 和无 dropout ResNet 配对。

~~~powershell
$followup = '.tmp/flow-ranking-dropout50-20261203'
& $python -u -m studies.feature_ranking.replay_flow_rankings --lane dropout50 @replay --out "$followup/run"
& $python -m studies.feature_ranking.report_flow_ranking_replay --source "$followup/run" --dropout-baseline "$evidence/20261203-flow-ranking-replay/summary.json" --out "$followup/report" --plot
~~~
