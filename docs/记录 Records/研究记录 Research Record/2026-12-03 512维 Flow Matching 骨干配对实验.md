# 512 维 Flow Matching 骨干配对实验

配置对齐后，**32 通道 MLP 在预热 50% 和全程无 dropout 两种设置下，XOR 的前二命中都比 ResNet 多**。旧 MLP 改用对齐后的 50% 配方后，XOR 也从旧配方的 14/18 提到 18/18。这个对照说明在这批数据上，骨干和训练配置都会影响结果。

## 排名结果

| 骨干 | 预热 feature dropout | XOR 两列都进前二 | Ring 两列都进前二 | XOR 两列都在 $Z$ | Ring 两列都在 $Z$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 通道 MLP | 50% | 18/18 | 18/18 | 18/18 | 18/18 |
| 32 通道 ResNet | 50% | 12/18 | 18/18 | 15/18 | 18/18 |
| 32 通道 MLP | 0% | 11/18 | 17/18 | 13/18 | 18/18 |
| 32 通道 ResNet | 0% | 8/18 | 16/18 | 11/18 | 18/18 |

**同用 50% dropout。** XOR 上 MLP 独自找齐 6 个 Fold，剩余 12 个两组都找齐。种子 7 两组都是 6/6，种子 8 是 6/6 对 4/6，种子 9 是 6/6 对 2/6。Ring 两组都找齐所有 Fold。

**同样关闭 dropout。** XOR 上 MLP 独自找齐 4 个 Fold，ResNet 独自找齐 1 个，另 13 个结果相同。分种子看，MLP 和 ResNet 分别是 5/6 对 4/6、1/6 对 2/6、5/6 对 2/6。两条线在全部 Ring Fold 都把两列留在 $Z$，排名上 MLP 比 ResNet 多找齐一个 Fold。无 dropout 的终点 $Z$ 非零列中位数，XOR 为 MLP 18、ResNet 134.5，Ring 为 MLP 74、ResNet 150。

**旧 MLP 的配方也有影响。** 同一批 Fold 上，旧 MLP 的原训练是 60% 预热 dropout、没有 $X$ 预训练、$Y$ 学习率余弦衰减，XOR 得到 14/18。这次三项训练设置一起对齐后得到 18/18。这个差值属于整套训练改动。仅比较这次同配方的 MLP 和 ResNet 时，结构差异是一条残差直连。 [旧配方结果](<2026-12-03 512维 Flow Matching 新种子配对对照.md>)

本次共完成 36 个配对任务 Fold 和 144 次训练。两条 ResNet 线共 72 个终点的 512 列分数、排名和 $Z$ 支持与此前结果逐值一致。

![同配方下两种骨干的逐 Fold 真值命中](<20261203-flow-backbone-matched/top-two-by-fold.png>)

[逐 Fold 名次和支持集](<20261203-flow-backbone-matched/folds.csv>) · [逐种子结果](<20261203-flow-backbone-matched/by-seed.csv>) · [汇总结果](<20261203-flow-backbone-matched/metrics.csv>) · [完整终点分数和环境](<20261203-flow-backbone-matched/summary.json>) · [可编辑 SVG](<20261203-flow-backbone-matched/top-two-by-fold.svg>)

## 配对设计

用种子 7、8、9，比旧 32 通道 MLP 和现有 ResNet。Ring 和 XOR 各跑 Fold 0–5，每项任务 18 个 Fold。每组沿用同一数据和行划分，705–706 条拟合、128 条预留、166–167 条留出。主指标为两列真值同时进前二的 Fold 数，终点直接按 $A_j|g_j|$ 排名，同时记录两列在 $Z$ 中的保留状态。

两条骨干使用相同的输入编码、输入 gate、初始化、宽度 128、可学习层和 2,149,633 个参数。ResNet 多出一条残差直连，直连跨过两层线性变换和中间的 SiLU。对齐版 MLP 与历史模型在初始状态和固定输入的前向输出逐值相同。

两种骨干均先做 1,500 步无标签 $X$ 去噪预训练，沿用相同的 AdamW 及 0.001 至 0.00003 的余弦学习率。随后用干净 $X$ 作条件，对 $Y$ 加噪并预测干净 $Y$。$Y$ 预热 3,000 步，ADMM 6,000 步，AdamW 学习率全程恒定 0.001。模型初始化种子为 0，批大小为 256。每个任务 Fold 的四个配方共用批次、时间和标签噪声序列。50% 组共用列掩码随机序列，只在 $Y$ 预热开启。0% 组全程无 dropout。训练参数 $C_{\rm XOR}=0.021935347$、$C_{\rm Ring}=0.020435508$、$\rho=0.03$，每 32 步更新 ADMM，保留原配方的末尾近端更新。

## 复跑

在仓库根目录运行。实际使用单 CUDA 进程及单 CPU 计算线程。运行清单记录环境及实现哈希。ResNet 的两个设置逐 Fold 核对上一轮的完整分数。

~~~powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$python = '.tmp/all-baselines-20261128/env/Scripts/python.exe'
$evidence = 'docs/研究记录 Research Record/20261203-flow-ranking-seeds789'
$root = '.tmp/flow-backbone-matched-20261203'
& $python -u -m studies.feature_ranking.compare_flow_backbones --reference "$evidence/summary.json" --out "$root/run"
& $python -m studies.feature_ranking.report_flow_ranking_replay --matched-backbones --source "$root/run" --out "$root/report" --plot
~~~

## Y 预热只训练 gate

使用相同的 32 通道 MLP、数据种子 7、8、9 和 Fold 0–5。先按原配方做 1,500 步 $X$ 去噪预训练，结束时装回初始 $Y$ 输出头。$Y$ 的 3,000 步预热只训练 gate，冻结首层投影、骨干和 $Y$ 输出头。比较预热 50% feature dropout 与预热无 dropout 两组。

进入 ADMM 时解冻全网、关闭 dropout。AdamW 沿用预热结束时 gate 的状态，其余权重从各自第一次梯度更新开始累计 AdamW 状态。$Y$ 阶段学习率固定 0.001。$Y$ 训练目标、6,000 步 ADMM 和直接按 $A_j|g_j|$ 排名的口径均沿用上面的联合预热。预热结束逐值检查冻结权重与起点一致，核对 AdamW 只建立了 gate 的状态，另在终点核对解冻后其余权重收到更新。

| $Y$ 预热训练参数 | 预热 feature dropout | XOR 两列进前二 | Ring 两列进前二 |
| --- | ---: | ---: | ---: |
| 全网联合训练 | 50% | 18/18 | 18/18 |
| 只训练 gate | 50% | 2/18 | 0/18 |
| 全网联合训练 | 0% | 11/18 | 17/18 |
| 只训练 gate | 0% | 0/18 | 0/18 |

72 个新增训练全部通过冻结与解冻核验。只训 gate 的两组在结束预热时，两项任务都没有 Fold 找齐两列。以 XOR 为例，预热中每个 Fold 的最大 gate 绝对位移，中位数为无 dropout 2.20、50% dropout 1.46。门控确实学出了变化，真值排序并未因此变准。

只训 gate 的 50% 组，XOR 仅在种子 7 的 Fold 5 和种子 9 的 Fold 2 于 ADMM 后找齐两列。Ring 使用 50% 后，终点 $Z$ 同时保留两列真值的次数从 2/18 增至 9/18，前二仍是 0/18。这个结果适用于从 $X$ 预训练切换后冻结初始 $Y$ 输出头的设计。

![只预热 gate 与联合预热的逐 Fold 排名](<20261203-flow-gate-only-warmup/top-two-by-fold.png>)

[逐 Fold 名次和 gate 变化](<20261203-flow-gate-only-warmup/folds.csv>) · [逐种子结果](<20261203-flow-gate-only-warmup/by-seed.csv>) · [汇总结果](<20261203-flow-gate-only-warmup/metrics.csv>) · [终点分数和配置](<20261203-flow-gate-only-warmup/summary.json>) · [可编辑 SVG](<20261203-flow-gate-only-warmup/top-two-by-fold.svg>)

复跑命令沿用上面的环境变量。

~~~powershell
$baseline = 'docs/研究记录 Research Record/20261203-flow-backbone-matched/summary.json'
$gate = '.tmp/flow-gate-only-warmup-20261203'
& $python -u -m studies.feature_ranking.compare_flow_backbones --gate-only-warmup --reference $baseline --out "$gate/run"
& $python -m studies.feature_ranking.report_flow_ranking_replay --gate-only-baseline $baseline --source "$gate/run" --out "$gate/report" --plot
~~~
