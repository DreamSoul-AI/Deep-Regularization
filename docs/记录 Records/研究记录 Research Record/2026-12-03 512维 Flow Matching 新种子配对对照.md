# 512 维 Flow Matching 新种子配对对照

新增种子 7、8、9 上，两项任务共用时，**旧 32 通道 MLP、预热 60% feature dropout** 的配方领先，XOR 为 14/18，Ring 为 18/18。当前预热 50% 的 ResNet 分别为 12/18、18/18。单看 XOR，原始列小 MLP 为 18/18。

## 排名结果

| 配方 | XOR 两列都进前二 | Ring 两列都进前二 | XOR 两列都在 $Z$ | Ring 两列都在 $Z$ |
| --- | ---: | ---: | ---: | ---: |
| 32 通道 MLP，预热 60% dropout | 14/18 | 18/18 | 18/18 | 18/18 |
| 原始列小 MLP，延迟软阈值 | 18/18 | 3/18 | 18/18 | 2/18 |
| 32 通道 ResNet，预热 50% dropout | 12/18 | 18/18 | 15/18 | 18/18 |
| 32 通道 ResNet，无 dropout，ADMM 6,000 步 | 8/18 | 16/18 | 11/18 | 18/18 |
| 32 通道 ResNet，无 dropout，续至 ADMM 12,000 步 | 8/18 | 18/18 | 11/18 | 18/18 |

**XOR 的 MLP 与 ResNet 优势随种子变化。** 两个带预热 dropout 的配方，种子 7 的 MLP、ResNet 分别为 5/6、6/6，种子 8 为 3/6、4/6，种子 9 为 6/6、2/6。合计 18 个配对 Fold 中，MLP 独自找齐 5 个，ResNet 独自找齐 3 个，另 10 个同结果。加上此前相同协议的种子 4、5，旧 MLP 与 ResNet 的 XOR 分别为 24/30、22/30，Ring 均为 30/30。 [此前配对结果](<2026-12-03 512维 Ring 与 XOR Flow Matching 完整复跑.md#50-预热-feature-dropout>)

**翻倍训练改善了 Ring。** 无 dropout ResNet 的两个 Ring 漏点都补了回来。种子 7 的 Fold 2 从第 5、1 到第 2、1，种子 8 的 Fold 5 从第 1、3 到第 1、2。XOR 在两个终点找齐的是同样 8 个 Fold，另外 10 个 Fold 仍未找齐。续训后 $Z$ 非零列中位数下降，XOR 从 134.5 到 102，Ring 从 150 到 121。

![新种子逐 Fold 真值命中数](<20261203-flow-ranking-seeds789/top-two-by-fold.png>)

[逐 Fold 排名和保留数](<20261203-flow-ranking-seeds789/folds.csv>) · [逐种子统计](<20261203-flow-ranking-seeds789/by-seed.csv>) · [汇总指标](<20261203-flow-ranking-seeds789/metrics.csv>) · [终点分数和环境](<20261203-flow-ranking-seeds789/summary.json>) · [可编辑 SVG](<20261203-flow-ranking-seeds789/top-two-by-fold.svg>)

## 配对设计

对比原始列小 MLP、32 通道 MLP 和 32 通道 ResNet 的已有配置。数据种子 7、8、9 相对于之前比较配方的种子 4、5 是新增的。每个种子 1,000 条样本，XOR 和 Ring 各跑 Fold 0–5，共 36 个任务 Fold。拟合行、预留行和留出行分别为 705–706、128、166–167 条，配对时逐任务核对数据和行划分的哈希。历史小 MLP 沿用原列置换和训练 Fold 标准化；32 通道配方沿用原始列顺序和既有缩放。

各组在排名训练时都以干净的 $X$ 作条件，只加噪 $Y$ 并预测干净标签。统一在终点按连续分数 $A_j|g_j|$ 排名。主指标是每项任务两列真值同时进前二的 Fold 数，另外核对 Recall@2、两列同时保留在 $Z$ 和终点 $Z$ 的非零总数。

| 配方 | 原训练配置 |
| --- | --- |
| 原始列小 MLP | 宽度 32。原优化器和列 dropout，沿用独立制定的原始列 Auto 校准产物中的逐 Fold 正则强度。前 420 轮保留 ADMM 跟踪、关闭软阈值，之后开启至第 800 轮。 |
| 32 通道 MLP | 128 宽 SiLU MLP。3,000 步 $Y$ 预热使用 60% feature dropout，进入 6,000 步 ADMM 时关闭。$Y$ 阶段使用原余弦学习率。 |
| 32 通道 ResNet，预热 50% | 128 宽残差 MLP，先做 1,500 步 $X$ 去噪预训练，$Y$ 预热 3,000 步、ADMM 6,000 步。$Y$ 阶段学习率恒定 0.001，50% feature dropout 只用于 $Y$ 预热。 |
| 32 通道 ResNet，无 dropout | 与上组共享 $X$ 预训练骨干，$Y$ 的学习率和其余设置相同。第 6,000 步保存排名，在同一次训练中携带权重、AdamW、调度器、随机序列、$Z$ 和 $u$ 原样继续到第 12,000 步。 |

三个 32 通道版本使用相同任务固定 $C$，XOR 为 0.021935347、Ring 为 0.020435508，$\rho=0.03$，每 32 步更新近端状态。比较保留不同配方原有的骨干、输入处理、预热和训练预算。原始列小 MLP 的逐 Fold $C$ 来自既有训练资料，本轮未按新结果改配置。

## 复跑

同一主机和 Python/PyTorch 环境。32 通道配方使用单个 CUDA 进程，原始列小 MLP 使用 CPU。每个进程各限一个 CPU 计算线程。命令从仓库根目录执行，旧模型入口复用本机 `.tmp/ring-joint-flow`，运行清单保留实际依赖和参考文件的哈希。

~~~powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$python = '.tmp/all-baselines-20261128/env/Scripts/python.exe'
$evidence = 'docs/研究记录 Research Record'
$root = '.tmp/flow-ranking-seeds789-20261203'
$replay = @('--legacy', '.tmp/ring-joint-flow', '--reference', "$evidence/20261130-ring-conditional-dimensions/x-pretrain-y-flow.json", '--archive', "$evidence/20261129-poly-auto-raw-512/fold_metrics.csv")
& $python -u -m studies.feature_ranking.replay_flow_rankings --lane expanded --seeds 7 8 9 @replay --out "$root/wide"
& $python -u -m studies.feature_ranking.replay_flow_rankings --lane compact --seeds 7 8 9 @replay --out "$root/compact"
& $python -m studies.feature_ranking.report_flow_ranking_replay --source $root --out "$root/report" --plot
~~~
