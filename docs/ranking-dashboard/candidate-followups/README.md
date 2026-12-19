# 候选二至四的特征排名对照

2026年11月29日。候选一暂缓。候选二中，固定原训练，排名乘第一层权重列范数能稳定改善 512 维四任务恢复率。候选三的独立 gate 续训没有超过续训前的共享 gate。候选四已经验证组 L1、组 L1/L2 与层级投影的执行，当前 ADMM-L1 与 PQI 的排名仍低于同数据的原生 LassoNet。

[实验看板](<../../实验看板 Deep Regularization.md>) · [汇总数据](summary.json) · [逐折核验](verified_folds.jsonl)

## 候选二 | Gate 与 A × Gate

设训练后的共享 gate 为 $g_j$，第一层对应列范数为 $A_j=\lVert W^1_{:,j}\rVert_2$。将 $g_j$ 乘上常数、把该权重列除以同一常数，前向的有效输入权重 $g_jW^1_{:,j}$ 保持相同。$A_j|g_j|$ 保留了这项乘积的幅度，$|g_j|$ 单独反映 gate 的大小。

下表每档使用同一批 120 个原训练模型，数据种子 1–5、四任务、每任务六折。直接按原始分数排名时，不施加额外的最终阈值。加阈值时，两种分数共用同一个原方法阈值。表内的胜／平／负以数据种子为单位。

| 训练 C | 读出 | Gate | A × Gate | 提升百分点 | 胜／平／负 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.05 | 原始分数 | 56.67% | 62.01% | +5.35 | 5／0／0 |
| 0.05 | 同一最终阈值 | 57.08% | 62.01% | +4.93 | 5／0／0 |
| 0.1 | 原始分数 | 61.11% | 65.21% | +4.10 | 4／1／0 |
| 0.1 | 同一最终阈值 | 61.11% | 65.21% | +4.10 | 4／1／0 |

`C=0.1` 时，XOR 保持 93.33%，Ring 从 40.00% 升至 55.00%。差值使用未四舍五入的折均值。

另在原始种子 0 的 128／512 维 XOR、Ring 上，把前向乘法保持原样，比较在 ADMM 一致性项里使用 $g$ 或 $gA$。两边分别读出 $|g|$ 和 $A|g|$。同一个旧模型续训时，512 维 XOR 在两种训练坐标和两种读出下均为 100%。Ring 上，训练约束 $g$ 得 16.67%／16.67%，训练约束 $gA$ 得 25.00%／16.67%，顺序为 $|g|$／$A|g|$。续训前按 $A|g|$ 已有 50.00%。从头训的配对控制也没有显示使用 $gA$ 训练能稳定改善排名。该初测给两种坐标使用同一个数值的 `C` 和 `ρ`，坐标尺度不同，后续若测试训练收益需要先对齐实际稀疏度。排名试验保留真实前向权重，永久联合剪枝留待后续。

## 候选三 | 逐样本 Gate

固定折内训练行 ID，为每行学习 $G_n$，骨干权重共享。每轮在整张 $G$ 上做一次全局比值更新，$Z,U$ 与 $G$ 同形。目标对每行平均增广损失，并将 $\|\mathrm{vec}(G)\|_1/\|\mathrm{vec}(G)\|_2$ 除以 gate 行数的平方根，使复制共享 gate 时正则量纲一致。近端步骤在若干阈值方向上用原比值目标比较候选，属于近似求解。共享和逐样本拟合共用这一更新。

逐样本读出先保留每行的 gate 或实际删除损失，再跨训练行平均。幅度取 $A_j\operatorname{mean}_n|G_{nj}|$。删除损失是将标准化输入的一列置零后，重新前向得到的逐样本损失变化，先取绝对值再平均。只有训练行拟合了局部 gate，也只有训练行用于聚合。当前 benchmark 提供全局特征真值。

### 512 维独立种子复核

复用 `C=0.1` 的 60 个已核验原模型，种子 1–5，每任务 30 折。从同一折原模型分别做 60 轮共享 gate／逐样本 gate 续训，逐样本初始矩阵由共享 gate 按行复制，两边第一步之前具有相同的前向计算。

| 任务 | 续训前 A × Gate | 共享续训 A × Gate | 逐样本续训 A × Gate | 逐样本删除损失 |
| --- | ---: | ---: | ---: | ---: |
| XOR | 93.33% | 93.33% | 93.33% | 93.33% |
| Ring | 55.00% | 48.33% | 51.67% | 0.00% |

Ring 的逐样本幅度较共享续训为 2 胜、3 平、0 负，较原模型为 0 胜、3 平、2 负。逐样本删除损失在 30 个 Ring 折中均未找回真实特征。试过从头训的短配置，512 维逐样本 gate 的 XOR 与 Ring 都是 0%，共享控制也较弱。旧种子 0 的续训在 128 维上保留原幅度成绩，XOR 100.00%，Ring 75.00%。512 维 Ring 的逐样本续训为 50.00%，与原起点相同。

## 候选四 | ADMM-LassoNet 与 PQI

使用原生包的 32×32 LassoNet 骨干、线性 skip 和层级系数 `M=10`。ADMM 同时追踪稀疏 skip 副本 $Z$ 和层级副本 $(P,T)$。L1 对 skip 的各列做组软阈值。PQI 只替换稀疏项，对列范数向量用保留的 canonical L1/L2 近端，并把输出长度放回原列方向。层级投影逐列求解 skip 长度，再按 $M\|P_j\|_2$ 截断第一层对应列。最终按 $\|Z_{:,j}\|_2$ 排名，导出权重在相同支持上单独保证层级可行。训练原始参数的一致性残差与层级违反量均保留。 [LassoNet 原论文](https://jmlr.org/papers/v22/20-848.html)

每组从同一个 40 轮稠密模型出发，继续训练 120 轮。以稠密模型 skip 列范数的 25% 分位点确定 L1 的阈值单位，再乘以稠密 skip 的 Frobenius 范数得到 PQI 阈值单位，使初始一阶收缩量处于相近尺度。早期用 L1 倍率 1 时所有折的 $Z$ 都全零，随后用训练中的实际保留数选择进一步试验的倍率。完整表包括 L1 0.25／0.5、PQI 0.25／0.5／0.75／1，以及更强倍率的单折探索。倍率体现路径覆盖，真实支持仅用于最终评分。

下表用原始种子 0，XOR 和 Ring 各六折。原生 LassoNet 用已核验的路径退出强度，ADMM 用固定训练强度的终点读出，两者的训练日程和读出方式有差异。

| 方法 | 128 XOR | 128 Ring | 512 XOR | 512 Ring |
| --- | ---: | ---: | ---: | ---: |
| 原生 LassoNet 路径 | 100.00% | 0.00% | 83.33% | 0.00% |
| ADMM-L1，倍率 0.25 | 91.67% | 16.67% | 8.33% | 0.00% |
| ADMM-L1，倍率 0.5 | 83.33% | 8.33% | 8.33% | 0.00% |
| ADMM-PQI，倍率 0.75 | 58.33% | 0.00% | 0.00% | 0.00% |
| Random Forest | 0.00% | 100.00% | 0.00% | 100.00% |

在 512 维，较接近稀疏程度的 L1 0.5 与 PQI 0.75，XOR 平均保留 13.3 和 24.7 个非零 $Z$ 列，Ring 为 12.8 和 18.5 个。PQI 的四档完整试验在 512 维两个任务均为 0%。两种方法在该稀疏区间仍有明显原始参数残差，例如 512 维 XOR 平均 primal residual 为 0.326 和 0.325。层级副本和最后导出均通过可行性检查。这一轮的主要缺口是 ADMM-L1 还未追上原生 LassoNet。下一步优先对齐 L1 的正则路径、稀疏预算及求解精度，再判断替换为 PQI 的影响。

## 复跑与验证

以下从仓库根目录运行。`.tmp/candidate-234-ranking/` 存原始日志和检查点。历史缓存与新缓存各自保留。

```powershell
python -m studies.feature_ranking.compare_gate_readout --seed-sweep .tmp/ranking-seed-sweep --penalty-sweep .tmp/ranking-penalty-sweep --output .tmp/candidate-234-ranking/gate-readout
python -m studies.feature_ranking.ranking_candidate_gates --case-dir .tmp/all-baselines-512-20261128/cases --task ring --mode per_sample --warm-start-legacy --local-deletion --output .tmp/candidate-234-ranking/warm-start/per_sample/512
python -m studies.feature_ranking.prepare_gate_replication_cases --penalty-sweep .tmp/ranking-penalty-sweep --output .tmp/candidate-234-ranking/replication-cases
python -m studies.feature_ranking.ranking_candidate_lassonet --case-dir .tmp/all-baselines-512-20261128/cases --task xor --mode pqi --anchor-multiplier 0.75 --output .tmp/candidate-234-ranking/anchor-0.75/pqi/512
python -m studies.feature_ranking.verify_candidate_followups --runs .tmp/candidate-234-ranking --cases-128 .tmp/ranking-taylor-fisher/reproduction-128-v2 --cases-512 .tmp/all-baselines-512-20261128/cases --penalty-sweep .tmp/ranking-penalty-sweep --output docs/ranking-dashboard/candidate-followups
python -m studies.feature_ranking.update_ranking_dashboard
```

全量复跑时，原始种子 0 的 gate 输出目录依次使用 `<mode>/<维数>` 和 `warm-start/<mode>/<维数>`，在两任务都运行所有 6 折。新增种子按 `replication/<数据种子>/<mode>` 输出，输入用 `replication-cases/<数据种子>`。L1 倍率 1 的初测写到 `l1/<维数>`，其他强度写到 `anchor-<倍率>/<mode>/<维数>`。其余单折探测的倍率可从 [汇总数据](summary.json) 的 `anchor_scout` 表读取，较低档和最强两档只跑第 0 折。旧试验按对应的配置与源码哈希核对，不把不同设置续写进同一检查点目录。

共核对候选二的 240 个旧检查点、候选二和三的 264 个新 gate 模型、候选四的 144 个完整配对模型，另保留初测和取范围的记录。逐折核验标准化、训练行 ID、真实支持、检查点哈希、排名及约束。四任务和两任务的结果分开保留。实验范围为合成数据的特征排名。
