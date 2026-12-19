# 512 维 Ring 排名复核与 LassoFlexNet 对照

**排名口径更正**。本页 ADMM 数值采用训练后额外做软阈值的读出。完整排序直接按 $A_j|g_j|$，同模型的原始列已复算，Ring 确认集为 43.33%。平方与交叉的完整排名待用相同训练配方重新生成。两个 LassoNet 基线各用自身的分数。

在 30 个确认折的软阈值读出中，原始列与中心化平方共用一个 gate 的 ADMM 找齐了所有真特征。共享权重交叉组的 Recall@2 从原始列的 43.33% 降到 13.33%。同折使用原始列的本地 LassoFlexNet 得到 18.33%，LassoNet auto 得到 0.00%。

## 同折排序结果

512 维 Ring 共用种子 1–10，每个种子六折。每折给 512 个原始特征各输出一个分数。Recall@2 用前二名中恢复的真特征数除以两个真特征。同分沿用折内输入顺序，零分跳过。

| 方法 | 开发种子 1–5 | 确认种子 6–10 |
| --- | ---: | ---: |
| ADMM 原始列 | 50.00% | 43.33% |
| ADMM ＋平方 | 100.00% | 100.00% |
| ADMM ＋交叉 | 10.00% | 13.33% |
| LassoNet auto | 0.00% | 0.00% |
| LassoFlexNet | 36.67% | 18.33% |

![512 维 Ring 确认集 Recall@2，圆点表示每个种子六折的均值](<20261129-ring-lassoflexnet-512/confirmation-ranking.png>)

LassoNet 和 LassoFlexNet 接收原始 512 列。平方组和交叉组用各自的输入基底、权重参数化及自动校准值。平方组在这个软阈值读出下优于交叉组。512 维 XOR 的原始列组直接排序在同批确认种子上达到 100%。 [Auto Poly 逐任务结果](<2026-11-29 512维 Auto Poly 排名.md>)

## 排序分数

**ADMM**。每个原始特征 $j$ 有一个 $g_j$。Ring 的平方组中，标准化后的 $x_j$ 和训练折中心化的 $x_j^2$ 共用这个 gate。把第一层中对应两路的权重列拼起来取 L2 范数，得到 $A_j$。原始列组的 $A_j$ 只取线性权重列范数。旧对照在训练结束后从 $A_j|g_j|$ 减去该列的阈值，再把负值截到零。

$$
s_j=\max\left(0,\ A_j|g_j|-\frac{\operatorname{clip}\big(C/(A_j+10^{-8}),\,10^{-8},\,0.5\big)}{\rho}\right).
$$

开发集先冻结档位，每折从自己的校准网格取该档的 $C$。上式的 $A_j$ 和 $\rho$ 取训练终点。训练中的 $Z$ 更新以 $g_j+u_j$ 进入软阈值。现行完整排名直接使用 $A_j|g_j|$。 [列范数与基础分数](<../../../src/deep_regularization/feature_scores.py#L66>) · [训练中的软阈值](<../../../src/deep_regularization/feature_selection.py#L236>) · [旧读出实现](<../../../studies/feature_ranking/ranking_fixed_threshold.py#L19>)

**LassoNet auto**。自动估计正则路径起点，随后按每列首次退出的 $\lambda$ 排名。确认集的 60 个真特征分数都大于零。4 折各有一个真特征进入最高并列组，组内有 30–57 列。沿既定同分规则命中 0 个，均匀随机打破并列的期望 Recall@2 为 0.30%。另有种子 0 的固定起点六折对照，LassoNet 原始列的召回为 0%，加平方后为 100%。本轮同折比较反映各自输入配置下的排名效果，同基底的算法差异还缺多种子配对证据。 [原生路径驱动](<../../../studies/feature_ranking/ranking_lassonet_path.py#L34>) · [旧六折平方对照](<../../ranking-dashboard/ring-polynomial-512/README.md#lassonet-配对协议>)

**LassoFlexNet**。本地数值二分类实现使用分段线性编码和层级约束。每个外层训练折按 80/20 做内部切分，按内部验证的二元交叉熵选择正 $\lambda$ 检查点，原始列 $j$ 的分数为该模型跳连系数的绝对值 $|\beta_j|$。12 档里，第一档为 $10^{-7}$，第二档约为 $3.02\times10^{-4}$。确认集 26/30 折选中第一档，28/30 折的 512 个分数均为正。本轮数值对应这条固定路径。预处理在内部切分前用整个外层训练折估计均值和方差，因此内部验证样本参与了标准化统计。 [本地模型](<../../../src/deep_regularization/lassoflexnet.py>) · [训练与选模](<../../../studies/feature_ranking/ranking_lassoflexnet.py>)

## 运行与复核

原始数据、列置换、外层划分和真值通过 60 个数据哈希逐折配对。LassoFlexNet 沿用 `sequential_feasible` 路径，最多 200 轮稠密预训练、每档最多 100 轮，内部验证连续 20 轮无改善即提前停止。单个低优先级 GPU 训练进程使用 PyTorch 2.11.0 + CUDA 13.0 和一个 PyTorch CPU 线程。重载了全部 60 个检查点，逐折核对分数、所选 $\lambda$ 和层级约束。

[逐折指标 CSV](<20261129-ring-lassoflexnet-512/fold_metrics.csv>) · [LassoFlexNet 每个原始特征分数 NPZ](<20261129-ring-lassoflexnet-512/lassoflexnet_scores.npz>) · [汇总与核验 JSON](<20261129-ring-lassoflexnet-512/summary.json>) · [图表 SVG](<20261129-ring-lassoflexnet-512/confirmation-ranking.svg>)

本地运行目录为 `.tmp/ranking-ring-flex-20261129-210340/`，含启动和接续日志、按种子保存的训练曲线与检查点、数据哈希及复核输出。`fold_metrics.csv` 的 `strength` 对三组 ADMM 为训练 $C$，对 LassoNet 为路径起点，对 LassoFlexNet 为所选的 $\lambda$。NPZ 的 `scores` 是 60 折 × 512 个原始列，`input_permutation` 保留同分排序使用的输入顺序。

~~~powershell
$run = '.tmp/ranking-ring-flex-20261129-210340'
$reference = '.tmp/ranking-calibration-full-20261129-051411'
$record = 'docs/研究记录 Research Record'
$env:PYTHONPATH = (Get-Location).Path
python "$run/run_paired_ring.py" --output $run --reference $reference --device cuda
python "$run/review_paired_ring.py" --run $run --prior "$record/20261129-poly-auto-512" --assets "$record/20261129-ring-lassoflexnet-512"
~~~
