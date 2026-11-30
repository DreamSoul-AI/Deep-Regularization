# A/D direct-column bridge v2 预注册合同

日期：2026-08-19

版本：v2 frozen

冻结日期：2026-08-19

状态：protocol frozen / formal v2 completed 2026-08-19 / no rerun or tuning authorized

## 1. 唯一研究问题

本实验只回答：在 predictor class、静态 supervised-plus-RatioNorm 目标、初始有效矩阵、数据、全局 $C$、$\rho$、优化器和训练预算都匹配时，Scheme A 的显式幅值因子化是否比无 gate 的直接 column-group Scheme D 产生更好的 fixed-budget feature recovery？

| 名称 | 模型 | 稀疏坐标与分裂 | 最终 readout |
|---|---|---|---|
| A | `GatedExplicitScaleMLP` | $g=a\odot s$，scalar one-copy $g=z$ | `TopK(|g|)` |
| D | `DirectColumnNormMLP` | 直接 $Q$，matrix one-copy $Q=Z$ | `TopK(column_norm(Q))` |

这里 D 没有 trainable gate、dummy gate 或 compatibility gate。D 不是 frozen v1 中的 B，也不是复用 A checkpoint 的 C。A/B/C v1 的协议、runner 和已完成结果保持冻结，不加入 D、不重新调参、不覆盖任何产物。

理论依据固定为 [Scheme D direct-column theory](../analysis/SCHEME_D_DIRECT_COLUMN_THEORY_20260819.md)。A 与 D 的静态目标精确等价；本实验检验的是有限预算优化参数化，不检验模型容量或不同稀疏正则器。

## 2. 正式运行前置门

正式运行必须同时满足：

1. `python -m pytest tests -q` 全部通过；
2. runner 的 `--validate-only` 和临时目录 `--smoke` 通过；
3. 本合同、runner、D 核心实现和相关 A 核心实现来自可追溯 source commit，相关工作树干净；
4. `docs/EXPERIMENT_MANIFEST.md` 保留独立 pending row；
5. 用户在看到冻结后的 exact command、测试结果和 source commit 后，另行明确批准一次 v2 formal run。

任一条件不满足，只允许不计入证据的 smoke test。当前“增加 D”授权包括理论、实现、测试和预注册冻结，不自动等于第 5 条的正式数据运行授权。

## 3. 数据、外层评估和无泄漏标准化

为了只改变 A/D 参数化，沿用 frozen v1 的 raw-input bridge setting：

| 项目 | 冻结值 |
|---|---|
| 数据集 | `xor`, `ring` |
| 每个数据集样本数 | `1000` |
| 原始特征数 | `128` |
| polynomial expansion | 关闭 |
| 真正相关特征 | `{0,1}` |
| 选择预算 | `k=2` |
| master seed | `20260819` |
| dataset offset | XOR `0`；Ring `100000` |
| 外层划分 | `StratifiedKFold(6, shuffle=True)` |
| split seed | `master_seed + dataset_offset + 101` |

共 12 个 paired outer units。所有 scaler 只在当前 train partition 上估计：inner calibration 用 inner-train statistics；final refit 用整个 outer-train statistics；outer-test 在模型和 $C$ 冻结以前不可访问。保存 split-index hash 与 scaler-statistics hash。

## 4. 唯一调参轴与共同 C

固定 $\rho=50$，候选全局标量为

```text
C_grid = [0.05, 0.20, 0.80, 3.20, 12.80]
```

每个 outer-train 内建立一次确定性 80/20 stratified inner split：

```text
inner_split_seed = master_seed + dataset_offset + 2003 × (fold_index + 1)
```

每个 $C$ 都从同一个 matched A/D initialization 重新训练，禁止 warm-start。A 与 D 分别按主 readout 保留最多两个非零特征，然后在未重训的独立模型副本中：A 把未选 effective path 对应的 raw gate 置零；D 把未选第一层列置零。共同 $C$ 按下列预定顺序选择：

```text
primary     = (masked_BCE_A + masked_BCE_D) / 2       越小越好
tie break 1 = (full_BCE_A   + full_BCE_D)   / 2       越小越好
tie break 2 = mean final normalized primal residual    越小越好
tie break 3 = C                                         越小越好
```

浮点 tie 为绝对差不超过 `1e-12`。ground truth、recovery、outer-test labels 和 test metrics 不进入 calibration。一个 $C$ 只要 A/D 任一失败，就整对排除；五个 $C$ 都无效则该 fold failure。

## 5. matched initialization 与随机性合同

seed 规则沿用 v1：

```text
calibration_seed = master_seed + dataset_offset + 1009 × (fold_index + 1)
refit_seed       = calibration_seed + 50000
bootstrap_seed   = 20260820
```

先构造 canonical Scheme A，再令 D 复制 A 的实际第一层矩阵

```text
Q_A[:,j] = s_j · W_raw[:,j]
Q_D      = Q_A
```

同时复制第一层 bias 和全部 downstream parameters。每个 calibration/refit 开始前必须检查：

- D 的 named parameters 和 attributes 中不存在 gate；
- `Q_D` 与 `Q_A` 最大绝对差不超过 `1e-7`；
- A 与 D 的 initial logits 最大绝对差不超过 `1e-6`；
- D column norms 与 A 的 `|g|` 最大绝对差不超过 `1e-6`；
- bias 与 downstream state hash 相同。

任一检查失败，正式运行立即停止。训练 A 与训练 D 以前分别重置 Python、NumPy、PyTorch RNG 到同一个 seed，使 DataLoader minibatch order 匹配。CPU、PyTorch float32、单 thread 和 deterministic algorithms 固定。

## 6. 冻结训练配置

| 项目 | 冻结值 |
|---|---|
| hidden width | `32` |
| hidden layers | `2` |
| activation | `mish` |
| layer norm / noise / hidden dropout / feature dropout | 全部关闭 |
| optimizer | Adam |
| learning rate | `0.005` |
| weight decay | `0` |
| batch size | `64` |
| supervised warmup | `20` epochs |
| ADMM-style epochs | `100` |
| total epochs | `120` |
| neural steps per ADMM epoch | one minibatch pass |
| $C$ | inner calibration 选出的共同标量 |
| $\rho$ | `50`，固定；adaptive rho 关闭 |
| RatioNorm block | certified canonical exact block prox |
| phase / pruning / z-writeback / reweight / early stopping | 全部关闭 |

A 使用现有 `_train_input_group(..., ratio_norm_update="canonical_signed", uniform_penalty=True, weight_decay=0)`。D 使用 `train_direct_column_group`。两者都保存完整 relative primal/dual trajectory 和 canonical certification diagnostics。

## 7. final refit、readout 与评估

选出共同 $C$ 后，A/D 从新的 matched refit initialization 在完整 outer-train 上重新训练。主 readout 固定为：

```text
A_scores[j] = |g_j| = |a_j · s_j|
D_scores[j] = ‖Q[:,j]‖₂
```

统一使用 `deterministic_topk`：分数降序、原始索引升序打破并列、不用零分数补足预算。`degenerate_all_zero` 与 `insufficient_nonzero` 是有效观察，不允许重跑。

每个 variant/dataset/fold 保存：

```text
recovered_count = |selected ∩ {0,1}|
recall_at_2      = recovered_count / 2
exact_recovery   = 1[selected 恰为 {0,1}]
selected_count   = |selected|
```

同时报告 masked 与 full outer-test BCE/AUROC/AUPRC，但 primary conclusion 只由 recovery 决定。还要保存 A 的 $a,s,g,z,u$，D 的 $Q,Z,U$ 与 column norms、support thresholds、RatioNorm、canonical branch/candidate/tie/KKT diagnostics、relative residuals、runtime、checkpoint hash、source provenance。

## 8. 唯一 confirmatory comparison 与结论规则

唯一 comparison 是 paired `A − D`。分别报告 XOR、Ring 的六折 mean difference、两任务等权 macro difference、recovered-coordinate 总差、exact-recovery count difference，以及 dataset-stratified 10,000 次 paired bootstrap descriptive interval。重叠 folds 不满足独立性，所以不报告独立样本 p-value。

预定结论规则沿用 v1 的实际坐标计数阈值：

```text
clear advantage for A over D:
  Δ = macro_recall_at_2(A) − macro_recall_at_2(D) ≥ 2/24 = 0.0833，
  且 XOR、Ring 的 task-level Δ 都 ≥ 0，至少一个严格 > 0。

clear disadvantage for A versus D:
  Δ ≤ −2/24 = −0.0833，
  且 XOR、Ring 的 task-level Δ 都 ≤ 0，至少一个严格 < 0。

mixed / inconclusive:
  其他所有情况，包括两个任务方向相反。
```

解释边界：

- A 胜 D：只支持 factorized scalar-split 在本固定 protocol 下具有更好的优化偏置；
- 持平：没有证据说明 gate 对 recovery 必需；D 是同目标的更简洁实现；
- D 胜 A：必须如实报告 direct structured-pruning control 更好；
- 三种情况都不支持一般数据集优越性、OBD/OBS 等价、因果恢复或论文主表 claim。

这是在完成 A/B/C v1 并看到其结果后新建的 v2 hypothesis。不得把 A/D v2 与 v1 的 A/B 差异拼接成一个事前 confirmatory family，也不得借 v1 选择 D 的超参数。

## 9. 失败、重试和不可修改项

NaN/Inf、canonical certification failure、matched-initialization mismatch、缺 provenance/schema 或 checkpoint/hash 无法验证均为 training failure。只允许因断电或进程中断等基础设施故障用完全相同 config/seed 重试，并保留两次 attempt。低 recovery、all-zero、support 不足、dead columns 或不喜欢 partial result 都不允许重试。

正式运行开始后必须完成预定 12 folds，不得修改 grid、epoch、seed、readout、dataset 或结论阈值。若发现合同缺陷，当前运行标为 `diagnostic-invalidated`，另建 v3 ID/prefix，禁止覆盖 v2。

## 10. 独立 runner 与产物边界

独立 runner 固定为：

```text
experiments/ablation/run_scheme_ad_direct_column_bridge_v2.py
```

预定正式命令为：

```powershell
python experiments/ablation/run_scheme_ad_direct_column_bridge_v2.py `
  --formal-run `
  --datasets xor ring `
  --n-samples 1000 `
  --n-features 128 `
  --folds 6 `
  --seed 20260819 `
  --c-grid 0.05,0.20,0.80,3.20,12.80 `
  --rho 50 `
  --warmup-epochs 20 `
  --admm-epochs 100 `
  --batch-size 64 `
  --lr 0.005 `
  --device cpu `
  --tag scheme_ad_direct_column_bridge_v2
```

此命令在 source commit、全部测试、manifest pending row 和新的正式授权齐备前必须 fail closed。`--validate-only` 只验证冻结参数；`--smoke` 自动切换为极小规模单 fold、标为 `non_evidence_smoke`，且必须写到仓库 `results/` 之外的显式临时目录。

正式产物前缀独立于 v1：

```text
results/ablation/scheme_ad_direct_column_bridge_v2_<timestamp>.json
results/ablation/scheme_ad_direct_column_bridge_v2_<timestamp>.jsonl
results/ablation/scheme_ad_direct_column_bridge_v2_<timestamp>.config.json
results/ablation/scheme_ad_direct_column_bridge_v2_<timestamp>.log
results/ablation/checkpoints/scheme_ad_direct_column_bridge_v2_<timestamp>/
```

产物永不覆盖；summary 必须从 JSONL 机器聚合，不能手填。本文档现已冻结；任何方法、超参数、readout、结论规则或 schema 的实质变更都必须升为 v3，不能回写 v2。

## 11. 正式执行记录

用户明确批准后，正式 run 在 source commit
`faa84a0d56136fb157a810deb1bd1db521a83afe` 上执行。配置 provenance 记录
`relevant_paths_dirty=false`。成功产物前缀为：

```text
scheme_ad_direct_column_bridge_v2_20260819_204541_472237
```

机器审计结果：

- 60/60 calibration pairs 成功，24/24 final A/D rows 成功，0 training failure；
- 12 个 outer folds 和 24 个 checkpoints 齐全；
- 84 份持久化 matched-initialization records 中，`Q` 与 column norms 的最大差均为 0，initial logits 最大差为 `1.64e-7`，D 始终无 gate；
- 1200 个 A canonical prox records 与 1200 个 D group-prox records 全部 certified；
- 共同 C 的 outer-fold 分布为：`0.05` 四折、`0.8` 一折、`3.2` 七折；没有 fold 使用 `0.2` 或 `12.8`。

冻结 primary 结果为：

```text
                 XOR recall@2    Ring recall@2    macro recall@2
A                    1.0000           0.0833            0.5417
D                    0.9167           0.0833            0.5000
A − D                0.0833           0.0000            0.0417
```

A 比 D 多恢复 1 个 relevant coordinate（13/24 对 12/24），exact recovery 为
6 对 5，descriptive paired-bootstrap interval 为 `[0,0.125]`。由于 macro 差值
`1/24=0.0417` 没有达到预注册阈值 `2/24=0.0833`，正式结论固定为
`mixed / inconclusive`，不得写成 gate factorization 已被证明优于 direct
structured pruning。Ring 上两者都只恢复 12 次 relevant-coordinate opportunities
中的 1 次，必须保留为主要限制。

数值上，最后 primal-relative residual 的均值为 A `1.39e-6`、D `1.44e-6`，但
dual-relative residual 均值仍为 A `0.5325`、D `0.3046`。因此结果只回答冻结的
fixed-budget comparison，不得声称两个非凸训练器已经收敛。

第一次外层命令的 10 秒等待超时没有杀死原始 Python child；原始 run 实际持续并
成功完成。误以为它已中断后启动的相同配置 duplicate 随后被发现并终止。该 duplicate
前缀 `scheme_ad_direct_column_bridge_v2_20260819_204608_841672` 停在 14 个
calibration successes 和 4 个 final rows，没有进入成功 summary 的机器聚合；其原始
config/JSONL/log/checkpoints 保留为 infrastructure provenance，不得作为第二次结果使用。
