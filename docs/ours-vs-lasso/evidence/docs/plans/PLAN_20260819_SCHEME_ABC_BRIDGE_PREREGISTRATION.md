# A/B/C bridge experiment 预注册合同

日期：2026-08-19  
版本：v1 frozen  
冻结日期：2026-08-19  
状态：protocol frozen / formal v1 completed 2026-08-19 / no rerun or tuning authorized

## 1. 这次实验只回答什么

第一轮 bridge 只回答两个问题：

1. 在完全相同的数据、初始化、训练预算和 effective-gate 目标下，动态
   factorization A 与 unit-gate B 的训练动力学是否产生不同的特征恢复结果？
2. 对 A 的同一个最终 checkpoint，按 effective gate `|g|` 与按 raw factor
   `|s|` 读出时，选择结果会有多大差异？

实验对象固定为：

| 名称 | 训练模型 | ADMM / RatioNorm 坐标 | 最终 readout |
|---|---|---|---|
| A | `GatedExplicitScaleMLP` | `g=a⊙s` | `TopK₂(|g|)` |
| B | `GatedUnitGateMLP` | `g`，且 `a=1` | `TopK₂(|g|)` |
| C | 不训练新模型，复用 A checkpoint | 与 A 完全相同 | `TopK₂(|s|)` |

C 只检验 gauge-sensitive raw readout。即使 C 在本次数据上数值更高，也不能因此
改写成可识别的 functional pruning 方法。

本次不回答：degree-2 expansion、医学影像、OBD-coordinate training、strict
two-copy、旧 score-weighted solver、phase pruning、因果恢复或论文主表性能。

## 2. 冻结前提

合同依据以下已完成材料：

- [Scheme A 连续数学推导](../analysis/SCHEME_A_FUNCTIONAL_RATIONORM_THEORY_20260816.md)
- [Scheme A 技术附录](../analysis/SCHEME_A_TECHNICAL_APPENDIX_20260817.md)
- [当前 theory-first plan](PLAN_20260816_SCHEME_A_THEORY_FIRST.md)
- `tests/test_canonical_ratio_prox.py`
- `tests/test_effective_gate_contract.py`

正式运行前必须满足：

1. `python -m pytest tests -q` 全部通过；
2. runner 与本合同经过代码审查；
3. 运行代码来自一个可追溯 commit；若工作树不干净，必须额外保存完整 patch、
   `git status --short` 和 SHA-256，不能只记录 commit hash；
4. 在 `docs/EXPERIMENT_MANIFEST.md` 中保留本实验的 pending row；
5. v1 合同已获用户批准并冻结；runner 完成后仍须通过代码审查，并获得明确的正式
   run 授权，才允许执行 12-fold 数据集实验。

任何一项不满足，都只能做不计入结果的接口 smoke test。

## 3. 数据和外层评估单位

数据生成固定调用 `src.data.generate_dataset`，只使用返回的原始 `X` 和 `y`，
不使用 `X_tilde`。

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
| dataset seed | `master_seed + dataset_offset` |
| 外层划分 | `StratifiedKFold(6, shuffle=True)` |
| 外层 split seed | `master_seed + dataset_offset + 101` |

因此共有 12 个配对外层评估单位：2 个数据集 × 6 个 fold。所有 A/B/C 比较都在
同一 dataset-fold 内配对。外层 test 标签在模型、`C` 和任何停止规则确定前不得
用于选择。

### 无泄漏标准化

现有旧 runner 在完整数据上先 fit scaler 的行为不用于本实验。本实验必须：

1. calibration 时只在 inner-train 上估计每列 mean/std；
2. 用该统计量变换 inner-validation；
3. final refit 时重新只在完整 outer-train 上估计 mean/std；
4. 用 outer-train 统计量变换 outer-test；
5. 保存每个 fold 的 split-index hash 和 scaler-statistics hash。

标准化使用仓库 `_Scaler` 的规则：总体标准差加 `1e-8`，输出转为 `float32`。

## 4. 内层 calibration：只选择共同的 C

每个 outer-train 内创建一次确定性
`StratifiedShuffleSplit(n_splits=1, test_size=0.20)`：

```text
inner_split_seed = master_seed + dataset_offset + 2003 × (fold_index + 1)
```

固定 `ρ=50`。这是仓库对 `64 ≤ p < 256` 的既有 dimension-scaled default；本轮
不把 `ρ` 变成第二条调参轴。候选全局标量 `C` 固定为：

```text
C_grid = [0.05, 0.20, 0.80, 3.20, 12.80]
```

这是预先冻结的 4 倍对数间隔，用于覆盖弱到强的 concentration pressure。不得因
partial result 稠密、全零或 Ring 表现差而扩展、缩窄或重排该 grid。

### calibration 训练

对每个 `C`：

1. 从同一个 fold/config seed 分别构造 A 和 B；
2. A/B 使用相同 inner-train minibatch 顺序和完全相同训练预算；
3. 分别按 primary effective readout 得到最多 2 个非零特征；
4. 临时把其余 gate coordinate 置零，不重训练，计算 inner-validation 的
   `BCEWithLogitsLoss`；
5. 还原原 checkpoint，保证 masked evaluation 不改变后续产物。

共同的 `C` 由下面的预先固定顺序选择：

```text
primary score  = (masked_BCE_A + masked_BCE_B) / 2       越小越好
tie break 1    = (full_BCE_A   + full_BCE_B)   / 2       越小越好
tie break 2    = mean normalized primal residual          越小越好
tie break 3    = C                                         越小越好
```

浮点 tie 的定义为绝对差不超过 `1e-12`。variant C 不参与 calibration；真实支持
`{0,1}`、recovery、best-k、test AUC 和 test label 都不允许进入该函数。

normalized primal residual 固定定义为：

```text
                     ‖g_t - z_t‖₂
primal_rel_t = ───────────────────────────
                max(1, ‖g_t‖₂, ‖z_t‖₂)
```

calibration tie break 2 使用最后一个 ADMM epoch 的 `primal_rel_t`，再对 A/B 取均值。

若某个 `C` 的 A 或 B 任一训练发生数值失败，该 `C` 对当前 fold 整对无效，不能只
保留成功的一方。若五个 `C` 全部无效，该 outer fold 记为 training failure。

## 5. A/B matched initialization 与随机性合同

seed 规则固定为：

```text
calibration_seed = master_seed + dataset_offset + 1009 × (fold_index + 1)
refit_seed       = calibration_seed + 50000
bootstrap_seed   = 20260820
```

每次构造 A、构造 B、训练 A、训练 B 前都重置 Python、NumPy 和 PyTorch RNG，
确保相同初始化随机流和 DataLoader shuffle 顺序。不同 `C` 也从同一
calibration initialization 重新开始，不得 warm-start。

正式 runner 固定使用 CPU、PyTorch `float32`、`torch.set_num_threads(1)` 和
`torch.use_deterministic_algorithms(True)`。
初始化后必须在同一小批输入上检查：

- A 的 `a` 全部等于 1，容差 `1e-6`；
- A/B initial effective gate 最大绝对差不超过 `1e-6`；
- A/B initial logits 最大绝对差不超过 `1e-6`；
- 除第一层 raw-column magnitude 外，其余同名参数 hash 相同；A/B 第一层单位方向
  hash 相同。raw magnitude 正是 A/B 参数化差异的一部分，不要求相同。

任一检查失败立即终止正式运行，不能继续把结果解释为 parameterization comparison。

## 6. 冻结训练配置

| 项目 | 冻结值 |
|---|---|
| training entry | 直接调用 `_train_input_group`；训练函数不接收 ground truth |
| hidden width | `32` |
| hidden layers | `2` |
| activation | `mish` |
| layer norm | `0` / 关闭 |
| Gaussian noise | `0` |
| hidden dropout | `0` |
| feature dropout | `0` |
| bounded gate | `False` |
| first-layer spectral scale | `none` |
| optimizer | Adam |
| learning rate | `0.005` |
| weight decay | `0` |
| batch size | `64` |
| supervised warmup | `20` epochs |
| canonical ADMM epochs | `100` |
| `_train_input_group(epochs=...)` | `120`，其中后 100 个 epoch 执行 canonical ADMM |
| neural steps per ADMM epoch | `1` minibatch pass |
| neural block | `joint_minibatch` |
| early stopping / scheduler | 关闭 |
| RatioNorm update | `canonical_signed` |
| `C` | inner calibration 选出的共同全局标量 |
| `ρ` | 固定 `50`；`adaptive_rho=False` |
| penalty | `uniform_penalty=True` |
| external score | 禁止 |
| `ratio_norm_dim_scale` | `none` |
| adaptive/dynamic/auto C | 全部关闭 |
| ADMM copies | one-copy `z=g` |
| `min_z_support` / group projection | `0` / `none` |
| phase count | 1 |
| pruning / z-to-g writeback / reweight | 全部关闭 |

训练是固定 20+100 epoch 的有限预算，不使用 outer-test 或 ground truth 早停。结果
只能称为 inexact nonconvex ADMM-style bridge，不声称一般 ADMM 收敛。

## 7. final refit 与三种 readout

选出共同 `C` 后，A 和 B 分别从 matched refit initialization 在完整 outer-train
上重新训练。不能复用 calibration checkpoint。

对 final A checkpoint：

1. 动态重算 `a`、`s` 和 `g=a⊙s`；
2. A 使用 `readout=effective_gate`；
3. C 使用 `readout=raw_gate`；
4. 两次 readout 必须记录同一个 A checkpoint SHA-256；
5. 每种 mask 都从未修改 checkpoint 的独立副本计算，不能顺序累积置零。

B 只使用 effective readout。三者统一调用 `deterministic_topk`：分数降序、原始
索引升序打破并列、零分数不补足预算。

`degenerate_all_zero` 和 `insufficient_nonzero` 是有效观测，不是需要重跑的异常；
选择不足 2 个时只返回实际非零项。

## 8. 预注册结果指标

### 主要指标：特征恢复

每个 variant、dataset、fold 记录：

```text
recovered_count = |selected ∩ {0,1}|
recall_at_2      = recovered_count / 2
exact_recovery   = 1[selected 恰好等于 {0,1}]
selected_count  = |selected|
```

primary summary 是分别对 XOR、Ring 计算六折 mean，再对两个数据集取等权 macro
mean。必须同时报告全部 12 个原始 fold 值、median、standard deviation 和
exact-recovery count；不能只报告最好的 fold 或合并后均值。

### 次要预测指标

对每个 readout 在 outer-test 上记录：

- Top-2 mask 后、不重训练的 BCE、AUROC、AUPRC；
- 未 mask 完整模型的 BCE、AUROC、AUPRC；
- train-test BCE gap。

masked 指标回答“该 readout 返回的子集是否保留预测功能”；完整模型指标只检查
训练是否学到任务，不能替代 feature recovery。

### 机制与数值诊断

至少保存：

- raw `s`、scale `a`、effective `g`、`z` 和 scaled dual 的最终向量或 checkpoint；
- `R(g)`、strict support、`1e-12/1e-8/1e-4/1e-2` support；
- primal/dual residual trajectory、final `C/ρ`、canonical prox branch、candidate
  count、objective ties 和 KKT residual；
- dead-column count：`a_j ≤ 1e-8`；
- A 中 `rankcorr(|s|,|g|)`、A/C Top-2 Jaccard 和是否同集；
- deterministic Top-k status、cutoff、cutoff tie count；
- runtime、package versions、CPU、thread count、commit/diff hash。

其中 residual 的报告口径固定为：

```text
                     ‖g_t - z_t‖₂
primal_rel_t = ───────────────────────────
                max(1, ‖g_t‖₂, ‖z_t‖₂)

                         ρ ‖z_t - z_(t-1)‖₂
dual_rel_t   = ─────────────────────────────────────
                max(1, ρ ‖u_t‖₂, ρ ‖u_(t-1)‖₂)
```

## 9. 比较与结论规则

配对比较固定为 A−B、A−C 和 B−C。A−B 隔离 parameterization，A−C 隔离同一
checkpoint 的 readout；B−C 同时改变训练参数化和 readout，只能作描述性比较。
每个比较报告：

- XOR、Ring 各自的 mean paired difference；
- 两任务等权 macro paired difference；
- recovered-coordinate 总差、exact-recovery count 差；
- 使用 `bootstrap_seed=20260820`、在每个数据集内部对六折分层重采样 10,000 次的
  paired bootstrap interval。

六折训练集彼此重叠，因此 bootstrap interval 只作描述性稳定性展示。本 bridge
不报告独立样本假设下的 p-value，也不声称论文级显著性。

为了避免看到小波动后强行宣布 winner，feature-selection 的结论词固定为：

```text
clear advantage for X over Y:
  Δ = macro_recall_at_2(X) - macro_recall_at_2(Y) ≥ 2/24 = 0.0833，
  且 XOR、Ring 的 task-level Δ 都不小于 0，其中至少一个严格大于 0。

clear disadvantage for X versus Y:
  Δ ≤ -2/24 = -0.0833，
  且 XOR、Ring 的 task-level Δ 都不大于 0，其中至少一个严格小于 0。

mixed / inconclusive:
  不满足上述规则，包括两个数据集方向相反。
```

主要 recovery 结论不能被较高的完整模型 AUC 推翻。若 recovery 持平，再按
exact-recovery count、masked BCE、masked AUROC 的顺序描述，不据此修改 primary
结论。

若 C 获得 clear numerical advantage，只能写成“本 checkpoint 上 raw ranking
更高”，同时保留其 gauge non-identifiability；不得把 C 升格为主方法。

## 10. 失败、重试和停止规则

### 单次 config/fold failure

以下情况记为 training failure：

- loss、参数、gate、ADMM state 出现 NaN/Inf；
- canonical prox fail-closed certification 报错；
- A/B 初始化一致性检查失败；
- checkpoint/hash/readout 对应无法验证；
- 输出 schema 缺字段或 split/scaler provenance 缺失。

calibration 中的单个 `C` failure 按第 4 节整对排除，只要仍有至少一个 A/B 均成功
的 `C` 就可继续。final refit 的 A 或 B 任一 failure 都使该 outer fold failure。

只有进程中断、断电等基础设施故障允许用完全相同 command/config/seed 重试，并在
JSONL 保留两次 attempt。不得因 all-zero、支持不足、低 AUC、低 recovery、dead
column 或不喜欢 partial result 而重跑。

### 实验级停止

- 任一 fold 的五个 `C` 全部无效：该 fold failure；
- 任一 final outer fold failure：v1 标记 implementation failure，不生成 A/B/C
  winner，因为预注册的 24 个 relevant-coordinate opportunities 已不完整；
- 正式运行一旦开始，必须完成预定 12 个 folds；不得依据中间结果修改 grid、epoch、
  seed、readout 或数据集；
- 若合同缺陷必须修改，当前 run 冻结为 `diagnostic-invalidated`，新建 v2 合同、
  manifest ID 和结果前缀，不覆盖 v1。

## 11. 产物和 provenance schema

冻结合同的 runner 已实现为：

```text
experiments/ablation/run_scheme_abc_bridge.py
```

正式命令已固定为（`--formal-run` 是防止误启动的显式安全闸门）：

```powershell
python experiments/ablation/run_scheme_abc_bridge.py `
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
  --tag scheme_abc_bridge_preregistered_v1
```

只检查冻结参数而不训练可使用 `--validate-only`。`--smoke` 会自动切换为极小规模、
只运行一个 fold，并把产物标成 `non_evidence_smoke`；它必须显式指定仓库
`results/` 之外的临时输出目录，不能进入 manifest 的正式结果栏或支持任何方法结论。
正式模式还会拒绝未提交的相关源码，避免无法复现的 dirty implementation 产生证据
文件。

正式 runner 必须先打印并保存 normalized config，再训练。产物固定为：

```text
results/ablation/scheme_abc_bridge_preregistered_v1_<timestamp>.json
results/ablation/scheme_abc_bridge_preregistered_v1_<timestamp>.jsonl
results/ablation/scheme_abc_bridge_preregistered_v1_<timestamp>.config.json
results/ablation/scheme_abc_bridge_preregistered_v1_<timestamp>.log
results/ablation/checkpoints/scheme_abc_bridge_preregistered_v1_<timestamp>/
```

JSONL 至少逐条记录 calibration config、final fold/variant、失败 attempt 和 checkpoint
hash；summary JSON 必须由 JSONL 机械聚合，不能手工填数。A/C row 引用同一个 A
checkpoint hash。文件不得覆盖；每次执行使用新 timestamp。

## 12. 解释边界与合同冻结

这是一轮 formula-to-code bridge，不是主表实验。即使全部成功，最多支持：

- A 与 B 在这套固定 raw-input protocol 下的 parameterization-dynamics 差异；
- A checkpoint 上 effective 与 raw readout 的经验敏感性；
- canonical prox、effective coordinate 和 deterministic Top-k 能否共同完成端到端运行。

它不能支持一般数据集优越性、OBS/OBD 等价、因果恢复或 degree-2 方法结论。
尤其要保留这些外部有效性限制：只有一个 dataset-generation seed、两个合成任务、
六个相互重叠的 outer folds、一个固定 `ρ` 和一个预设 `C` grid；因此本轮不能替代
独立数据种子、更多任务或真实数据上的后续验证。

v1 已于 2026-08-19 获用户批准并冻结。此后只允许补充不改变决策自由度的拼写、
路径、实现映射和 schema 澄清；任何会改变数据、seed、grid、训练预算、选择规则、
主要指标或 winner rule 的修改都必须新建版本。

### 冻结后的执行记录

正式 v1 在 source commit `70db8dca` 上完成，结果前缀为
`scheme_abc_bridge_preregistered_v1_20260819_182816_450552`。完整性审计为 60/60
calibration pairs、12/12 calibration decisions、36/36 final rows、0 failures；A/C
在全部 12 个 dataset-fold 上引用同一 checkpoint SHA-256。结果解释与精确文件路径
以 `docs/EXPERIMENT_MANIFEST.md` 为准。此记录不改变上述预注册规则。
