# 有效 gate 的全局 $C$ 路径与路径读出：冻结预注册 v3

状态：**协议已于 2026-08-24 冻结；正式 12-fold 运行已获用户批准并成功完成；结果解释见独立审计。**

本合同只回答两个问题：逐阶段增加同一个全局 $C$ 是否比从一开始使用固定终值更有利于支持形成；在完全相同的递增路径下，聚合固定 checkpoint 的 gate 是否比只读最后 checkpoint 更可靠。

会议证据边界：2026-08-21 会议在 00:41:19–00:45:25 明确提出 warm-up 后增加 $C$ 并沿路径读 ranking，但没有给出 schedule、稳定区间或聚合公式。本文件把它转成冻结、可证伪的 diagnostic protocol，不把会议建议升级成已验证结论。证据见 `../meeting-notes/20260821_deep_regularization_transcript.md`。

它不研究逐坐标 $C_j$，不让 Taylor、Wanda 或 momentum score 控制正则化，不加入 feature expansion，也不修改已经冻结的 A/B/C v1 或 A/D v2。

## 1. 共同数学对象

模型使用原始输入和有效 gate

$$
g=a\odot s.
$$

优化目标为

$$
J_C(\theta,g)
=L_{\mathrm{train}}(\theta,g)
+C\overline R(g),
\qquad
\overline R(g)
=\frac{\lVert g\rVert_1}{\lVert g\rVert_2}
\quad(g\ne0).
$$

ADMM-style 分裂始终是

$$
g=z.
$$

预测、正则、约束和 checkpoint 状态都使用同一个有效坐标 $g$。Top-$k$ tie-breaking 沿用当前已经测试的确定性非零规则。

## 2. 唯一三个实验臂

### 2.1 固定终值臂 F

先进行 20 epochs 的 $C=0$ warm-up，再进行 100 epochs ADMM-style 训练。后 100 epochs 始终使用同一个终值 $E$：

$$
C_t=E.
$$

最终按 $|g^{(5)}_j|$ 选择 Top-$k$。这里 $g^{(5)}$ 表示训练终点，数字 5 只为与五阶段路径对齐。

### 2.2 递增路径、最终读出臂 P-final

先进行相同的 20 epochs $C=0$ warm-up，再把 100 epochs 均分成五个 20-epoch 阶段。候选相对路径为

$$
\left[
\frac{E}{256},
\frac{E}{64},
\frac{E}{16},
\frac{E}{4},
E
\right].
$$

最终仍按 $|g^{(5)}_j|$ 选择 Top-$k$。因此 F 与 P-final 的唯一目标差异是训练过程中 $C$ 的路径；总 epoch 数、warm-up、最终 $C=E$ 和读出都相同。

### 2.3 递增路径、路径读出臂 P-path

训练轨迹与 P-final 完全相同，不额外训练。在五个阶段终点记录 $g^{(m)}$，并先做每个 checkpoint 内的尺度归一化：

$$
p_j^{(m)}
=\frac{|g_j^{(m)}|}
{\sum_{\ell=1}^{p}|g_\ell^{(m)}|+\varepsilon}.
$$

主路径 score 是五个固定 checkpoint 的等权平均：

$$
\bar p_j
=\frac15\sum_{m=1}^{5}p_j^{(m)}.
$$

固定 $\varepsilon=10^{-12}$。P-path 按 $\bar p_j$ 选择 Top-$k$。候选集合只排除五个 checkpoint 中始终精确为零的坐标；tie 按当前确定性索引规则处理。

采用固定的五个阶段终点，而不是先看结果再选择“稳定窗口”，是为了避免路径读出本身引入新的调参自由度。Jaccard 稳定性只作为诊断，不参与主选择。

## 3. 主比较分别回答什么

F 对 P-final 回答 schedule 问题：在相同预算、相同最终 $C$、相同最终读出下，逐步增加 $C$ 是否改变支持恢复。

P-final 对 P-path 回答 readout 问题：在完全相同的训练轨迹下，使用历史 checkpoint 是否优于只看最后时刻。

F 对 P-path 不是单因素比较，因此只能作为总体候选效果，不用于解释机制。

## 4. 数据和预算

正式协议候选沿用最小 raw-feature bridge：

| 项目 | 固定值 |
|---|---|
| 任务 | XOR、Ring |
| 样本数 | 每任务 $n=1000$ |
| 原始维度 | $p=128$ |
| 真支持数 / 读出数 | $k=2$ |
| folds | 每任务 6，共 12 |
| feature expansion | 禁用 |
| dropout / weight decay / spectral scaling | 禁用 |
| phase pruning | 禁用 |
| $\rho$ | 50 |
| warm-up | 20 epochs，$C=0$ |
| ADMM-style budget | 100 epochs |
| 设备 | CPU deterministic |
| protocol seed | 20260824 |

模型结构、初始化分布、优化器、batch/full-batch 规则和数据划分必须与当前 canonical raw bridge 一致。新 family 使用新的、事先列出的 seed，不复用旧结果挑 seed。

## 5. 终值 $E$ 的候选集合与选择边界

冻结终值集合沿用历史 bridge 的数量级：

$$
E\in\{0.05,0.20,0.80,3.20,12.80\}.
$$

不能用真实支持 recall、测试集、Ring/XOR 的已知特征索引或最终 test AUC 选择 $E$。所有臂必须使用同一个 $E$，否则 schedule 与 endpoint 会混杂。

冻结规则是：在每个 outer fold 的训练部分，以固定 seed 做 stratified 80/20 inner split。对每个 $E$，分别训练两个且仅两个不同轨迹 F 与 P，并计算两者最终 full-network inner-validation supervised BCE 的平均值。选择平均 BCE 最小的共同 $E$；差值不超过 $10^{-12}$ 时选择较小 $E$。P-final 与 P-path 共享同一条 P 轨迹，只计权一次。

该选择不能使用真实支持、test fold、最终 test AUC 或 P-path readout。正式运行后不能更换 endpoint 规则。

## 6. 读出后的预测评估

主机制指标是原始支持 recall@$2$，因为它直接回答 gate ranking 是否找到两个真实特征。

P-path 可能选中终点时已经为零的特征，不能直接用终点网络 masking 来公平评价其预测能力。冻结方案是：三个臂都只输出原始特征索引，然后在相同 outer-training fold 上，用相同 seed 重新训练一个不带 gate、RatioNorm 或 ADMM 的 post-selection predictor，并在 test fold 报告 AUC。这样预测比较只依赖选出的支持，而不依赖原训练终点是否保留该坐标。

post-selection predictor 固定为普通 MLP：输入仅为按原始索引升序排列的选中特征；两个隐藏层、每层宽度 32、Mish；Adam、学习率 0.005、batch size 64、weight decay 0、120 epochs、CPU deterministic、无 early stopping。三个臂使用相同的 fold-specific refit seed。相同支持必须产生相同 refit state hash 和指标。若读出没有非零特征，则使用只含可训练 bias 的退化 predictor；若只有一个特征，则使用同一 MLP 的单输入版本，并披露 selected count。

## 7. 必须记录的状态

每个 ADMM epoch 至少记录：

- 实际全局 $C_t$；
- 有效 gate $g$、辅助变量 $z$ 和 scaled dual $u$；
- $\overline R(g)$ 与训练监督损失；calibration trajectory 还记录 inner-validation supervised loss，outer-final trajectory 不逐 epoch 查看 test fold，并将 validation 字段显式记为未评估；
- primal residual、dual residual及其相对版本；
- 当前 $|g|$ Top-$k$；
- 阶段终点的 $p^{(m)}$ 和最终 $\bar p$。

联合权重 score 不属于本次 v3 的训练变量。若未来以只读诊断加入，必须在固定 full-batch checkpoint 记录：

$$
T_j=|\langle q_j,\nabla_{q_j}L\rangle|,
\qquad
M_j=|\langle w_j,m_j\rangle|.
$$

二者只进入 artifact，不参与训练、$C$、prox 或主读出。

## 8. 指标和报告

主要指标：每任务、每 fold 的 recall@$2$，以及 12 folds 的 macro mean。

次要指标：若共同 refit 获批，则报告 post-selection test AUC；否则不报告跨读出 AUC 优劣。

诊断指标：Top-$2$ Jaccard 路径、gate rank correlation、最终非零数、RatioNorm、相对 primal/dual residual、endpoint 选择、失败/非有限值。

所有 fold 必须完整报告。Ring 弱结果、未收敛、全零或非零不足 $k$ 均保留，不能换 seed 或追加 endpoint 修补。

## 9. 预先声明的解释规则

1. 若 F 与 P-final 都弱，不能用 P-path 的偶然提升宣称 $C$ 路径有效；先报告路径读出是否只是保留早期噪声。
2. 若 P-final 优于 F，可说递增路径在该匹配协议下有利，不能推出任意动态 $C$ 控制器都有效。
3. 若 P-path 优于 P-final，只能说明固定 checkpoint 聚合改善 ranking；不能说训练终点本身更稀疏或 ADMM 收敛更好。
4. 若 residual 仍明显非零，结果只能作为固定预算算法诊断，不能解释为目标的收敛解。
5. 任何 Taylor/momentum 相关性都只是后续算法假设，不升级为当前方法组件。

## 10. 实现和运行门

实现前必须满足：

1. [已完成] 当前 `SCHEME_A_FORMAL_MATHEMATICAL_SPECIFICATION_20260820.md` 经用户审阅并标记 frozen v1；
2. [已完成] 用户于 2026-08-24 批准本合同的 $C$ 路径、共同 endpoint 选择和共同 refit 规则；
3. [已完成] 新 runner 在隔离的干净工作树中实现，不修改冻结 v1/v2 runner；
4. [已完成] 测试覆盖配置 fail-closed、三个臂的唯一差异、相同预算、相同最终 $C$、路径 score、tie、全零、artifact schema 和 score 恒等式；
5. [已完成] `docs/EXPERIMENT_MANIFEST.md` 在正式运行前登记新 family；
6. [已批准] 用户于 2026-08-24 单独批准正式 12-fold 运行。

冻结合同可以用于实现和测试，但不能被引用为已完成实验。非证据 smoke 必须写到 repository `results/` 之外。

## 11. 已冻结的两个决策

1. 共同 $E$ 使用两个不同训练轨迹 F/P 的平均 inner-validation supervised BCE；P-final/P-path 不重复计权。
2. 三个读出统一做相同协议的 post-selection refit，以公平比较 test AUC。

任何新增 arm、score、数据集、feature expansion、自适应稳定窗口或改变 refit 的工作都需要升版，不在冻结 v3 中临时加入。
