# 原始特征分组的局部二次 expansion：Ring 诊断预注册候选 v5

日期：2026-08-25

状态：**frozen v5；用户于 2026-08-25 审阅并批准确切架构、对照、matched endpoint 与 decision rule。隔离实现和非证据 smoke 已完成；用户于 2026-08-26 将正式运行排到其它验证与会议任务之后，仍需届时单独批准。**

## 1. 唯一研究问题

当前 raw-input 有效 gate 在 Ring 上恢复很弱。我们要区分两个可能原因：

1. gate/RatioNorm/ADMM 没有学到正确的原始特征；
2. raw MLP 没有获得足够直接的二次表示，使监督梯度难以把 Ring 信号传给正确 gate。

本诊断只问：在保持原始特征 gate、RatioNorm、ADMM coordinate、Top-$k$ readout、数据划分、$C$ 路径和训练预算不变时，为每个原始特征增加一个局部平方通道，是否改善 Ring 的原始支持恢复？

它与固定网络 deletion-score v4 分开。v4 读取已有 raw checkpoints；本诊断必须训练新架构。两者不能合并解释。

## 2. 删除语义不变的 expansion

令 $r_j$ 是只用相应训练划分拟合的标准化原始特征。raw 模型给每个原始特征一个单通道 block：

$$
\phi_j^{\mathrm{raw}}(r_j)=[r_j].
$$

局部二次 expansion 使用

$$
\phi_j^{\mathrm{quad}}(r_j)
=
\left[
r_j,\;
\frac{r_j^2-\mu_{2,j}}{\sigma_{2,j}}
\right],
$$

其中 $\mu_{2,j}$ 与总体标准差 $\sigma_{2,j}$（`ddof=0`）只在相应训练划分上从 $r_j^2$ 拟合。冻结数值容差为 $10^{-8}$；若 $\sigma_{2,j}$ 非有限或小于该容差，则该 fold fail closed，不能查看 test data 后替换规则。

第 $j$ 个原始特征对应一个完整 first-layer block $W_j$。定义

$$
a_j=\lVert W_j\rVert_F,
\qquad
V_j=\frac{W_j}{a_j},
\qquad
g_j=a_js_j,
\qquad
\lVert V_j\rVert_F=1.
$$

第一层前向统一写成

$$
h
=
b+\sum_{j=1}^{p}g_jV_j\phi_j(r_j).
$$

raw arm 的 $W_j$ 是一个列向量；二通道 arm 的 $W_j$ 是一个两列 block。无论 block 有几个通道，只要

$$
g_j=0,
$$

该原始特征的整个 block 都从前向中消失。因此：

- 稀疏变量仍是 $p$ 维有效 gate $g$；
- RatioNorm 仍为 $\lVert g\rVert_1/\lVert g\rVert_2$；
- ADMM-style constraint 仍为 $g=z$；
- 最终选择仍为 $\operatorname{TopK}_2(|g|)$；
- 不从 expanded terms 事后聚合回原始特征。

这是一项新的 parent-block architecture diagnostic，不静默改写 frozen-v1 raw architecture，也不冒充旧版 8384 个独立 term gates 的 poly2 实验。

## 3. 三个冻结 arm

| Arm | 每个 parent 的输入 block | 作用 |
|---|---|---|
| Raw | $[r_j]$ | 已完成 v3 的 P-final 基线 |
| Duplicate-linear | $[r_j,r_j]$ | 与 quadratic 有相同 block 维度和参数量，但没有新增信息 |
| Local-quadratic | $[r_j,(r_j^2-\mu_{2,j})/\sigma_{2,j}]$ | 增加 Ring 所需的单变量平方 basis |

Duplicate-linear 是必要的 parameterization control。若 Local-quadratic 优于 Raw、却不优于 Duplicate-linear，就不能把变化归因于平方信息；它也可能来自两列 block 的优化几何或额外参数。

本轮不加入所有 pairwise products。对 $p=128$，完整 degree-2 map 会产生 8384 个展开项，并引入大幅参数量变化和 overlapping-parent scale 定义；它不能作为这个最小 Ring 机制问题的第一步。若局部二次 arm 给出正信号，full parent-gated degree-2 expansion 必须另写合同。

## 4. 精确初始化匹配

每个 fold 使用同一份 raw 初始列 $w_j$。三个 arm 初始化为

$$
W_j^{\mathrm{raw}}=[w_j],
\qquad
W_j^{\mathrm{dup}}=[w_j,0],
\qquad
W_j^{\mathrm{quad}}=[w_j,0].
$$

raw factor $s$、有效 gate $g$、bias、所有后续层和 optimizer seed 都相同。因为二通道 arm 的第二列初始化为零，三个模型在第一个 optimization step 之前必须满足：

1. 每个 $a_j$ 相同；
2. 每个 $g_j$ 相同；
3. train/validation logits 相同；
4. supervised loss、RatioNorm 和 ADMM 初态相同。

实现必须记录逐 fold 初始化 hash，并以 float64 审计最大 logits 差。任何不满足都 fail closed。第二列虽从零开始，但其 block 的第一列非零，因此 block normalization 有定义，第二列仍可接收监督梯度。

## 5. 固定数据与训练协议

- 数据：XOR 与 Ring；
- $n=1000,\ p=128,\ k=2$；
- 每个任务 6 个与 v3 完全相同的 outer folds、dataset seed、split seed 和 train-fold-only raw z-score；
- 主任务：Ring；XOR 是必须保留的 non-regression guardrail；
- optimizer、batch size、hidden layers、hidden width、warm-up、ADMM epochs、$\rho=50$、无 dropout、无 weight decay、无 pruning/reweighting，全部与 v3 P trajectory 相同；
- 每个 fold 直接使用 v3 已冻结的 selected endpoint $E$；
- 三个 arm 都使用 $[E/256,E/64,E/16,E/4,E]$ 的五阶段路径，每阶段 20 个 ADMM-style epochs；
- 只使用 final $\operatorname{TopK}_2(|g|)$；不重新研究已经得到 null result 的 path aggregation；
- 不增加 endpoint grid，不按新 arm 重新选择 $C$，从而只改变 feature block；
- Raw arm 直接引用正式 v3 P-final checkpoint/result，不重新训练或重复计权；
- Duplicate-linear 与 Local-quadratic 使用相同的新 runner、seed derivation 和预算。

正式实现必须从 v3 JSONL 读取并核验每个 fold 的 dataset SHA-256、split SHA-256、raw scaler SHA-256、selected endpoint 和 Raw checkpoint SHA-256。quadratic square-channel scaler 必须另存 SHA-256。

## 6. 冻结 readout 与指标

原始支持始终为 $\{0,1\}$，主要指标是：

1. Ring recall@$2$；
2. Ring exact-recovery folds；
3. 每 fold 是否恢复 $x_0$、$x_1$；
4. 两个真实特征在 $|g|$ 中的 rank；
5. Local-quadratic 减 Raw、Local-quadratic 减 Duplicate-linear 的 paired fold delta；
6. XOR recall@$2$ 与 exact-recovery folds；
7. final RatioNorm、primal/dual residual、exact $z$ support 和 gate margin。

预测表现只作次要解释，并分成两个 refit：

- common raw refit：三个 arm 选出原始特征后，都只把相同 raw selected columns 送入同一 no-gate refit，用于隔离 support quality；
- native refit：Local-quadratic 允许保留被选 parent 的 linear/square channels，用于测量 expansion 的 predictive benefit。

native-refit AUC 不能覆盖错误 support，也不能单独宣布 feature selection 改善。

## 7. 预先声明的解释规则

Local-quadratic 只有同时满足以下条件，才记为“值得继续的 Ring support 信号”：

1. 相对 Raw 至少多恢复 2/12 个 Ring relevant-coordinate opportunities，即 macro recall@$2$ 至少提高 $1/6$；
2. Ring exact-recovery fold 数至少增加 1；
3. XOR 保持 Raw 的 6/6 exact recovery；
4. 改善不是 all-zero、insufficient-nonzero、cutoff tie 或非有限值造成。

只有在 Local-quadratic 还比 Duplicate-linear 至少多恢复 1/12 个 Ring relevant-coordinate opportunity，且 exact recovery 不低于 Duplicate-linear 时，才能把正信号进一步归因于平方 basis。否则只能写成 block parameterization/capacity signal。

若只有 native-refit Ring AUC 提高，而 gate support 没有提高，则结论是 expansion 改善了预测表示，但没有改善原始特征选择。

若 support gate 通过，下一步可以单独讨论：

- 是否把 fixed-delete Taylor/OBD score audit 扩展到 quadratic checkpoints；
- 是否做 full parent-gated degree-2 expansion；
- 是否用新 seeds 做确认性实验。

这些都不由本合同自动授权。

## 8. 明确排除

本轮不包含：

- 8384 个展开项各自学习独立 gate；
- group-product、parent-weight-sum 或其他事后 aggregation 作为主读出；
- full pairwise polynomial expansion；
- feature expansion 与 deletion score 同时改变；
- score 进入 $C$、RatioNorm prox 或 ADMM coordinate；
- 根据 test support 或 test AUC 选择 $C$；
- 把旧 poly2/legacy results 改名为本架构证据；
- 医学影像或量化实验。

## 9. 实现与运行门

1. [已完成] 用户批准加入 feature expansion 方向；
2. [已完成] 用户于 2026-08-25 review/freeze 本文件的 local-quadratic block、Duplicate-linear control、matched v3 endpoint 和 decision rule；
3. [已完成] 在 `E:\Projects\NEW_Pruning_20251110_v5` / `codex/parent-block-quadratic-v5` 实现 parent-block model、runner 和 targeted tests；
4. [已完成] 非证据 smoke 验证初始化、梯度、删除语义和 artifact schema；float64 step-zero logits 差为零，不作性能证据；
5. [已完成] 在 `docs/EXPERIMENT_MANIFEST.md` 登记 pending diagnostic；
6. [已排到最后] 完成其它验证与会议任务后，再请求用户单独批准正式 24 条新训练轨迹；
7. [保持关闭] full pairwise expansion、v4 score-on-expansion 和任何后续确认实验。
