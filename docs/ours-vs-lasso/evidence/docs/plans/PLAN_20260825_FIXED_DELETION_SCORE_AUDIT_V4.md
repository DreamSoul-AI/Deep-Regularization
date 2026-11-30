# 固定网络的整条输入路径删除：Taylor/OBD score 审计预注册 v4

日期：2026-08-25

状态：**completed diagnostic。用户于 2026-08-26 单独批准并完成正式 24-checkpoint audit；冻结决策规则按原合同执行。2026-08-28 的后续范围更正保持 curvature-only 与 M4 dynamic intervention 关闭，但指出本 endpoint audit 没有观测训练历史，不能替代独立的 M2 passive trajectory。该更正不修改本合同、payload 或 v4 数值结论。**

## 1. 唯一研究问题

在已经冻结并完成的有效 gate v3 checkpoints 上，当前主读出 $|g_j|$ 是否遗漏了能够解释真实固定删除损失或原始支持恢复的一阶梯度与对角曲率信息？

本审计不训练新模型，不改变 $C$、$\rho$、RatioNorm、ADMM 或 checkpoint，不允许删除一个特征后由其他特征重新训练代劳。它只比较同一个 frozen network 上的局部 score。

## 2. Benchmark 与删除语义

XOR/Ring 的输入坐标独立生成，标签只依赖原始特征 0 和 1；正式评价在随机划分后仍以精确支持 $\{0,1\}$ 计算 recall@$2$。错误特征即使在有限样本上偶然相关，也不被视为正确替代。

令 $q_j=g_jv_j$ 表示第 $j$ 个原始特征进入第一层的完整有效列，其中
$v_j$ 是该列的单位方向。第一层中与该特征有关的项就是 $q_jx_j$。
对 checkpoint 中这条完整路径引入临时缩放变量 $\alpha_j$：

$$
q_j(\alpha_j)=\alpha_jq_j,
\qquad \alpha_j=1
$$

是当前模型，$\alpha_j=0$ 是完全删除该输入路径。全部网络参数、其他 $\alpha_\ell$、gate、ADMM copy 和 dual 都固定。实现中把标准化后的输入写成 $x\odot\alpha$，这与把第一层有效列写成 $\alpha_jq_j$ 等价；$\alpha_j=0$ 把该标准化输入设为训练均值，并切断其第一层贡献。

该定义是 fixed-other/delete-only，不做 OBS 的 Hessian-inverse 补偿，也不在单特征删除后 refit。

## 3. 同一坐标上的六个量

令 $L(\alpha)$ 是 frozen network 在整个 outer-training fold 上的 mean supervised BCE，并在 $\alpha=\mathbf{1}$ 定义

$$
b_j
=\left.\frac{\partial L}{\partial\alpha_j}\right|_{\alpha=\mathbf{1}},
\qquad
c_j
=\left.\frac{\partial^2L}{\partial\alpha_j^2}\right|_{\alpha=\mathbf{1}}.
$$

因为 $q_j(\alpha_j)=\alpha_jq_j$，有精确一阶恒等式

$$
b_j
=\langle q_j,\nabla_{q_j}L\rangle
=g_j\frac{\partial L}{\partial g_j}.
$$

冻结比较以下量：

| 名称 | 定义 | 排序方向 | 解释 |
|---|---|---|---|
| Gate | $G_j=|g_j|$ | 大者优先保留 | 当前 frozen-v1 主读出 |
| Signed deletion Taylor | $T_j^-=-b_j$ | 大者优先保留 | 删除步长为 $-1$ 时的一阶预测损失增加 |
| Absolute Taylor | $T_j^{\mathrm{abs}}=|b_j|$ | 大者优先保留 | 会议提出的变化幅度 saliency |
| Diagonal OBD-style | $O_j=\tfrac12c_j$ | 大者优先保留 | 只在监督驻点/正曲率附近具有经典 OBD 解释 |
| Full second order | $D_j=-b_j+\tfrac12c_j$ | 大者优先保留 | 不丢一阶项的局部二阶删除预测 |
| Actual fixed deletion | $A_j=L(\alpha_j=0)-L(\mathbf{1})$ | 大者表示真实删除代价更高 | frozen network 的单坐标 deletion oracle |

$O_j,D_j,A_j$ 保留符号；负曲率和负删除损失必须原样记录，不能取绝对值、截零或事后改 ranking。所有 Top-2 使用值降序、原始索引升序的确定性 tie rule。

## 4. 固定来源与计算协议

唯一来源是正式前缀 `effective_gate_c_path_v3_20260824_162300_648919`：

- 数据集：XOR、Ring；
- outer folds：每任务 6；
- checkpoint：每 fold 的 F（fixed-$C$）与唯一 P（increasing-$C$），共 24 个；
- P-path 与 P-final 共用 P checkpoint，不重复计权；
- ground truth：$\{0,1\}$；
- source commit：`b1ea909408361377164a80a650b4ff462697cd02`。

实现必须从 source commit 重建原数据、outer split 和 train-fold-only standardization，并逐 fold 验证 split SHA-256、scaler SHA-256、checkpoint SHA-256 与正式 JSONL 一致。任何 mismatch 都 fail closed。

模型使用 `eval()`、CPU deterministic 和 float64；无 dropout 或随机 forward。分数只使用完整 outer-training fold 的 mean supervised BCE，不查看 outer-test 标签。$\theta,g,z,u$ 全部冻结，只对临时 $\alpha$ 求导。

$b$ 通过一次 full-batch autograd 得到；$c$ 使用相同计算图的 exact diagonal second derivative，不使用 empirical Fisher、Gauss--Newton、Hutchinson、阻尼、截零或 curvature EMA。$A_j$ 对 128 个坐标分别做一次无重训 forward deletion。

## 5. 数值与恒等式验证

正式计算前必须通过：

1. 小模型数值验证 $b_j=\langle q_j,\nabla_{q_j}L\rangle=g_j\partial L/\partial g_j$；
2. 对每个 checkpoint 的坐标 $0$--$7$，使用 float64 central difference、$h=10^{-3}$ 验证 $b_j$ 与 $c_j$；
3. mixed tolerance 固定为 absolute $10^{-5}$ 加 relative $10^{-3}$；失败必须记录，不能切换 estimator；
4. 验证 $\alpha_j=0$ 的 forward 与显式把有效列 $q_j$ 置零相同；
5. 所有 $L,b,c,A$ 必须为有限值；否则该 checkpoint 标记失败并保留。

## 6. 冻结指标

主要指标按 dataset、trajectory 和 24 个 checkpoint 全部报告：

1. 每个 score 的 recall@$2$、exact-recovery count 和 recovered coordinates；
2. actual deletion oracle $A$ 的 recall@$2$；
3. 每个候选 score 与 $A$ 的 per-checkpoint Spearman rank correlation；
4. 每个候选 Top-2 与 $A$ Top-2 的 Jaccard；
5. $T^-,O,D$ 对 $A$ 的 mean absolute approximation error；
6. 负 $c_j$、负 $A_j$、非有限值和 cutoff tie 的比例；
7. 真实支持两个坐标与 126 个 decoy 的 score/rank 分布。

v4 冻结为不计算 outer-test fixed-deletion loss；outer-test 标签完全不进入本次 score 审计。

## 7. 预先声明的分支决策

meeting-gradient 分支只有在 $T^-$ 或 $T^{\mathrm{abs}}$ 至少一个同时满足以下条件时才进入新的动态 EMA/no-gate 算法预注册：

1. 在 F 与 P 两种 checkpoint family 上，XOR recall@$2$ 均不低于 Gate；
2. 在 F 与 P 两种 checkpoint family 上，Ring recall@$2$ 均严格高于 Gate；
3. 在 XOR 与 Ring 上，该 score 与 $A$ 的 mean Spearman 均高于 Gate 与 $A$ 的 mean Spearman；
4. 改进不能只来自 tie rule、非有限值过滤或 test-side 选择。

若只有 $O$ 或 $D$ 满足相同方向的证据，而 $T^-,T^{\mathrm{abs}}$ 不满足，则只能提出独立 curvature-aware readout diagnostic，不能把它写成会议的 gradient/momentum 分支。

若 actual deletion oracle $A$ 在 Ring 上也不优于 Gate，则结论是当前 checkpoint 的 fixed-deletion loss 本身没有提供 Ring support 信号；不继续把 Taylor/OBD 近似升级为动态算法。

本审计只有 24 个既有 checkpoints，并且合同是在看到 v3 终点表现后形成；所有比较都是 hypothesis-generating diagnostic，不是独立确认性证据。

## 8. 明确排除

本审计不包含：

- OBS-style 参数补偿或删除后 refit；
- 逐坐标 $C_j$；
- score 进入 RatioNorm prox 或 ADMM coordinate；
- optimizer momentum、EMA 或历史 checkpoint 混合；
- feature expansion；该方向由独立候选合同 `PLAN_20260825_PARENT_BLOCK_QUADRATIC_EXPANSION_V5.md` 管理；
- 新数据、新 seed、新训练或 endpoint 扩展；
- 用 AUC 覆盖错误 support 的解释。

## 9. 实现与运行门

1. [已完成] fixed-delete benchmark 语义与 OBD/OBS 边界已经讨论；
2. [已完成] 用户 review 并冻结本文件的 score、曲率、数值验证和 decision gate；
3. [已完成] 在独立工作树 `E:\Projects\NEW_Pruning_20251110_v4`、分支 `codex/fixed-deletion-score-audit-v4` 实现只读 runner 与 tests；实现提交为 `f679edd5b3f33f50b7de3bc9b3f7124e99b55c22`；
4. [已完成] 在 `docs/EXPERIMENT_MANIFEST.md` 登记 pending diagnostic；26 个相关测试通过，24 个来源 checkpoint 的 hash/metadata 只读校验通过，合成 smoke 只写入系统临时目录且标记为 non-evidence；
5. [已完成] 用户单独批准并完成正式 24-checkpoint audit；正式前缀为 `fixed_deletion_score_audit_v4_20260826_172652_708983`，24/24 checkpoints 成功、0 failure；
6. [已关闭] 第 7 节的 gradient 与 curvature gates 均失败，Ring actual-deletion oracle recall@$2$ 为 0；不继续写动态 EMA/momentum、no-gate intervention 或 curvature-only readout 合同。结果与 claim 边界见 `../analysis/FIXED_DELETION_SCORE_AUDIT_V4_RESULT_AUDIT_20260826.md`。
