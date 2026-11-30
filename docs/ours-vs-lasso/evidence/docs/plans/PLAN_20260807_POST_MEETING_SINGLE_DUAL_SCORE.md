# 2026-08-07 会议后：single-dual `f(g)` score 计划

状态：`completed architecture decision record / superseded as current execution plan / no dataset experiment authorized`

本文件保存 2026-08-07 的 score 审计、显式尺度架构选择和实现记录。2026-08-16 起，当前执行入口改为
`PLAN_20260816_SCHEME_A_THEORY_FIRST.md`：显式 \(r=a\odot g\) 结论保留，
但 direct-coordinate Scheme A (\(z=r\)) 成为主理论方向，OBD-curvature
Scheme B 只作诊断/未来扩展。本文不删除旧计划和结果；旧 strict 分支仍只
保留为 theory/diagnostic provenance。

## 1. 已确定的范围

1. 当前仍处于 consolidation / cleanup；不改论文，不启动广泛实验。
2. 医学影像 Agent 明确冻结，不进入本仓库代码、实验或 TODO。
3. paper-facing GRN-FS 配置不变。
4. strict two-copy / two-dual 已完成诊断角色，不继续 post-hoc scalar `Cmax` 搜索。
5. score 不能作为逐坐标调整 `C` 的工具；全局 `C` 必须保持标量。
6. 只有作为前向模型可识别尺度的量，才可以进入 `f(g)`。
7. 任何新运行都必须先登记 manifest，并且一次只改变一个预声明轴。

## 2. Phase A 已完成

完整审计：

- `docs/analysis/SINGLE_DUAL_FG_SCORE_PRUNING_LINEAGE_AUDIT_20260807.md`

审计完成了以下工作：

- 从 pruning 历史区分 ranking saliency、forward mask/gate 和 functional scale；
- 写出 `min L(theta,g) + C R(f_theta(g))` 的单副本、单 scaled-dual 公式；
- 证明 `R(score*g)` 与 `C/score_j` 一般不是同一个目标；
- 检查逐坐标缩放与 WeightNorm 的参数化不变性；
- 逐行映射 `current`、`formula_z_den`、`admm_weighted_gate` 和 `strict_two_copy`；
- 区分 canonical RatioNorm prox、detached-denominator surrogate 和 sequential heuristic。

## 3. 公式基线

候选目标只能写成

\[
\min_{\theta,g}\mathcal L(\theta,g)
+C R(f_\theta(g)),
\qquad
R(v)=\frac{\lVert v\rVert_1}{\lVert v\rVert_2},
\]

其中 `C` 是单一全局正则强度。canonical single-dual split 是

\[
\min_{\theta,g,z}\mathcal L(\theta,g)+CR(z)
\quad\text{s.t.}\quad z=f_\theta(g),
\]

并使用一个 scaled dual `u`：

\[
z^{k+1}\in\operatorname{prox}_{(C/\rho)R}
\left(f_{\theta^{k+1}}(g^{k+1})+u^k\right),
\]

\[
u^{k+1}=u^k+f_{\theta^{k+1}}(g^{k+1})-z^{k+1}.
\]

禁止把候选又写成 `lambda_j=C/score_j`。若 `score=a` 属于 `f(g)=a*g`，它只通过约束和 augmented term 进入算法。

## 4. Phase A 的停止结论

当前 strict WeightNorm 前向使用 normalized first-layer columns：raw column norm 的逐列幅度被消去。因而：

- rescale raw column 不改变 predictor；
- 同一 rescale 会改变 `raw_norm*g`；
- raw norm 不是当前模型的 identifiable functional scale；
- 现有 `admm_weighted_gate` 虽然实现了 `z=A*g` 的约束形状，但 `A` 被 detach，并且在 strict WN 下没有正确的函数身份；
- 所以它不能直接升级为新的公式一致方法。

Phase A 结论保持不变：**当前 WeightNorm raw-norm score 未通过 formulation gate。** 这个停止结论针对旧 strict WN，不能通过改名或开启 legacy weighted-gate flag 绕过。

## 5. 架构决策：已选择选项 B

2026-08-07，用户明确选择选项 B。选项 A 未被采用，但保留在这里作为决策记录：

### 选项 A：保持当前 strict WeightNorm

- 令 `f(g)=g`；
- 停止 score 分支；
- 如果继续 single-dual 研究，只实现并验证 RatioNorm proximal subproblem；
- 不再进行 inverse/direct `C/score` mapping 实验。

### 选项 B：授权显式尺度的新架构

- 把第一层写成 `W[:,j]=a_j v_j`，`||v_j||_2=1`；
- forward 真正使用 `a_j g_j x_j`；
- 约束写成 `z=a*g`，z-space 仍使用标量 `C`；
- `a_j` 定义为 raw first-layer column norm，方向 `v_j` 为对应 normalized column；
- `a` 从 Kaiming-initialized raw weight 得到，并在 neural augmented term 中接受联合梯度；
- selection 与 ADMM state 使用 `a*g`，而不是单独的 `a` 或 `g`；
- 该分支必须使用新的显式 mode/model 名，不得改变 legacy `current`、`formula_z_den` 或 paper-facing 默认值。

实现位置：`GatedExplicitScaleMLP` 与自动声明的 `admm_constraint_mode="joint_explicit_scale"`。当前实现禁止 bounded gate，因为旧 bounded path 的 ADMM variable 是 pre-sigmoid raw parameter，不等于 forward gate。

重要边界：`a*g` 是 predictor-aligned functional quantity，但 `a` 与 `g` 各自仍有 reciprocal gauge。后续必须同时记录 `a`、`g`、`a*g`，不能用 `a` 单独作 feature claim。

## 6. 后续阶段状态

### Phase B：既有证据审计

状态：`optional; not required for the completed implementation tests`。

若未来继续，应只从 JSON/JSONL、manifest 和脚本生成相邻对照表。缺失字段标记缺失，不用会议记忆补数。Phase B 不应被用来反推一个数学上不成立的 score 定义。

### Phase C：最小实现与测试

状态：`architecture and constraint plumbing completed; canonical RatioNorm prox still open`。

已完成：

- 新增独立 `GatedExplicitScaleMLP`，forward 明确使用 `x*(a*g)` 与 unit-norm columns；
- 选择该模型会自动使用 joint `z=a*g` constraint，不复用 legacy detached flag；
- augmented penalty 的梯度同时流向 raw weight scale `a` 和 gate `g`；
- neural block 后、z-step 前刷新当前 `a`，避免 stale center；
- selection score、`z/u` state 与 `zk_gate` inverse mapping 已对齐；
- external `C/score_j`、weighted update、strict two-copy 和 bounded gate 组合被显式拒绝；
- `tests/test_explicit_scale_constraint.py` 的 9 个定向测试通过；仓库测试为 `38 passed`。

仍未完成：

- 给 RatioNorm prox 加 objective、KKT、零点、ties 和数值稳定性测试；
- 决定并验证 canonical one-copy RatioNorm prox；当前允许配合的 `formula_z_den` 仍只能叫 denominator-copy surrogate，`current` 仍只能叫 heuristic；
- 为新分支登记任何实验前的 manifest/candidate runner。

### Phase D/E：受控实验

状态：`not authorized`。

旧计划中的 uniform/inverse/direct/bounded score grid 已被审计结论取代，不再执行。只有 canonical prox/solver 的公式测试通过后，才能另写 preregistered experiment plan，再决定是否做 XOR fold 1、Ring fold 1 或 matched six-fold。

## 7. 本轮明确不做

- 不推进医学影像、CT、表格 Agent 或多模态工具设计；
- 不继续 strict scalar `Cmax` 搜索；
- 不把 `current+score` 重命名为新方法；
- 不运行 inverse/direct `C/score` 实验；
- 不同时改变 dual 结构、score 定义、`C` schedule 和 solver；
- 不跑新主表、DAG 或 real-world benchmark；
- 不修改 `deep-reg-paper/`；
- 不删除或移动 raw result payload。

## 8. 当前最近动作

架构选择和最小实现已经完成。下一项公式工作是：

> 为 `z=a*g` 分支单独审计并实现一个经过 objective/KKT 数值验证的 one-copy RatioNorm prox；在这之前，不写正式 runner、不跑数据集。

若暂不推进 prox，本分支就停在已验证的 architecture/constraint plumbing 状态，不用现有 surrogate 结果提前修改方法叙事。
