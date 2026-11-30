# 2026-08-16：effective-gate theory-first plan

更新日期：2026-08-19  
状态：current execution plan / bridge v1 formal diagnostic completed / no rerun or tuning authorized

## 1. 当前决定

统一选择坐标为

\[
g=a\odot s,
\]

其中 `s` 是 raw gate factor，`a_j` 是第一层原始权重第 `j` 列的真实范数，
`g` 是实际进入第一层的 effective gate。前向、RatioNorm、单副本 ADMM 和主
Top-k readout 全部使用 `g`。正则强度始终是一个全局标量 `C`，外部 score
不得逐坐标调节 `C`。

后续实验只比较三个不会混淆的对象：

1. **A / effective-factorized**：保留动态 `a` 和 raw factor `s`，主方法；
   训练目标、约束和主 readout 都使用 `g=a⊙s`。
2. **B / unit-gate**：固定 `a=1`，直接训练同一个 `g`；它是 A 的
   gauge-fixed reference，用来比较参数化与训练动力学，不代表另一种 saliency
   原理。
3. **C / raw-readout diagnostic**：复用 A 的同一 checkpoint，只把 readout
   改为 \(\operatorname{TopK}_k(|s|)\)。C 没有独立训练模式，也不能作为功能性
   pruning claim。

原先的曲率坐标 \(\sqrt D\,g\) 统一称为 **OBD-coordinate diagnostic**，
不再叫 Scheme B。

## 2. 数学定位

主目标为

\[
\min_{\eta,g}
\mathcal L_{\rm sup}(\eta,g)+C\overline R(g),
\qquad
\overline R(g)=
\begin{cases}
\lVert g\rVert_1/\lVert g\rVert_2,&g\ne0,\\
1,&g=0.
\end{cases}
\]

若有效第一层列写成 `Q_:,j = g_j v_j`，且 `‖v_j‖₂=1`，则

\[
|g_j|=\lVert Q_{:,j}\rVert_2.
\]

所以 RatioNorm 是有效第一层矩阵的 normalized group concentration。OBD 只在
独立 supervised reference、一阶项可忽略、对角 Taylor 可信且曲率近各向同性等
额外条件下提供删除解释；Scheme A 在一般情况下不是 OBD/OBS approximation。

完整数学依据：

- [连续主推导](../analysis/SCHEME_A_FUNCTIONAL_RATIONORM_THEORY_20260816.md)
- [技术附录](../analysis/SCHEME_A_TECHNICAL_APPENDIX_20260817.md)

## 3. 已完成的实现门

- [x] 统一记号：旧 effective `r → g`，旧 raw `g → s`。
- [x] A 从 `a=1` 初始化；真实 norm 与安全 denominator 分离；clamp 不进入
  constraint 或 readout。
- [x] canonical 模式强制 factor weight decay 为 0，并记录 training variant、
  raw/effective coordinate 和 readout。
- [x] 增加 B 的 unit-gate 模型；A/B 在 matched seed 下具有相同初始 predictor。
- [x] 增加统一接口：raw gate、effective gate、constraint coordinate、selection
  scores。
- [x] 证明 support-prefix quartic roots、one-sparse boundary 和 max-tie singular
  branches 穷尽 canonical signed RatioNorm prox 的全局候选。
- [x] 独立实现 `canonical_signed_ratio_prox`；历史 solver 保持原名和原语义。
- [x] 统一 deterministic Top-k：只选择非零分数，原始索引打破并列，并显式
  记录 all-zero、nonzero 少于 `k`、cutoff tie 和 readout 类型。
- [x] 增加 clamp crossing、reciprocal gauge、A/B gradient、prox global
  objective/KKT/nonuniqueness 和非法配置测试。
- [x] 冻结 A/B/C bridge v1；实现 fail-closed runner、无泄漏 inner calibration、
  A/C 同 checkpoint readout、相对残差和 provenance schema；仅完成 non-evidence
  smoke。

## 4. 仍然有效的停止门

1. 当前 neural block 仍是有限步 minibatch Adam，只能称为 nonlinear
   augmented-Lagrangian / ADMM-style；不声称一般收敛定理。
2. 单元测试不是数据集 evidence。完整 A/B/C 尚无新的 feature-recovery 结果。
3. preregistered bridge protocol、runner 和正式 12-fold diagnostic 已完成；不得
   依据结果回改 v1、补跑 seed、扩 grid 或调参。任何后续实验必须新建协议。
4. 第一轮 bridge 只考虑原始输入的 XOR/Ring 六折；关闭 expansion、noise、
   dropout、spectral scaling、weight decay 和 phase pruning；A/B 使用 matched
   initialization，A/C 必须是同一 checkpoint。
5. 首要指标是真实特征恢复。超参数只能根据 validation prediction/subset metric
   选择，不能使用 ground-truth support 调参。

## 5. Bridge 实验合同、runner 与完成记录

完整合同见：

- [A/B/C bridge experiment 预注册合同](PLAN_20260819_SCHEME_ABC_BRIDGE_PREREGISTRATION.md)

合同已经固定：

- raw XOR/Ring、六个 outer folds、种子、初始化映射和训练预算；
- A/B 共同的 `C`、`ρ`、optimizer 和 stopping rule；
- A-effective、B-effective 与 A-raw 三个 readout，其中 A-raw 就是 C；
- deterministic Top-k 的 all-zero 与 insufficient-support 失败规则；
- validation 选择规则、feature recovery、prediction、support 和数值诊断指标；
- exact formal command、JSON/JSONL/config/checkpoint payload、manifest row 和异常退出条件。

runner 位于 `experiments/ablation/run_scheme_abc_bridge.py`。冻结 v1 于 2026-08-19
在 source commit `70db8dca` 上完成正式执行：60/60 calibration pairs、36/36 final
rows、0 failures。精确产物见 `docs/EXPERIMENT_MANIFEST.md`。宏平均 recall@2 为 A
`0.5417`、B `0.4583`、C `0.5000`；按冻结规则 A 相对 B 为 clear advantage，A−C
和 B−C 为 mixed/inconclusive。Ring 上 A 仅恢复 12 个 relevant-coordinate
opportunities 中的 1 个，B/C 为 0，必须与正面 XOR 结果一起保留。

## 6. 历史证据边界与明确不做

历史结果继续按真实 coordinate、solver 和 lifecycle 保存，不得合并改名为新 A 的
performance evidence。旧字段 `gate`、`final_gate` 和 `functional_gate` 为 provenance
保留，由技术附录给出新旧记号对照。

当前不做：

- 医学影像 Agent；
- legacy paper rewrite；
- OBD-coordinate curvature training；
- strict two-copy scalar-`C` 搜索；
- 未经预注册直接启动 dataset runner；
- 把 C 的 raw-`s` readout 写成主方法。
