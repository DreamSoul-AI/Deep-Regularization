# 2026-08-26 重整路线图：会议机制、统一 benchmark 与 Ring expansion

状态：**当前总路线图。v4 与 M2 正式诊断及结果审计均已完成。M2 在 24/24 arms、2400/2400 epoch rows 中没有发现稳定 Ring 动态 score；隐藏动态信号假设与 M4 已关闭。下一项是决定最小 M3 dense-$C$ 观察；benchmark 与 v5 仍受 M → B → R 顺序约束。**

本文件接替 2026-08-24 五天计划作为当前执行顺序。旧计划继续保留已经完成的理论、量化阅读、v3 实现和正式结果历史，不被重写。冻结 v1、已完成 v3、已冻结并实现但尚未正式运行的 v4，以及已冻结但正式运行延后的 v5 也保持各自原有身份。

## 1. 一个主方法，三条证据链

当前 paper-facing 主方法仍是 raw-input effective-gate A：

$$
g=a\odot s,
$$

预测、RatioNorm、ADMM-style constraint 和主读出都使用同一个有效 gate $g$，最终按 $\operatorname{TopK}(|g|)$ 选择原始特征。

后续工作分成三条不能互相替代的证据链：

1. **会议机制链 M：** score 为什么与删除相关、它如何随训练形成、无独立 gate 的动态 score 是否值得成为新算法，以及 $C$ 如何影响 ranking。
2. **统一结果链 B：** raw A 与 NN-based feature selectors 在相同数据、fold、预处理、调参边界和 evaluator 下的多任务、高维比较。
3. **Ring 表示链 R：** local-quadratic parent block 是否通过二次信息改善 Ring；它是独立架构诊断，不用于代替 raw A 的公平 baseline 比较。

三条链采用严格串行顺序：

$$
M\longrightarrow B\longrightarrow R.
$$

会议机制链必须先得到结果或按预注册规则明确关闭，之后才能写和冻结统一 benchmark 合同；统一结果链完成并审计后，才执行已经排在最后的 v5。后续链的结果不能反向修改前一条链已经冻结的定义、阈值或结论。

量化论文阅读作为独立任务保留，不并入这三条 pruning 证据链。

## 2. 会议问题与当前覆盖

2026-08-21 会议在 00:20:16–00:35:10 提出联合有效权重 score 和无独立 gate 的动态 gradient/momentum score，在 00:35:24–00:45:25 提出改变 $C$ 并沿路径读取 ranking。当前覆盖如下：

| 会议问题 | 已有证据 | 仍缺什么 |
|---|---|---|
| 联合有效列、gate 和梯度的关系 | 精确恒等式与 Taylor/OBD/OBS/Wanda 边界已经完成 | 哪个 score 真正接近 fixed deletion loss |
| 不训练独立 gate、由 $W$ 与 gradient/momentum 更新 score | A/D v2 只比较静态直接列参数化 | 动态 score 的观测实验与条件性 intervention |
| EMA 与 optimizer momentum 是否提供稳定 ranking | 只有数学边界与误差讨论 | 同一训练轨迹上的 score、rank 和 actual deletion 记录 |
| 固定 $C$、递增 $C$ 与路径读出 | v3 已完成五阶段 matched diagnostic | 每 epoch 的密集轨迹及 small-$C$-long control |
| 路径中是否有特征进入、退出和恢复 | 五个阶段终点显示 11/12 folds 的 Top-2 不变 | 阶段内部是否发生短暂切换 |
| 最终评价应是 ranking/top-$k$，而不是零的数量 | 当前 readout 和主要 recovery 指标已经遵守 | 在完整任务族与高维度上确认 |

因此：

- A/B/C 回答 coordinate、gauge 和 readout 问题，不回答动态 score。
- A/D v2 回答静态 factorization control，不回答 $W\odot\nabla W$ 或 momentum。
- v4 回答 frozen-checkpoint score validity，不回答训练历史。
- v3 回答一个五阶段 $C$ 路径，不等于 batch/epoch-level dense trajectory。
- v5 回答 representation 问题，不回答 gate、score 或 baseline 优势。

## 3. 会议机制链 M

### M0：已经完成的数学底座

保留以下精确关系：

$$
q_j=g_jv_j,
\qquad
g_j\frac{\partial L}{\partial g_j}
=
\left\langle q_j,\nabla_{q_j}L\right\rangle.
$$

它是整条输入路径删除的一阶 Taylor 方向量，不是 OBD。OBD 还需要监督损失的二阶曲率；OBS 还允许其他参数补偿；Wanda 使用 activation norm 而不是 gradient；optimizer momentum 是历史状态而不是当前静态目标的梯度。

来源：`../analysis/JOINT_EFFECTIVE_WEIGHT_SCORE_BRIDGE_20260824.md`。

### M1：fixed-deletion score validity

v4 已经 review/freeze、完成隔离实现，并在用户单独批准后完成正式只读审计。它使用已有 frozen checkpoints，不训练新模型，比较：

- $|g_j|$；
- signed / absolute Taylor；
- diagonal OBD-style score；
- full second-order score；
- actual fixed deletion loss。

它回答：

> 当前 $|g|$ 是否已经是合理的删除 ranking；若不是，一阶或曲率 score 是否更接近真正的 fixed deletion oracle？

正式结果中，Taylor 候选没有通过冻结 gate；曲率候选虽然更接近 actual deletion 排序，也没有通过 support gate。Ring actual-deletion oracle 的 recall@$2$ 为 0。这足以保持 curvature-only readout 与 M4 dynamic no-gate intervention 关闭，但 endpoint v4 没有保存逐 epoch 的监督梯度 EMA 或 optimizer moment，不能据此判断训练早期是否曾有稳定信号。2026-08-28 的范围更正因此只重开 M2 的被动观察，不重开 M4，也不改写 v4 数值结果。

来源：`PLAN_20260825_FIXED_DELETION_SCORE_AUDIT_V4.md` 与 `../analysis/FIXED_DELETION_SCORE_AUDIT_V4_RESULT_AUDIT_20260826.md`。

### M2：训练中的 score trajectory，只观察不干预

**状态：completed formal diagnostic。** frozen-v1 合同、隔离实现、24-arm 正式运行和结果审计均完成。XOR 形成稳定 magnitude/EMA 窗口，Ring 没有任何主候选或 A gate-moment diagnostic 通过窗口，且所有 Ring score 的 max exact-fold count 都为 0。来源见 `PLAN_20260828_OBSERVATIONAL_SCORE_TRAJECTORY_M2.md` 与 `../analysis/OBSERVATIONAL_SCORE_TRAJECTORY_M2_RESULT_AUDIT_20260828.md`。

- effective-gate magnitude；
- first-layer column norm；
- instantaneous supervised Taylor；
- supervised-gradient EMA；
- optimizer momentum score；
- 真实特征 rank、Top-$k$、noise maximum 和 ranking margin。

廉价的一阶量可以每 epoch 记录。diagonal/full curvature 与 actual fixed deletion 只在预先冻结的 milestones 计算，避免把 $O(p)$ 或更高成本扩散到每个 batch。

M2 必须把 supervised-gradient EMA 与 optimizer 内部 momentum 分开。若 optimizer gradient 同时包含 RatioNorm 或 augmented term，就不能把 momentum 写成 $\nabla L$ 的无偏替代。

M2 回答：

1. 正确 ranking 在训练早期何时形成；
2. Ring 是从未获得信号，还是后来丢失；
3. EMA 是否比瞬时 Taylor 更稳定；
4. momentum 是否足够接近 supervised Taylor；
5. 在当前固定 $C$ 路径内，ranking 是否发生进入、退出和恢复。

$C$ 改变本身的作用仍由 M3 单独回答，不能从 M2 的 fold-specific fixed-$C$ 轨迹推出。

### M3：密集 $C$ 轨迹补充

v3 已经关闭“五个阶段终点中存在隐藏好支持”的假设，但没有观察阶段内部。M3 只做必要补充，不重新发明复杂 path readout。

候选 matched arms 是：

1. small fixed $C$，使用相同总训练预算；
2. final fixed $C$；
3. 从 small 到同一 final endpoint 的 increasing-$C$ path。

三者共享初始化、数据、fold、总 epoch、optimizer 和最终读出，每 epoch 记录 M2 的 ranking 轨迹。

若密集轨迹仍没有真实特征的有效进入或恢复，则关闭同一路径上的新 stability-window / weighted-rank readout。若存在稳定、可复现且不依赖 test label 的短暂正确信号，才另写 readout 合同。

### M4：条件性的无 gate dynamic pruning

**状态：按 v4 冻结 decision gate 关闭。**

会议提出的“每次由 $W$ 和 gradient/momentum 得到 score、EMA 后 threshold 整条输入轴”属于新算法候选，不是当前 A，也不是 A/D v2。

只有 M1 和 M2 给出正证据后，才允许为下列候选写预注册：

- direct columns + instantaneous Taylor ranking；
- direct columns + supervised Taylor EMA；
- direct columns + optimizer-momentum ranking；
- 在固定 milestones 和固定 feature budget 下整列删除。

在定义出静态目标、primal variable 和 constraint 之前，该分支只能称为 **no-gate dynamic structured pruning**，不能称为 ADMM。score 是观测量还是控制变量必须分开报告。

### M5：gate factorization 的有限步 insight

A 与 direct-column D 在 predictor class 和静态目标层面等价。因此若它们在固定预算下不同，候选解释只能来自参数化、conditioning、gradient flow、ADMM split 或 implicit bias，而不是表达能力。

在做新的 gate-advantage claim 前，应补充一份理论说明：

1. 从同一个 effective column $q_j$ 写出 A 与 D 的 gradient update；
2. 标出 scalar amplitude、unit direction 和 direct column 的不同预条件；
3. 说明哪些差异只存在于 finite-step / off-consensus dynamics；
4. 不把 A/D v2 的小幅、混合结果写成 gate 必要性的证明。

## 4. 统一结果链 B

### B0：已有结论

现有 `Feature-Selection-Benchmark` 结果与 v3 A 使用相同问题家族和相同 recovery 构造，但没有匹配数据实例、fold、预处理、调参、prediction evaluator 或 provenance。它们只能描述性参考，不能证明 A 的外部 baseline 优势。

来源：`../analysis/EFFECTIVE_GATE_A_P128_BASELINE_COMPARABILITY_AUDIT_20260826.md`。

### B1：新的 matched benchmark 合同

在运行前必须另写完整预注册。任务至少包括：

| Task | Relevant features |
|---|---:|
| XOR | 2 |
| Ring | 2 |
| Ring+XOR | 4 |
| Ring+XOR+Sum | 6 |
| DAG | 按 benchmark 固定 truth contract |

合成任务的维度覆盖：

$$
p\in\{128,256,512,1024,2048\}.
$$

DAG 保持 benchmark 的固定高维设置并单独报告，不用合成任务 macro 隐藏 DAG 下表现。

NN-based baselines 至少覆盖 LassoNet、CancelOut、Concrete Autoencoder、FSNet、DeepPINK、E2E-FS 和 Sequential Attention；确切依赖、可运行状态和超参数预算必须在冻结合同中列出，不能根据结果选择保留哪些方法。

### B2：公平性合同

所有方法必须共享：

- 同一 realized dataset 与 dataset hash；
- 同一 outer folds 与 split hash；
- train-fold-only preprocessing；
- 无 outer-test label 的 model selection；
- 预先冻结的默认或 inner-validation tuning budget；
- 恰好 $k$ 个原始特征与确定性 tie rule；
- per-fold recall@$k$、exact recovery、selected indices 和 failure；
- 同一 raw no-gate post-selection refit；
- config、seed、environment、runtime 和 artifact hashes。

方法自身的 native predictor 指标只能作为 secondary diagnostic，不能替代 common refit。

### B3：高维 claim

“高维最好”是待验证目标，不是实验设计约束。正式合同必须在看结果前定义：

- primary high-dimensional range，例如 $p\ge512$；
- macro recovery 的聚合单位；
- multiple dataset seeds；
- paired uncertainty / decision rule；
- 每个 task 和 dimension 的完整表格；
- 真实特征最小 score 与最大 noise score 的 margin。

即使 A 的总 macro 最高，也不能用 XOR 的优势掩盖 Ring、DAG 或某个高维单元的失败。

### B4：与机制链的复用边界

进入 B 时，M 已经完成或按预注册规则关闭。B 使用 M 冻结下来的方法和 score/readout 决定，不再承担发现机制的任务：

- raw A 始终是 mandatory primary row；
- 若 M4 形成并通过独立验证的 dynamic no-gate 方法，它只能作为额外 row，并在 B 合同中预先冻结；
- M2 logger 可以保留作 provenance，但 B 不再用它选择 score、readout 或算法；
- benchmark 结果不能反向重开 M、调整 $C$ 路径或改 score；
- dynamic score intervention 不可临时插入已经冻结的 raw benchmark。

## 5. Ring 表示链 R

v5 已冻结并完成隔离实现与非证据 smoke，但正式运行按用户决定放在当前队列最后。

v5 比较：

1. Raw：$[r_j]$；
2. Duplicate-linear：$[r_j,r_j]$；
3. Local-quadratic：$[r_j,\operatorname{standardize}(r_j^2)]$。

三者始终保留一个原始特征对应一个有效 gate，$g_j=0$ 时整个 parent block 删除。Duplicate-linear 用来区分平方信息与额外参数/优化几何。

v5 只回答 representation 是否改善 Ring support。它不能：

- 证明 gate 优于 NN baselines；
- 证明 Taylor/OBD score 更好；
- 替代动态 score 实验；
- 把 A+quadratic 的收益归因于 raw A；
- 根据 Ring test 结果修改平方通道或 endpoint。

若 v5 通过冻结 decision rule，才另写 follow-up 合同，在 Ring+XOR、Ring+XOR+Sum 和新高维 seeds 上确认；raw A 与 A+quadratic 始终分开报告。

## 6. 量化任务

SliceGPT、QuaRot、SpinQuant 和 FlatQuant 的 primary-source 阅读已经完成。当前只保留：

- function-equivalent rotation/scaling 的统一数学骨架；
- fixed、data-aware 和 learned transform 的区别；
- SpinQuant 作为较成熟 learned-rotation 路线的理解；
- 与 raw-feature identity 和 Top-$k$ deletion 的边界。

本路线图不授权量化复现，也不把 rotation、uniformization 或 inverse RatioNorm 并入 GRN-FS。

## 7. 新的执行顺序

1. **已完成 M1 审阅、实现与正式结果门：** v4 的合同、隔离 runner、tests、来源校验、非证据 smoke、正式 24-checkpoint audit 与结果审计全部完成。
2. **已完成并关闭 M2：** 24/24 arms 与 2400/2400 epoch rows 成功，24/24 final states 复现 v2；Ring 没有稳定窗口，不重跑、不调 beta 或重新选窗口。
3. **现在只决定 M3 的最小必要补充：** M2 使用 fold-specific fixed $C$，仍不回答改变 $C$ 的机制作用；若保留 M3，则另写并冻结 dense-$C$ 观察合同，不得让 score 干预训练，也不得使用 test label 选择 readout。
4. **若 M3 被保留，再单独实现与授权：** 依次经过隔离实现、tests、smoke、manifest、separate formal-run approval 和结果审计；否则明确记录关闭理由。
5. **保持 M4 关闭：** M2 即使观察到正信号也不会自动授权 intervention；任何重开都需要新的目标、变量、更新与删除合同以及用户明确决定。
6. **补齐 M5 并冻结机制结论：** 写清 A/D 静态等价与 finite-step dynamics，形成会议机制链的最终 method/score/readout 边界。
7. **M 完成后才写 B：** 冻结 matched multi-task/high-dimensional benchmark 的数据、fold、方法、调参预算、指标和高维 decision rule。
8. **实现并执行 B：** 依次经过隔离实现、tests、smoke、manifest、separate formal-run approval 和结果审计；不根据 benchmark 结果重开 M。
9. **B 完成后最后执行 R：** 保持已冻结 v5 的 24 条新训练轨迹和 separate run approval；不因 M/B 结果修改合同。
10. **任何 expansion follow-up 都重新预注册：** 只有 v5 gate 通过后才进入复合任务和高维确认。

## 8. 当前停止线

v4 已完成正式运行与结果审计；M2 只观察实现不改变该结果，M4 仍关闭。当前仍禁止：

- 重跑或调节 v4，以及在未单独批准前运行 M2 formal、matched benchmark、dense trajectory 或 dynamic pruning；
- 将动态 score 塞进当前 A 的 $C$、RatioNorm prox 或 ADMM coordinate；
- 把 direct-column norm、Taylor、momentum 和 effective gate 混称为同一 score；
- 修改或重跑冻结 v1/v2/v3；
- 提前运行或修改已冻结 v5；
- 从旧 benchmark summaries 声称 A 在 NN-based 或高维方法中最好；
- 把 feature expansion 当作 raw gate 优势；
- 启动医学影像、量化复现或论文重写。

每一个新 run 仍必须经过：确切合同 review/freeze、隔离实现、测试与 smoke、manifest pending row、单独 formal-run approval、artifact audit。

## 9. 下次会议可交付的结构

会议包按四页组织：

1. **方法底座：** frozen A 的唯一数学定义与当前 claim boundary；
2. **会议机制：** effective-column identity、fixed deletion score 设计、动态 score 尚缺的证据；
3. **结果确认：** matched multi-task/high-dimensional benchmark 合同，而不是旧表拼接；
4. **独立支线：** v5 Ring representation 和量化阅读，均不冒充主方法证据。

这样下次讨论能够明确区分“已经证明”“已经实验”“已写合同”“条件性候选”和“尚未授权”。
