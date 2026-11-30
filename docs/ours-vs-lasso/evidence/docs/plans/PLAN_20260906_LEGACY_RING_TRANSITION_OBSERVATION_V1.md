# 旧版 Ring 晚期恢复：定点轨迹观测合同

> 后续清理说明：本文保留当时的检查结论和命令。用户已在 2026-10-27 清理中删除根目录的旧测试；涉及这些已删除文件的命令不再能直接在当前检出目录重放。

日期：2026-09-06。ID：`LEGACY-RING-TRANSITION-OBS-V1-20260906`。

关闭更新（2026-09-07）：已用完两条件、四条 GPU 轨迹预算；最终为 `partial_observation_failed`，不能称全部检查通过。score 的历史行为、250 epoch / 11 边界无干扰和 1400 minibatch 重放通过；uniform 参考历史行为通过，但新进程续行的 reference 初始化 CUDA RNG 为空、observed 为一个设备状态，严格边界检查失败，详细轨迹原地隔离。虽然随后全部训练状态和终点相同，也不豁免该失败、不继续重放、不补跑。已仅用通过全套检查的 score 完成固定窗口分解：原始真实聚合下降、噪声下降更多；有效幅值的增强主要落在真实平方项的权重尺度增长。见[结果审计](../analysis/LEGACY_RING_TRANSITION_RESULT_AUDIT_20260907.md)。以下批准、续行与实现描述保留为时间线记录，不构成新的运行授权。

运行更新（2026-09-07）：用户明确批准 GPU 重现，并追踪拆解真实特征变强、噪声下降及各类展开项贡献。本合同以已通过实现审计的数值设置冻结执行：最多两条件 × reference/observed；历史行为或观察无干扰检查失败即按原规则停止，不改变容差、seed、C 或算法。正式 attempt：`results/ablation/legacy_ring_transition_v1_20260907_103753/`。以下 2026-09-06 的“未批准/未运行”描述保留为当时状态；本更新仅授权这一个正式 attempt，不重开其它分支。

状态：`candidate / v1 implementation-approved`。用户于 2026-09-06 同意下一步实现记录器与无干扰检查；本文作为这一步的实现范围。允许纯张量测试，以及小型随机标签数据的非证据 GPU 检查；不启动正式 Ring 运行。它不修改当前有效 gate 方法，不授权重跑已关闭的 M2/M4 等分支。正式 GPU 运行须在实现与检查通过后单独确认。

实现进度：记录器、隔离入口与离线分解已完成；30 项新增检查、22 项既有数学检查和 17 项非训练回归通过，小型 GPU 落盘/无干扰检查通过。见[实现审计](../analysis/LEGACY_RING_TRANSITION_OBSERVER_IMPLEMENTATION_AUDIT_20260906.md)。正式 Ring 历史行为匹配和 250 epoch 轨迹仍未运行，不能把 smoke 当作旧成功重现。

执行核对修复（2026-09-07）：score 的 reference/observed 已完成，历史锚点和 250 个 epoch、11 个边界的状态一致性通过；原始 `failure.json` 记录离线 Adam 动量重放的一坐标偏差 `2.3469328880310059e-07`。已定位为核对程序用乘加重算 `exp_avg`，而安装版 Adam 使用 `lerp_`，浮点运算顺序不同。只将离线核对改为实际 `lerp_` / `mul_` / `addcmul_` 顺序；容差仍为 atol=2e-7、rtol=2e-6，训练和观察源码不变。保留原始 config/failure，先只读复核完整 score 载荷；仅当全部通过，使用 `experiments/utils/resume_legacy_ring_after_replay_fix.py` 启动尚未运行的 uniform 配对，不重跑已完成轨迹，不增加科学条件或预算。这是验证器修复与未启动工作续行，不是失败后调参重试。

## 1. 要回答的一个问题

旧版 Ring 中，真实特征原本落后，后来进入最终 Top-2。这次沿着这条已经发生过的成功路径，检查优势究竟在何处形成：真实特征的聚合幅值上升、错误特征的聚合幅值下降，还是两者共同作用；再追踪这一变化来自哪些展开项，以及它与监督更新、score 阈值和后续 ADMM 反馈的时序关系。

先观察旧成功路径及其移除 score 的匹配对照，不先修改当前方法，也不继续扩大理论推导或 benchmark。观察能定位下一次干预应改变什么，但不预先承诺能凭两条轨迹完成全部因果归因。

## 2. 现有记录已经告诉了什么

主证据是 2026-07-14 阶梯实验的指定 Ring fold：命令参数 `--only-fold 1`，保存的 `fold=0`，训练 seed 为 1051。两条运行仅切换旧阈值中的外部 score；数据、模型、预算及读出设置相同。[S1–S4]

下表的恢复率是原始父特征的 `parent_weight_sum` recall@2；括号内为真实特征 0、1 的父特征排名。阶段按 1 开始计数，旧 JSON 的 `phase` 按 0 开始。

| 阶段末 / 累计 epoch | C | 保留 score：恢复率（排名） | 移除 score：恢复率（排名） | z 的精确非零数：保留 / 移除 |
|---|---|---|---|---|
| 1 / 50 | 0.1 | 0（71，98） | 0（124，83） | 8384 / 8384 |
| 2 / 100 | 0.2 | 0（18，94） | 0（124，74） | 8381 / 8384 |
| 3 / 150 | 0.5 | 0（35，13） | 0（124，59） | 925 / 8384 |
| 4 / 200 | 1.0 | 1（2，1） | 0（102，28） | 29 / 8384 |
| 5 / 250 | 2.0 | 1（2，1） | 0（30，50） | 2 / 8 |

关键窗口是第 3、4 阶段，但不能把阶段变化等同于单独改变 C 的效果：训练时间、继承的网络状态、阶段重置也同时存在。

终点保留 score 的测试 AUROC 为 0.997131，移除 score 为 0.462708；这只是辅助预测证据。保留 score 的原始父特征聚合、真实有效幅值聚合及 max 聚合均完整恢复，而只用线性项的读出恢复率为 0。因此，现有成功并非仅由某一种终点聚合碰巧产生；但尚不能判断是平方项还是交叉项起主要作用。两条运行的原始 gate 最终都仍有 8384 个精确非零值，不能把 z 的稀疏当作 gate 已被写成零。[S2、S3]

两份 JSONL 各只有 2 条完整 fold 结果（XOR、Ring），并不是逐 epoch 检查点。已核查的正式 JSON/JSONL 没有完整 gate、权重、缓存 score、z/u 或 Adam 状态。源码在内存中使用这些状态，但主结果没有将它们序列化。[S2–S6] 因而不能从现有文件直接重建第 150 到 200 轮的训练，也不能从不存在的第 150 轮 checkpoint 启动。

补充范围证据来自旧 Run8 的六折 `warmup0`：五阶段平均父特征恢复率为 0、0、0.1667、0.8333、0.8333。[S7] 它说明晚期改善不限于主配对中的一条记录；其中同 fold 的支持轨迹与主成功运行重合，不作为独立重复证据。旧 single-C 的预算少于多阶段，不用于证明 C 调度的独立作用。

## 3. 只保留两个科学比较条件

| 条件 | 唯一切换 | 用途 |
|---|---|---|
| 旧 score | `uniform_penalty=False`；每轮开始缓存第一层列范数 score | 重现已有成功路径并定位恢复过程 |
| 旧 uniform | `uniform_penalty=True`；阈值不使用外部 score | 检查缺少这条旧反馈路径时，在哪一步发生分叉 |

共同设置沿用指定历史配对，不重新调参：[S4–S6]

- Ring，1000 样本，128 原始特征，真实支持 {0,1}；数据 seed 42；六折 `StratifiedKFold(shuffle=True, random_state=42)` 的 fold 0，训练 seed 1051。
- 使用原 `generate_dataset` 和原预处理顺序：全体原始 X 做 z-score，再做 `PolynomialFeatures(degree=2, include_bias=False)`，得到 8384 项，然后分 fold。此全数据标准化不符合新 matched benchmark 的 train-only 原则；这里保留它以追溯旧现象，结果不得进入干净 benchmark 表，也不得静默改成另一条数据路径。
- 普通 `GatedFeatureSelectionMLP`，两层隐藏层、宽 32、Mish，dropout 0.043，feature dropout 0；无列归一化、无 WeightNorm，原始 gate 全 1。
- C = [0.1,0.2,0.5,1,2]，每阶段 50 个 ADMM epoch，共 250；warm-up 为 0。学习率 0.005，batch size 64，每轮一次完整 minibatch 遍历；rho 固定 200。
- Adam；非 gate 参数 weight decay 0.001，gate 参数 weight decay 0。实现审计要保存所有解析后的参数组及实际 Adam 默认值，不仅抄 CLI；不得换成 AdamW。
- 阶段之间保留网络和 gate，重置 Adam、z/u；无剪枝、无 z 写回、无 gate 重置或 reweight，无自适应 C/rho、无维数缩放。
- `ratio_norm_update="current"`，`score_update_mode="epoch"`，`admm_weighted_gate=False`，`min_z_support=0`。保留旧顺序收缩与公共 cubic rescale，不替换成当前 canonical prox。
- 主读出始终是旧 `parent_weight_sum`。不按真值选择 checkpoint、C、窗口或聚合规则；旧 `phase_best_k` 不是这里的父特征恢复指标。
- GPU 顺序执行，保存设备和运行环境；没有可用 GPU 时停止，不自动退回 CPU。

**预算上限为两种条件、最多四条完整训练轨迹。** 每个条件先运行关闭详细观察的 reference，再运行打开观察的配对副本；后一份用于证明记录器不干扰训练，不算新增科学条件或独立重复样本。总上限 1000 个 ADMM epoch，不加入六折重跑、额外 seed 或 C 扫描。reference 不通过历史行为核对时，停止该条件的后续观测。

本次 score 开关既改变阈值的整体量级，也改变各坐标的相对压力。两条件比较不能单独识别“尺度大小”“相对加权”“动态更新”各自的因果贡献；本轮记录这些量的分布，为后续有针对性的单因素干预提供依据。

## 4. 沿着同一条更新链记录什么

为了不混淆旧代码名称，记录中用 $s$ 表示存储的原始 gate，用 $a$ 表示当前第一层权重列的真实范数，用 $g=a\odot s$ 表示有效幅值坐标，用 $r$ 表示本轮实际采用的缓存 score。旧模型的约束是 $z=s$，不是当前方法的 $z=g$。

旧 `parent_*_A_times_g` 字段中的 A 是 `feature_scale`；本配对该值为全 1，**不是实际权重列范数**。它不能冒充真实有效 gate 轨迹。新字段要显式区分实际 $a$、缓存 $r$ 与全 1 的约束尺度。[S5、S6]

### 4.1 覆盖全程，密集检查第 3、4 阶段

| 位置 / 频率 | 必须保存 | 目的 |
|---|---|---|
| 初始化、全部五个阶段开始与结束 | 完整 model、optimizer、z/u、RNG 状态；阶段重置前后分开标记；数据、split、展开 powers 的身份 | 确认继承与重置，保留可复核检查点 |
| 每个 epoch，1–250 | 全 8384 坐标的 $s,a,g,r$，神经块前后状态；实际收缩中心、阈值、收缩后向量、公共 rescale、z/u 前后值，C/rho | 找到排名变化发生在神经更新、收缩还是后续反馈；重建全部 128 个父特征 |
| 每个 minibatch，epoch 101–200 | 更新前后全坐标 $s,a,g$，原始 gate 梯度、解析增广梯度、gate Adam moments/step 与实际参数增量；第一层列梯度范数及其与列权重的内积 | 区分原始 gate 变化、权重尺度变化、监督梯度与求解器压力 |
| 每轮完整性摘要 | 模型、优化器、z/u、RNG 和批次顺序摘要；已记录字段数、有限性、运行耗时 | 与 reference 比较，检查记录器没有改变训练 |

主解释窗口预先固定为 epoch 100→150 和 150→200，另报 0→250 全程概览和 200→250 保持情况。没有合法历史 checkpoint，必须从初始化完成前两阶段；不得把新的随机状态叫作旧阶段 3 的起点。

所有坐标都记录，不只保存事后选出的“最好例子”。不按真值提前停止训练；阶段末预测沿用旧协议，额外诊断仅对保存状态离线计算。全梯度矩阵不在每个 minibatch 重复落盘，以控制体积；完整状态在固定边界保存。

### 4.2 把一次更新的先后关系写进字段

对于旧 score 条件，每轮在神经块前取得 $r_j=\|w_j\|_2+10^{-8}$；uniform 条件的实际阈值分母为 1，仍另存真实列范数供观察。记录必须区分缓存时刻与神经块结束后的 $a$。

随后按原源码执行神经块、收缩与对偶更新。保存实际数值，不只保存理论上的简化式：

$$
v=s_{\mathrm{post}}+u_{\mathrm{pre}},\qquad
t_j=\frac{\max(C/r_j,10^{-8})}{\rho},\qquad
h=\operatorname{ST}(v,t),\qquad
z_{\mathrm{new}}=\tau h,\qquad
u_{\mathrm{new}}=u_{\mathrm{pre}}+s_{\mathrm{post}}-z_{\mathrm{new}}.
$$

uniform 的上式 $r_j$ 取 1。$\tau$ 按旧 `current` 分支的 safe-norm、cubic 解及退化分支原样取得；不能另实现一个近似值作为“实际 z”。同时记录下一轮的共识目标 $z_{\mathrm{new}}-u_{\mathrm{new}}$。阶段重置会截断这条连续反馈，必须单独处理。

此普通、无界、单拷贝 gate 设置中，minibatch 的解析增广梯度是 $\rho(s-z+u)$。监督 gate 梯度由现有 backward 后的原始梯度减去该项重建；不再额外 forward/backward。这是浮点差分重建量，测试须覆盖强相消情形，并记录两项量级及精度风险；若差分低于可靠精度，不以其符号归因，保留实际参数移动作为可观察事实。第一层权重的原始梯度不含此 s-only 增广项，Adam 内部 weight decay 单列，不误叫作监督信号。

原始梯度的分解不等于 Adam 参数增量的线性分解。因而同时保存实际 $\Delta s$、$\Delta a$、$\Delta g$ 和 moments，不能仅凭梯度符号断言“监督把 gate 拉高了”。

记录器只复制 detach 状态与既有梯度，不写回参数、不调用随机采样、不额外遍历 DataLoader、不切换 model 模式。真值仅交给离线分析，不能进入训练控制。

## 5. 最后怎样回答“什么在起作用”

主父特征分数保持旧定义。若第 $\ell$ 个展开项的幂次为 $\alpha_{\ell j}$，则

$$
P_j=\sum_\ell \frac{\alpha_{\ell j}}{\sum_i\alpha_{\ell i}}\,|s_\ell|.
$$

线性项和平方项全部归给各自父特征，交叉项各分一半。有效幅值的同式聚合另用 $|a_\ell s_\ell|$ 计算，作为诊断，不替换主指标。

首先画两条原始特征的 $P_0,P_1$ 和最强错误父特征分数。定义 $T=\min(P_0,P_1)$、$N=\max_{j\notin\{0,1\}}P_j$，差距 $D=T-N$。在固定窗口内精确分解

$$
\Delta D=\Delta T-\Delta N.
$$

这直接区分“真实特征的瓶颈分数上升”与“最强错误竞争者分数下降”。报告瓶颈/竞争者身份变化，并同步给出各自固定身份的轨迹，避免把换了竞争者误读成同一特征被压下去。另报除以全体父特征分数总和后的对应变化，区分共同缩放与相对优势；总和为零时标为未定义。

然后把每个父特征的 $P_j$ 精确分为五类贡献：线性项、平方项、两个真实父特征的交叉项、真实与噪声混合交叉项、纯噪声交叉项。五类互斥且穷尽，贡献之和必须还原原分数。只因为某混合项带有真实父特征，不称其为“正确项”；它也可能给错误父特征贡献分数。

最后将这条父特征轨迹与项级 $s,a,r,t,z,u$ 的变化对齐，回答三个相连的问题：

1. 进入 Top-2 前，究竟哪些项已经形成了优势？原始 gate 与有效幅值哪个先出现差距？
2. 这些项在收缩时得到什么相对压力，z 的变化怎样改变下一轮目标？score 开关两条路径从哪里开始分叉？
3. 第四阶段完整恢复主要对应 $\Delta T>0$、$\Delta N<0$，还是二者共同作用？第五阶段是否保持？

报告原始连续数值和贡献，不按事后挑选的百分比门槛宣布某因素“主导”。原始 Top-2 结果照旧报告，另外要求严格正差距才能称作形成优势：计算误差容差固定为 $10^{-6}\max(1,\max_j|P_j|)$；容差以内标记为近并列。初始全 1 gate 的父分数全为 65.5，不能把排序打破并列后偶然选中 {0,1} 记成已学会。

只有时间对齐和代数分解支持时，才能说“改善发生在某一环节”“数值变化主要来自某类贡献”。没有额外干预，不说平方项必要、动态 score 优于固定 score、ADMM 重置必要或当前方法应恢复逐坐标 C。

## 6. 运行前检查与停止规则

已实现[隔离入口](../../experiments/ablation/run_legacy_ring_transition_observation_v1.py)、[记录器](../../experiments/ablation/legacy_ring_transition_observer.py)和检查（原路径 `tests/test_legacy_ring_transition_observer.py`，已删除）。共享旧循环的 hook 默认关闭；去除这些观察块后原函数语法树哈希不变。完整参数、源码身份和检查结果见实现审计；当前有效 gate 数学、计算顺序及历史输出不变。

| 检查 | 通过要求 | 不通过时 |
|---|---|---|
| 记录器数学/顺序测试 | 覆盖符号/零、缓存 score 与当前 norm 不同、uniform、cubic 退化、跨阶段重置、parent 分摊、并列、梯度相减和不可加的 Adam 增量；离线重建与捕获的原数值在预定浮点容差内一致 | 修复记录器，不训练或改旧算法 |
| 历史行为核对 | 每个 reference 的五阶段主 selected 集合、真实排名、z 精确支持数与各自历史文件一致；终点 train/test AUROC 绝对误差各不超过 $10^{-4}$ | 记录 `historical_reproduction_failed`；不换 seed/调参追成功，不将失败当作机制假说被否定 |
| 观察无干扰 | 同条件 reference / observed 的数据、初始化、每轮 model/optimizer/z/u/RNG 和批次顺序摘要一致；终点输出一致 | 标记 `observer_noninterference_failed`，该观测不可用于机制结论 |
| 内容与落盘 | 所有规定 epoch/窗口完整，状态有限，数组维度及 powers 身份一致，可从原始向量重算父分数；阶段状态和预算完整 | 报告缺失与失败，不静默补齐或扩大运行 |

历史核对是预设的**可见行为重现**要求，不是逐参数重现历史权重的证明：历史权重、数据数组哈希和完整环境没有保存。原型实现要保存 Python/NumPy/PyTorch/sklearn/CUDA/cuDNN 版本、GPU、dtype、TF32/确定性开关与源文件身份；不能静默更改后端设置来寻找通过的结果。reference/observed 在同一新环境中验证逐状态一致，与历史行为核对是两件事。

正式运行批准后写入全新的时间戳目录，保存 config/environment/source hashes、两条件四轨迹身份、reference 摘要、观测数组和 schema、固定边界 checkpoints、逐轮 JSONL、结果 JSON、失败记录及一页分析。不得覆盖旧 JSON/JSONL；manifest 由 candidate 更新为带准确产物链接的 diagnostic。中断与恢复须保留原 attempt，不将不同轨迹拼接成一条。

本轮交付的终点是：能用一个固定窗口的数值分解，说明旧 Ring 从未选对到选对的可观察变化，并明确哪些归因还需要干预。若成功路径不能重现，交付复现差异，不凭假设填补轨迹。后续干预、新 seed/六折、当前方法迁移和四任务 warm-up 观察均需新的范围确认。

## 附录：本轮来源与身份

全部为本地源码或既有实验产物，不新增外部文献结论。历史性能与当前保留源码映射分开，不把当前文件哈希冒充 7 月的完整运行源码快照。下表源码哈希是加入观察接口前的基线；接口完成后的哈希另列于实现审计，历史结果文件哈希保持不变。

| 来源 | 路径 / SHA-256 |
|---|---|
| S1 配对汇总 | [July ladder](../../results/ablation/one_vs_two_dual_mechanism_ladder_20260714_205707.json)；`71058c7395998552e0dfe24515a66dc8dc18a27ee4fcd1d888db678859fb8ece` |
| S2 旧 score | [JSON](../../results/ablation/one_vs_two_dual_ladder_legacy_current_score_20260714_205712.json)、[JSONL](../../results/ablation/one_vs_two_dual_ladder_legacy_current_score_20260714_205712.jsonl)；JSON `a50b9216aa2679b64b7298278121ddb6f0a4f4058a3738260b0a718e356c803a` |
| S3 旧 uniform | [JSON](../../results/ablation/one_vs_two_dual_ladder_legacy_current_uniform_20260714_205848.json)、[JSONL](../../results/ablation/one_vs_two_dual_ladder_legacy_current_uniform_20260714_205848.jsonl)；JSON `e8cc7dd7296abb313fb5e932b5cb55e8ef5f92267bebc2307766d2f6bf7527b0` |
| S4 配对入口 | [ladder runner](../../experiments/ablation/run_20260714_one_vs_two_dual_mechanism_ladder.py)；`6f51b501e7bf255ae2f0383764e097665f02723170ee79895b4a645ea97436c8` |
| S5 数据、模型与读出入口 | [legacy runner](../../experiments/ablation/run_multiphase_fixed_c_rho_poly2_only_m128.py)；`ec3d6f1521a8fb4ec651053b4fd6ca2523db222dd23259d0e6ddff709ac6c963`；[生成器](../../src/data.py)、[阶段生命周期及默认参数](../../src/gradual_admm_with_pruning.py) |
| S6 缓存、梯度与收缩顺序 | [训练器](../../src/admm_input_group_wrapper.py)；`483e4c2c85a77ae7fcad6ddebc38f863e3b8ea2510e9f0764d213a84eb1aa31c`；[收缩数学工具](../../src/admm_utils.py) |
| S7 六折历史范围 | [Run8](../../results/ablation/run8_diagnostics_20260510_full_20260510_142920.json)；`f33197d3350fcb1cdcdb030536c03ff4fb481892f20b336caa167256e77b4153`；使用 `warmup0`，不将 single-C 当预算匹配比较 |

当前方法与旧反馈的条件性差异保留在[旧 score 推导](../analysis/LEGACY_SCORE_FEEDBACK_RECOVERY_DERIVATION_20260906.md)，它提供观测量的来源，不替代本次缺失的实验状态。
