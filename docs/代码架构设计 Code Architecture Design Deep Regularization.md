# 代码架构设计 Deep Regularization

## 单轮合成扩样研究入口

本研究保留真实核心L、独立X生成器、仅由L选出的冻结Y教师及各学生的职责边界。生成器一次产生16n的池，4n使用前缀；原条件Y与仅X教师伪标签分别保存。教师概率来自离散转移的状态边缘传播，不能直接读取带真实Y的去噪softmax。各学生从同族共同预热/优化器出发，只在辅助目标上分支，原gate、ADMM与A|g|不变。

[研究合同及纵向流程图](<高维单轮合成扩样 研究计划.md>)定义数据/目标/资源边界；[暂停快照](<记录 Records/研究记录 Research Record/2026-12-24 2048维单轮合成扩样初步结果.md>)只反映已完成的共同Fold。

2026年11月29日。以开发分支的当前源码为准，主路径是 512 维 XOR 与 Ring 的 Auto Poly 排名。目标是在同一数据折上比较特征评分，每个原始输入列交付一个分数。文件和调用方见 [代码结构设计](<代码结构设计 Code Structure Design Deep Regularization.md>)，方法候选与实验判读见 [研究计划](<研究计划 Research Plan Deep Regularization.md>)。

## 总体流程

```mermaid
flowchart TD
    CASE["同一数据实例、列置换与外层折"] --> TRAIN["该折训练行 X 与 y"]
    CASE --> TRUTH["真实相关列与评价预算 k"]
    subgraph FIT["选择器训练"]
        TRAIN --> CAL["稠密 warm-up 校准正则 C"]
        TRAIN --> MODEL["门控 MLP 与 ADMM 更新"]
        CAL -->|"冻结档位取 C"| MODEL
        MODEL --> WEIGHTS["终点参数 g 与首层 W"]
        MODEL --> DIAG["训练诊断 Z、残差、ρ"]
    end
    WEIGHTS --> SCORE["每个原始列一个分数 A_j × abs(g_j)"]
    SCORE --> RANK["直接降序的完整排名"]
    RANK --> EVAL["按数据折计算 Recall@k"]
    TRUTH --> EVAL
    EVAL --> REPORT["配对汇总与实验看板"]
    DIAG --> REPORT
```

训练软阈值作用在 $Z$ 更新。终点排名从 $g$ 和 $W$ 计算 $A_j|g_j|$。真实支持集和 $k$ 进入排名评价，开发集可以用该指标选配置。每折的训练调用只接收其训练行与标签。

## 关键变量与状态归属

| 变量 | 形状与意义 | 来源和用途 |
| --- | --- | --- |
| $x_n$、$y_n$ | 一条样本的 $d$ 维原始特征与类别 | 每折用训练行拟合预处理。下文前向公式中的 $x_n$ 均为标准化后输入 |
| $g$ | $\mathbb R^d$，可训练的带符号共享 gate | `GatedMLP.gate` 跨样本与类别共享。线性与自身平方也共享同一个 $g_j$ |
| $W^{\rm lin}$、$W^{\rm sq}$ | 线性与平方支路首层权重，各为 $H\times d$ | `layers.1.weight` 和平方模式才有的 `square_weight`。$H$ 是第一隐藏层宽度 |
| $A_j$ | 一个原始特征对应的非负权重范数 | `input_column_norms` 从首层权重计算。训练中调阈值，终点衡量 gate 对应的权重幅度 |
| $z$、$u$ | 各为 $\mathbb R^d$，稀疏辅助副本和缩放对偶变量 | `state["z"]`、`state["dual"]`。进入一致性项、软阈值和残差诊断 |
| $C$、$\rho$ | 每折正则强度与 ADMM 增广系数 | `config.penalty` 与 `state["rho"]`。该折训练固定 $C$，$\rho$ 随残差更新 |
| $v_j$、$T_j$ | 某轮进入训练软阈值的中心与阈值 | 主路径以 $v_j=g_j+u_j$ 入近端。$T_j$ 用该轮的 $C$、$A_j$ 和 $\rho$ 计算 |
| $q_j$、$a_j$ | $q_j=A_jg_j$ 为带符号有效幅度，$a_j=\lvert q_j\rvert$ 为非负幅度 | 沿用候选二记号。主路径终点排序用 $a_j$，候选二训练坐标另见研究计划 |
| $\mathcal S^\star$、$k$ | 已知相关列集合及其大小 | 合成 benchmark 提供。前 $k$ 的命中数除以 $k$ 得到 Recall@k |

`mode="column_norm"` 指原训练模式。此模式下 `fit_ranking` 返回的 `scores["ranking"]` 为 $A+10^{-8}$，而 Auto Poly 的最终排名另用 `mode="column_norm_gate"` 计算 $A|g|$。两次调用的模式名、时间点和消费者都写在实验记录里。 [训练状态](<../src/deep_regularization/feature_selection.py#L271>) · [权重范数与评分](<../src/deep_regularization/feature_scores.py#L66>) · [Auto Poly 终点读出](<../studies/feature_ranking/ranking_auto_polynomial.py#L63>)

## 输入基底与一个原始列一个分数

单条样本乘 gate 后仍为 $d$ 维。首层计算 $W^{\rm lin}(x\odot g)+b$，输出 $H$ 维隐层，每个权重列对应一个原始输入特征。标准化统计量来自训练折。以下公式写确定性前向，训练时按现有配置使用 dropout。$w_{hj}$ 表示线性第一层第 $h$ 行、第 $j$ 列，$\ell_h=\sum_j w_{hj}x_jg_j$。

| 训练基底 | 第一层增加的项 | $A_j$ |
| --- | --- | --- |
| `linear` | 线性支路 | $\lVert W^{\rm lin}_{:,j}\rVert_2$ |
| `square` | $W^{\rm sq}((x^2-\overline{x^2}_{\rm train})\odot g)$ | $\sqrt{\lVert W^{\rm lin}_{:,j}\rVert_2^2+\lVert W^{\rm sq}_{:,j}\rVert_2^2}$ |
| `cross` | 每个隐藏单元加 $\sum_{i<j} (w_{hi}x_ig_i)(w_{hj}x_jg_j)$ | 对本列线性权重和涉及本列的交叉系数取联合 L2 范数，本列 $g_j$ 提到范数外 |

交叉组用 $\tfrac12[\ell_h^2-\sum_j(w_{hj}x_jg_j)^2]$ 算一次每对异列乘积。减掉的对角线项是自身平方，$\tfrac12$ 消去两次计数。模型共享每对父列的线性权重与 gate。对原始列 $j$，代码使用

$$A_j^2=\sum_h w_{hj}^2\left(1+\sum_{i\ne j}(w_{hi}g_i)^2\right).$$

每个交叉项纳入两个父列各自的范数。三种基底都交付 $d$ 个原始列分数，平方与交叉在当前实验分别运行。当前 Ring 的标签取决于两个真特征到中心的平方距离，这给出了优先检查自身平方的理由。实际排序差异由同折实验统计。 [前向](<../src/deep_regularization/feature_selection.py#L45>) · [范数](<../src/deep_regularization/feature_scores.py#L66>) · [Ring 生成器](<../src/deep_regularization/feature_selection_data.py#L31>)

512 维先导提供两个可选调节量。`residual_gain` 将首层投影及 Mish 后的隐层 $h$ 送入 $h+\alpha F(h)$，其中 $F$ 复用现有第二隐层。所有输入路径先过原始列 gate，仍从同一首层定义 $A_j$。`square_decay_multiplier` 只改变平方支路权重的优化器衰减，用训练折的平方支路和线性支路响应范数比检查实际作用。两个选项沿用原来的训练阈值与终点评分公式。[配对实验入口](<../studies/feature_ranking/ranking_backbone_pilot.py>)

### 已运行的条件 Flow Matching 32 通道基线

这是 1024 维条件标签去噪实验的输入路径。$B$ 为 batch 大小。

```mermaid
flowchart TD
    X["原始 X：B × 1024"] --> S["每列 1 个原值 + 7 个高斯基：B × 1024 × 8"]
    T["Flow 时间 t：B × 1"] --> TB["4 个时间基：B × 4"]
    S --> P["同一列内做外积：B × 1024 × 32"]
    TB --> P
    P --> G["每列 32 个通道共乘一个 gate"]
    G --> F["展平：B × 32768"]
    F --> Z["拼接：B × 32785"]
    T --> TE["16 维全局时间编码"]
    TE --> Z
    Y["带噪 Y_t：B × 1"] --> Z
    Z --> H["首层投影：32785 → 128"]
    H --> O["MLP 预测干净 Y"]
    H -->|"取首层权重"| A["每列的 128 × 32 权重块取范数 A_j"]
    A --> R["每个原始特征一个分数 A_j × abs(g_j)"]
```

每个原始标量 $x_j$ 经过固定的非线性展开，得到 $x_j$ 本身和 7 个高斯基响应。每个样本有一个 Flow 时间 $t$，映射成 4 个时间基值。同一列的 8 个空间值与这 4 个时间值逐一相乘，得到 $8\times4=32$ 个值。标准化后的带噪 $Y_t$ 和独立的 16 维 Fourier 时间编码在展平后拼接。

首层宽度为 128，权重矩阵为 $128\times32785$。它在这里才混合不同原始列的信息。将首层对应原始 $X$ 的部分恢复成 $128\times1024\times32$，对第 $j$ 列的 $128\times32$ 权重块取 Frobenius 范数 $A_j$。输入有 1024 个 gate，训练结束仍只导出 1024 个原始列分数。[32 通道冻结实现](https://github.com/DreamSoul-AI/Deep-Regularization/blob/4dd00c96310dd28203fdfb03450178fe3416c390/docs/ours-vs-lasso/flow-dimension-dag/source/numerical/conditional_flow.py#L21-L69)

升到 64 通道时可保持 4 个时间基，只把空间基从 8 增至 16。这会增加每列的编码宽度，并让首层来自 $X$ 的权重从 4,194,304 增到 8,388,608。Gate 数和排名分数数仍均为 1024。

先拼 X 与带噪 Y 再做逐列独立 grouped linear 的更新方案见 [条件输入与时间编码](<代码架构设计 Code Architecture Design Deep Regularization 条件输入与时间编码.md>)。

## 训练与终点读出

```mermaid
sequenceDiagram
    participant S as Auto Poly 实验
    participant F as fit_ranking
    participant R as 终点评分
    S->>F: 同一折训练行，校准调用
    F-->>S: 首轮近端中心 v、权重尺度和初始 rho
    S->>S: 生成 C 网格，取开发集已冻结的档位
    S->>F: 同一训练折、基底、初始化和该档 C
    loop 每个 ADMM epoch
        F->>F: 用分类损失与一致性项更新 W 和 g
        F->>F: 软阈值和比值缩放更新 z，再更新 u
    end
    F-->>S: 终点模型状态和训练诊断
    S->>R: 终点状态，apply_soft=false
    R-->>S: 原始列分数和降序 Top-k
```

### 模型更新

先稠密 warm-up，再用 Adam 按 batch 更新 $W,g$。主路径的增广损失为 $\mathcal L_{\rm cls}+\tfrac{\rho}{2}\lVert g-z+u\rVert_2^2$。二分类是一维 logit 的 BCE，多分类用交叉熵。每个 ADMM epoch 开头以当时的权重算阈值尺度 $A_j+10^{-8}$，模型步后用更新过的 $g$ 构造近端中心。

可选的 `warmup_feature_dropout` 只影响稠密阶段，切换到 ADMM 时恢复原训练的 feature dropout。可选的 `penalty_ramp_epochs` 只改变 ADMM 前段的每轮 $C$，阈值与比值缩放均使用这一轮的 $C$。终点打分函数保持上述口径。[先导证据与复跑](<记录 Records/研究记录 Research Record/2026-11-30 512维 原始输入 gate 训练对照.md>)

### 辅助更新

令 $T_j=\operatorname{clip}\!\left(C/(A_j+10^{-8}),10^{-8},0.5\right)/\rho$，先计算 $\tilde z_j=\operatorname{sign}(v_j)\max(|v_j|-T_j,0)$。有足够非零量时再按旧协议作整向量的比值缩放 $z=\tau\tilde z$，随后更新 $u\gets u+g-z$。原始残差与对偶残差驱动 $\rho$ 调整。这里保留的是历史 shrink-plus-cubic 更新，精确比值近端的求解器另见候选实现。

### 终点排名

`save_readout(state, "column_norm_gate", ..., apply_soft=False)` 从学到的 $g,W$ 算 $a_j$。同分沿用与真值无关的折内输入顺序，导出时还原到原始列编号。稀疏状态从 `active_z` 和残差检查。 [训练循环](<../src/deep_regularization/feature_selection.py#L180>) · [评分接口](<../studies/feature_ranking/ranking_fixed_threshold.py#L19>)

| 配置项 | 作用位置 | 当前 Auto Poly |
| --- | --- | --- |
| `prox_input` | 训练软阈值的左侧输入。历史消融另试 $A(g+u)$ 或选定的 score | `default`，即 $g+u$ |
| `threshold_rule` | 训练软阈值的右侧公式。历史 `uniform` 条件用统一尺度，具体配置见该消融记录 | `adaptive`，用 $C/(A_j+10^{-8})$ 经截取后除以 $\rho$ |
| `fit_ranking(..., soft_threshold=...)` | 训练中是否在比值更新前做软阈值 | `True` |
| `save_readout(..., apply_soft=...)` | 训后导出连续分数，或按历史口径再次过软阈值 | `False`，直接按 $A_j\lvert g_j\rvert$ 排名 |

把 $A(g+u)$ 放进历史近端输入和把 $Ag$ 写进模型一致性项，是两种训练干预。后一种会通过一致性项改变 $W$ 的梯度。 [训练左、右侧消融](<../studies/feature_ranking/ranking_fixed_threshold.py>) · [有效幅度坐标](<../src/deep_regularization/global_gate_admm.py#L137>)

## 替代的评分与训练坐标

候选一的一阶与二阶读出以样本任务损失 $\ell_n$ 为对象。令 $t_{nj}=g_j\,\partial\ell_n/\partial g_j$，实现先跨样本分别聚合 $m_{1j}=\operatorname{mean}_n(t_{nj})$ 和 $m_{2j}=\operatorname{mean}_n(t_{nj}^2)$。一阶、纯二阶、一阶加二阶的带符号值分别为 $-m_{1j}$、$\tfrac12m_{2j}$、$-m_{1j}+\tfrac12m_{2j}$，在终点读出时取绝对值。是否乘 $A$ 单独记录。评分使用 eval 模式下的任务损失和选定训练样本。作为训练尺度时使用脱离梯度的非负量。 [逐样本梯度与评分](<../src/deep_regularization/feature_scores.py#L17>)

同一模型可以同时导出 $|g|$、$A|g|$ 与 Taylor 分数用于配对比较。以 $g$、逐样本 $G$ 或 LassoNet skip 矩阵为坐标时，辅助状态的形状由训练坐标决定。 [训练坐标实验](<../src/deep_regularization/global_gate_admm.py#L108>) · [层级 ADMM](<../src/deep_regularization/hierarchical_admm.py#L63>)

| 其他方法的变量 | 形状或职责 |
| --- | --- |
| $G$ | $n_{\rm train}\times d$ 的训练样本 gate 表。每行对应一个训练样本 ID。全局读出可从逐列平均幅度或局部删除损失聚合 |
| $B$、$M$ | LassoNet 的 skip 权重为输出维度乘输入维度的矩阵 $B$。$M$ 控制首层权重列的最大幅度与 skip 列 L2 范数的层级约束 |
| $Z$、$P$、$T$ | 层级 ADMM 的稀疏 skip 副本、层级 skip 副本及层级首层权重副本。此处 $T$ 是矩阵副本，主路径的 $T_j$ 是训练阈值 |
| $\lambda$、$\beta_j$ | $\lambda$ 是 LassoNet 和 LassoFlexNet 的路径强度。原生 LassoNet 用首次退出的 $\lambda$ 排名，本地二分类 LassoFlexNet 用所选模型的 skip 系数幅度 $\lvert\beta_j\rvert$ 排名 |

## 结果可追溯性

| 比较条件 | 从哪里核对 |
| --- | --- |
| 同一数据行、标签、外层折、输入置换与真值 | 用 `generate_cases` 与 `data_sha256` 逐折核对。逐折训练记录用置换后的列编号表示支持位置 |
| 同一训练协议 | 核对模型 seed、基底、配置、每折 $C$、初始 $\rho$、阈值规则及源码哈希 |
| 同一排名口径 | 现行 Auto Poly 在 manifest 和逐折记录标记 `ranking_readout="raw"`。报告核对 $d$ 个有限分数与 Top-k |
| 保存到哪一步 | 折结果和报告有独立保存点。逐折 JSON 保存分数与配置，外部 LassoNet 保存退出路径。需要同模型复算时使用实际留存的参数或原始分数 |

原始列的 Ring 确认集核对过同模型的两种读出。额外使用软阈值时，30 折中有 13 折的前二输出发生变化，平均 Recall@2 都是 43.33%。平方与交叉旧报告保留阈值后读出。当前原始评分入口已在一个 Ring 折的平方与交叉组逐分数核验，完整多种子对照待补。 [历史 Auto Poly 及口径更正](<记录 Records/研究记录 Research Record/2026-11-29 512维 Auto Poly 排名.md>) · [实验看板](<实验看板 Deep Regularization.md>)

日常复核命令由 [特征排序实验入口](<../studies/feature_ranking/README.md>) 维护，其中的 `verify_baseline_evidence` 可在已有证据上校验排名与统计。
