# 代码结构设计 Deep Regularization

## 单轮扩样模块

- [`ssl_labels.py`](../src/deep_regularization/ssl_labels.py)：仅X的类别边缘分布、置信目标、全batch masked CE与视图。
- [`ranking_ssl_volume_gpu.py`](../studies/feature_ranking/ranking_ssl_volume_gpu.py)：原数据身份、共同预热、一次生成池、八组配对、Auto、GPU登记及候选保存。固定噪声缓冲区在完整尺寸核原随机值；默认不训练。
- [`report_ssl_volume_gpu.py`](../studies/feature_ranking/report_ssl_volume_gpu.py)：权重/排名/选档复算、共同Fold曲线及缺格报告；完整验收要求864候选齐全。
- `bootstrap_xy_cpu.py`、`ranking_xy_bootstrap_gpu.py`复用既有RetainedX、CUDA更新/保存/登记辅助；`diagnose_xy_bootstrap_pools.py`提供原benchmark标签公式，真值仅作事后诊断。
- [`test_ssl_volume.py`](../tests/test_ssl_volume.py)：概率/采样、教师梯度、空接受、前缀、Z更新节奏、选档/缺格与资源阻断。


2026年11月29日。按开发分支 `93c40dd1` 及本地 Auto Poly 改动核对。模型、实验编排和证据各有入口。训练流程与变量由 [代码架构设计](<代码架构设计 Code Architecture Design Deep Regularization.md>) 定义，研究问题由 [研究计划](<研究计划 Research Plan Deep Regularization.md>) 维护。

## 离散类别 Y 的生成候选

交叉阶段的[`flow_crossed_data.py`](<../studies/feature_ranking/flow_crossed_data.py>)维护数据身份、独立初始化字段及控制名单；[`ranking_flow_crossed_initialization.py`](<../studies/feature_ranking/ranking_flow_crossed_initialization.py>)复用原训练函数编排完整配对、只读对角复用、完整状态和执行进度／失败上下文。真实执行需当前PID共享GPU登记，默认只预检。[通用Ring／XOR诊断](<../studies/feature_ranking/diagnose_flow_crossed_initialization.py>)复用已验干预并锁定共同噪声；[完整报告入口](<../studies/feature_ranking/report_flow_crossed_initialization.py>)要求324选择器／972状态齐全。[无训练契约检查](<../studies/feature_ranking/check_flow_crossed_preparation.py>)已核36数据和默认行为，未验证真实GPU或Ring模型前向。

[`prepare_flow_crossed_initialization.py`](<../studies/feature_ranking/prepare_flow_crossed_initialization.py>)为独立数据／初始化因子的下一阶段生成完整配对清单。只用标准库核现有元信息、权重回执、对角复用和非对角无越数据状态引用，估算工作量与空间；无训练或模型推断路径。研究合同、实际准备与尚未运行验证的GPU／Ring前向范围见[阶段准备](<记录 Records/研究记录 Research Record/2026-12-19 数据与初始化交叉配对阶段准备.md>)。

[`diagnose_flow_label_permutations.py`](<../studies/feature_ranking/diagnose_flow_label_permutations.py>)只加载冻结的XOR标签模型，缓存首层仿射投影并重算指定X列的贡献，保留原行时间、标签噪声和原输出转换。真值／匹配噪声干预与A|g|排名分开保存，不训练或重排。[独立复算](<../studies/feature_ranking/report_flow_label_permutations.py>)从原始置换数组重建噪声余量、标准误、事前判据及“有收益但漏排”分组，另列漏排例原g/A/分数。[诊断记录](<记录 Records/研究记录 Research Record/2026-12-19 XOR真值利用与Gate排名诊断.md>)。

[`ranking_flow_seed_duration.py`](<../studies/feature_ranking/ranking_flow_seed_duration.py>)负责2048维、三个数据／模型seed各六个Fold的原三目标配对，以及锁定6000步所选C后的保留状态续训。`continue_segment`显式接收已有Z/u和优化器，并使用12000步随机序列的后半段；旧训练函数保持原样。保存预热、所选6000和12000完整状态。[独立复算入口](<../studies/feature_ranking/report_flow_seed_duration.py>)逐组检查原始数据与标签公式、实际选C、A|g|名次、终点AdamW计数和首层权重块范数，分开旧seed与新增seed、候选覆盖与实际成绩，输出CSV、PNG及可编辑SVG。[执行边界与恢复范围](<记录 Records/运行记录 Run Record/2026-12-19 2048维18 Fold与延长训练GPU运行.md>)。

离散类别生成候选放在 [`discrete_label_flow.py`](<../src/deep_regularization/discrete_label_flow.py>)，复用现有骨干的 gate 与首层列块评分。[`prepare_discrete_label_comparison.py`](<../studies/feature_ranking/prepare_discrete_label_comparison.py>)只负责读取已保存 Fold 并锁定配对身份。[CPU 契约检查](<../tests/test_discrete_label_flow.py>)覆盖标签路径、梯度、ADMM 接口及仅 X 生成。[训练 runner 和正式配对状态](<记录 Records/研究记录 Research Record/2026-12-19 离散标签生成候选与 Benchmark 接续.md>)单独维护。

[`compare_discrete_label_gpu.py`](<../studies/feature_ranking/compare_discrete_label_gpu.py>)负责 GPU 三目标配对、原 X 预训练的共用状态、各自 Y 预热/Auto C、优化器状态恢复及选中模型。独立随机流分别控制 batch、时间、高斯噪声、源类别、路径混合和整列 dropout。训练 Graph 只捕获前后向，不在捕获时更新优化器；GPU 自检逐参数对照 eager 更新。每档中间 g/A/Z/u 和终点分数写入 JSON，选中权重单独保存。已有文件会报错，当前 runner 不提供断点续跑功能。

[`report_discrete_label_gpu.py`](<../studies/feature_ranking/report_discrete_label_gpu.py>)从原 JSON 重算 Auto 的最小内层验证目标、A|g| 及原始真值列名次，汇总六个 Fold 并输出可编辑 SVG、PNG 和配对 CSV。两种生成模型的单次随机生成准确率与普通 CE 的确定性决策分别解释，不能混成统一下游重训成绩。

[`compare_discrete_label_extended.py`](<../studies/feature_ranking/compare_discrete_label_extended.py>)将同一三目标循环接入真实Covertype和1024/2048维的嵌套噪声扩列。原连续端点的K−1维simplex目标和离散K维后验共用相同输入槽及隐藏骨干。分块验证/生成只降低峰值显存，不抽掉验证或测试样本。Covertype选列后调用既有宽MLP重训入口，读取原初始化并核对batch与dropout流；真实数据没有逐列真值，不调用synthetic的真值Top-2读出。

[`report_discrete_label_extended.py`](<../studies/feature_ranking/report_discrete_label_extended.py>)分开汇总共用下游成绩、生成模型原生输出和synthetic的真值恢复；逐Fold将名次映回原始X1/X2，另列“候选已命中但未被Auto选中”的事后诊断。保存源码/数据指纹、C选择及配对随机流，不用真值改实际C。新任务记录见[Covertype与扩维](<记录 Records/研究记录 Research Record/2026-12-19 Covertype 与扩维离散 Flow.md>)。

[`compare_flow_postwarm_paired.py`](<../studies/feature_ranking/compare_flow_postwarm_paired.py>)专门处理旧预热checkpoint缺失后的严格配对：重建并校验预热点，保存模型及AdamW，比较相同预算C=0与原所选C，并逐参数检查旧终点数值。只回放必需的已选档，旧另两档保持只读。产生的原始模型文件仍在隔离`.tmp`目录，不改变已有驱动的默认候选范围。

[`report_flow_postwarm_paired.py`](<../studies/feature_ranking/report_flow_postwarm_paired.py>)独立按验证值复算候选政策，不调用生产者的选档函数；验证预热优化器step、权重文件及数据合同，再导出阶段/政策/轨迹CSV、模型引用和原始列号。Oracle与实际无真值选档分开，曲线统一采用双真值Top-2的Fold数。[完整配对诊断](<记录 Records/研究记录 Research Record/2026-12-19 2048维预热后配对诊断.md>)。

## G 和 Q 的跨维度对照

[深度与时间编码消融](<../studies/feature_ranking/compare_flow_gq_depth_time.py>)复用 G 和 Q 的构造函数及固定 C 的训练循环。新维度沿用 512 维样本、标签与划分，独立检查列置换。每次训练写入临时文件，验证排名后才生成正式 JSON。重启核对参数、数据、源码和已有结果。[配对复核](<../studies/feature_ranking/report_flow_gq_depth_time.py>)按数据与划分指纹对齐旧对照和新记录，输出两列名次、命中变化与比较图。

## 512 与 1024 维条件 Flow Matching 对照

[直接时间门 R](<../studies/feature_ranking/compare_flow_g_adaln_direct.py>)复用 Q 的 `DirectTimeBlock` 和 O 的 AdaLN，以 G 和 Q 的结果指纹校验配对。[复核入口](<../studies/feature_ranking/report_flow_g_norm.py>)传入 `--adaln-root` 后把 R 加入比较，省略时保持原六组输出。

[G 的单层残差对照](<../studies/feature_ranking/compare_flow_g_norm.py>)始终从原 G 构造。N 替换三个块的归一化，O 加初始化为 1 的时间门，P 合并两处变更。[结果复核](<../studies/feature_ranking/report_flow_g_norm.py>)核验旧 G、J 和新 N、O、P 及[直接时间门 Q](<../studies/feature_ranking/compare_flow_g_time_only.py>)，按同一划分统计时间门在两种归一化下的新增命中及漏选。

[SwiGLU 与时间残差门](<../studies/feature_ranking/compare_flow_swiglu_layerscale.py>)复用 LayerScale 对照的块参数和固定 C 训练入口。三个值分支初始化后再构造时间门，保持相关比较的共同参数一致。[配对核验](<../studies/feature_ranking/report_flow_swiglu_layerscale.py>)按旧文件指纹读取 A、F、G、I，核对 J、K、L、M 的逐列排名及命中变化。

[LayerScale 与 FFN 对照](<../studies/feature_ranking/compare_flow_layerscale.py>)保留输入投影与可替换的 X、Y 输出头，独立构建三块残差分支，保存最终缩放向量。[逐 Fold 核验](<../studies/feature_ranking/report_flow_layerscale.py>)复用此前已校验的 AdaLN 和单层残差结果，检查两组配对的最终名次、持续命中的起始记录点和通道缩放分布。

[固定 C 骨干对照](<../studies/feature_ranking/compare_flow_fixed_backbones.py>)只构造新的预测块、归一化或时间编码器，复用 512 维固定 C 的训练与观测函数。[离线复核](<../studies/feature_ranking/report_flow_fixed_backbones.py>)检查数据及划分指纹、原始列名次、分数与阈值，单列旧 Auto 三档结果，输出[逐 Fold 表和图](<记录 Records/研究记录 Research Record/2026-12-13 512与1024维固定 C 骨干消融.md>)。

[512 维固定 C 消融](<../studies/feature_ranking/compare_flow_fixed_c_512.py>) 复现各自的联合预热，用同一 C 训练一条路径。观测点记录真值和当时最强噪声列的 gate、列范数、阈值、软阈值输入与 Z。[配对报告](<../studies/feature_ranking/report_flow_fixed_c_512.py>) 核验与 Auto 组共享的预热分数、原始划分及终点排名。固定 C 仅用于该独立实验。

[512 维骨干复验](<../studies/feature_ranking/compare_flow_backbones_512.py>) 分别生成两个维度的数据，核对原始列、标签与样本划分。沿用下文的两个联合输入骨干和观察时点，按 512 维的预热状态重新校准三档 C。[跨维度配对核验](<../studies/feature_ranking/report_flow_backbones_512.py>) 重算各档名次和选档结果，读取已有的 1024 维曲线，按相同 seed 与 Fold 对比。

[骨干曲线回放](<../studies/feature_ranking/trace_flow_backbones.py>) 按上一轮已选的 C 重放 Y 预热和 ADMM 路径。训练与验证都用完整输入和固定噪声评估去噪误差，回放结束核对原始分数。[离线汇总与绘图](<../studies/feature_ranking/report_flow_backbone_curves.py>) 按任务、seed、Fold 和模型核验记录，输出逐步误差、真值名次和配对图。

[正式训练列 dropout 对照](<../studies/feature_ranking/compare_flow_h3_dropout.py>) 复现 H3 预热和候选 C，核对一致后复用原组。新增组在任务前向施加整列掩码，记录各档中间名次。[配对核验与制图](<../studies/feature_ranking/report_flow_h3_dropout.py>) 核对原始文件和数据划分，复算选档与排名，并单独检查每列与标签的关联。

[H3 风格时间条件对照](<../studies/feature_ranking/compare_flow_h3.py>) 复用联合投影和 X 的组合范数。H3Projection 将标量时间独立交给 ConditionedHead，TimeCondition 负责两种时间输入，GatedResidual 负责前馈残差。训练结果与联合输入参照按原始文件指纹配对。[报告入口](<../studies/feature_ranking/report_flow_adaln.py>) 通过 `--h3` 读取新增对照，省略该参数仍复算原五组。

[中间层时间调制](<../studies/feature_ranking/compare_flow_adaln.py>) 继承 [逐列四路投影](<../studies/feature_ranking/compare_gaussian_flow_projected_time.py>)，由 TimeMLP 分离入口与隐藏层时间信号。首层和输出层保持可索引，沿用 [X 预训练、Y 联合预热和 Auto ADMM](<../studies/feature_ranking/compare_grouped_flow.py>)。[离线核验](<../studies/feature_ranking/report_flow_adaln.py>) 读取原始分数并复算选档和 Top-2。[条件输入与时间编码](<代码架构设计 Code Architecture Design Deep Regularization 条件输入与时间编码.md>) 给出各组维数。

## 目录分工与依赖方向

```mermaid
flowchart TD
    STUDY["studies/feature_ranking · 选择实验与运行参数"]
    CASE["ranking_seed_sweep · 配对数据折"]
    TRAIN["feature_selection · 主训练入口"]
    SCORE["feature_scores · 权重列范数与评分"]
    EVAL["ranking_fixed_threshold 与 baseline_suite · 读出与评价"]
    BASE["原生 LassoNet、本地 LassoFlexNet 等适配"]
    REPORT["report_auto_polynomial 与 verify_* · 汇总与核验"]
    ART["逐折 JSON、路径、CSV 和 NPZ"]
    STUDY --> CASE
    STUDY --> TRAIN
    STUDY --> EVAL
    STUDY --> BASE
    TRAIN --> SCORE
    EVAL --> SCORE
    STUDY -->|"写逐折证据"| ART
    ART -->|"读证据"| REPORT
```

箭头表示调用或产物流转。`src/deep_regularization/` 承担模型与算法。`studies/feature_ranking/` 选数据、配方和读出，并保留运行证据。`tests/` 负责代码行为检查，`docs/` 负责解释与结果导航。目录沿用本仓参照 RPipe 确定的布局，具体执行走本仓的 Python 模块入口。 [目录约定](<../REPO.md>) · [命令与环境](<../studies/feature_ranking/README.md>)

## 主路径文件

| 职责 | 入口 | 输入与输出 |
| --- | --- | --- |
| 生成合成任务 | [feature_selection_data.py](<../src/deep_regularization/feature_selection_data.py>) | 任务名、样本数和维度 → 原始输入、标签 |
| 固定配对数据折 | [ranking_seed_sweep.py](<../studies/feature_ranking/ranking_seed_sweep.py#L25>) | 数据种子与任务 → 六折、每折列置换、真值支持和数据摘要 |
| 校准训练强度 | [ranking_calibrated_penalty.py](<../studies/feature_ranking/ranking_calibrated_penalty.py#L25>) | 稠密阶段的首次近端输入和尺度 → 五档 $C$。历史原始列对照同时保存 raw 和 soft |
| 训练门控模型 | [feature_selection.py](<../src/deep_regularization/feature_selection.py#L116>) | 训练输入与类别、配置和基底 → 终点模型、$Z/U$、统计量和优化轨迹 |
| 计算一列一分 | [feature_scores.py](<../src/deep_regularization/feature_scores.py#L66>) | 终点模型、基底与评分模式 → 范数、gate 幅度或 Taylor 分数 |
| 评价当前模型 | [ranking_fixed_threshold.py](<../studies/feature_ranking/ranking_fixed_threshold.py#L19>) · [baseline_suite.py](<../studies/feature_ranking/baseline_suite.py#L30>) | 模型状态和读出设置 → $d$ 个分数、稳定 Top-k 与指标 |
| 编排平方与交叉实验 | [ranking_auto_polynomial.py](<../studies/feature_ranking/ranking_auto_polynomial.py>) | 已冻结的网格档、数据折与训练基底 → manifest 和逐折 raw 分数 |
| 编排残差与编码先导 | [ranking_backbone_pilot.py](<../studies/feature_ranking/ranking_backbone_pilot.py>) · [report_backbone_pilot.py](<../studies/feature_ranking/report_backbone_pilot.py>) | 读取同折归档、训练可选后端并保存分数。汇总重算逐折指标和原始列编号 |
| 汇总可比结果 | [report_auto_polynomial.py](<../studies/feature_ranking/report_auto_polynomial.py#L40>) | 逐折证据、原始列对照与 LassoNet 路径 → 校验后的分数、表、图和报告 |

当前路径进入 `ranking_auto_polynomial.fit_fold`，先调用 `fit_ranking(calibration_only=True)`，再用同样的模型训练配方和选定 $C$ 完成训练。终点只调用一次 `save_readout(..., apply_soft=False)`。阅读现有历史方法时，可沿着 [历史版本与目录映射](<开发记录 Development Record/2026-11-29 RPipe 目录对齐.md>) 定位原命令和历史源码。

## 其他研究实现如何接入

| 研究分支 | 文件映射 | 比较时的读出或状态 |
| --- | --- | --- |
| 同模型评分消融 | [ranking_seed_sweep.py](<../studies/feature_ranking/ranking_seed_sweep.py>) 与 [compare_gate_readout.py](<../studies/feature_ranking/compare_gate_readout.py>) | 从同一训练模型比较 gate、列范数加权和梯度分数，沿各批记录核对是否做过历史阈值读出 |
| 历史有效 gate 复现 | [effective_gate.py](<../src/deep_regularization/effective_gate.py>) 与 [ranking_effective_gate.py](<../studies/feature_ranking/ranking_effective_gate.py>) | 对应十月报告的参考实现。模型、比值近端和运行身份各自保存 |
| 有效幅度坐标与逐样本 gate | [global_gate_admm.py](<../src/deep_regularization/global_gate_admm.py>) 与 [ranking_candidate_gates.py](<../studies/feature_ranking/ranking_candidate_gates.py>) | 显式保留训练行 ID、gate 行与副本。可输出全局幅度、全部训练行的局部删除损失及其聚合 |
| 层级 ADMM | [hierarchical_admm.py](<../src/deep_regularization/hierarchical_admm.py>) 与 [ranking_candidate_lassonet.py](<../studies/feature_ranking/ranking_candidate_lassonet.py>) | 保存权重模型、稀疏副本、层级副本和可行导出。核验规则见候选四 |
| 原生 LassoNet | [ranking_lassonet_path.py](<../studies/feature_ranking/ranking_lassonet_path.py#L34>) | 调用上游路径，按列首次退出的 $\lambda$ 排名。固定起点与 `auto` 改的是路径起点 |
| 本地 LassoFlexNet | [lassoflexnet.py](<../src/deep_regularization/lassoflexnet.py>) 与 [ranking_lassoflexnet.py](<../studies/feature_ranking/ranking_lassoflexnet.py>) | 数值二分类实现，支持 PLE 和同宽线性对照。按内部验证选取正 $\lambda$ 模型，输出跳连系数绝对值 |
| 历史通用 MLP 训练与正则 | [train_test.py](<../src/deep_regularization/train_test.py>) 与 [regularizers.py](<../src/deep_regularization/regularizers.py>) | 维护历史训练与通用正则函数。共享 gate 的 Auto Poly 入口在 `fit_ranking` |

基线适配提供自身的分数约定，例如 Relief 的分数可带符号。公用评价负责排序和命中计算，方法适配负责定义分数的方向和含义。 [基线评价](<../studies/feature_ranking/baseline_suite.py#L30>)

## 产物与核验

| 产物 | 写入方与读入方 | 定位要点 |
| --- | --- | --- |
| `selection.json` | 校准研究的开发阶段 → Auto Poly | 记录冻结网格档位，报告核对文件摘要 |
| `manifest.json` | 运行入口 → 汇总与续跑 | 绑定配置、训练源码、数据范围和 `ranking_readout="raw"` |
| `basis/seed/task-fold.json` | 工作进程 → 汇总 | 含数据摘要、真值支持、训练 $C$、分数及 `active_z`。单折由临时文件加替换落盘 |
| `fold_metrics.csv`、`feature_scores.npz`、`summary.json` | 汇总脚本 → 报告、看板和二次分析 | 按配对身份读入。NPZ 按原始列编号导出并保留折内输入置换 |
| 模型检查点与日志 | 保留检查点的各研究驱动 → 对应核验入口 | 核对保存范围再判断是否能同模型重算。当前 Auto Poly 的逐折记录保存分数和诊断，检查点由具体驱动另行决定 |

`permutation[j]` 给出折内第 $j$ 列对应的原始列号。排序先用折内顺序解决同分，再把入选编号映回原始列。导出向量用 `scores_original[permutation] = scores_in_fold` 对齐特征。 [排序与还原](<../studies/feature_ranking/report_auto_polynomial.py#L93>)

Auto Poly 从仓库根目录运行。历史结果仍可从正式报告读取，新运行用自己的输出目录。worker 设置 PyTorch 单线程，默认单 worker。续跑先核对运行身份和折身份，汇总检查数据摘要、读出标记及分数形状。有缺折时，完整报告的收集会报错并保留已经写入的逐折证据。 [运行入口](<../studies/feature_ranking/ranking_auto_polynomial.py#L80>) · [原子保存](<../studies/feature_ranking/train_ranking_penalty_sweep.py#L17>) · [汇总检查](<../studies/feature_ranking/report_auto_polynomial.py#L40>)

| 核验问题 | 当前入口 |
| --- | --- |
| 多项式前向与关联权重范数是否匹配显式公式 | [test_penalty_calibration.py](<../tests/test_penalty_calibration.py>) |
| Taylor score 能否由逐样本梯度重算 | [test_feature_scores.py](<../tests/test_feature_scores.py>) |
| 逐样本维度、全局比值近端与层级投影 | [test_candidate_admm.py](<../tests/test_candidate_admm.py>) |
| LassoFlexNet 层级、跳连分数与所选检查点 | [test_lassoflexnet.py](<../tests/test_lassoflexnet.py>) · [verify_lassoflexnet.py](<../studies/feature_ranking/verify_lassoflexnet.py>) |
| 已归档 512 维证据的逐折排序与汇总 | [verify_baseline_evidence.py](<../studies/feature_ranking/verify_baseline_evidence.py>) |

展示结果时，从该次运行的读出标记和逐折证据反查训练入口。旧软阈值读出、同模型重新打分，以及换训练配置后的新结果分别沿各自的实验记录追溯。 [实验看板](<实验看板 Deep Regularization.md>)
