# 离散标签生成候选与 Benchmark 接续

本页保留12月19日首轮512维接口与GPU配对：Ring、XOR三组各六个Fold均把两列真值排进前二，未见排名优势，确认离散类别生成可接入原gate、ADMM和Auto C。[首轮表、图和结构](<20261219-discrete-label-gpu/report.md>)。本人随后要求的Covertype七分类及1024/2048维对照已另行完成，当前结论见[真实多分类与扩维](<2026-12-19 Covertype 与扩维离散 Flow.md>)。其余组合任务和其他真实benchmark尚未补齐，两个旧理论及其改稿继续暂停。

## GPU 分类阶段

本人随后明确要求用 GPU 实测分类。本阶段先运行 Ring、XOR 的原六个 Fold，共 12 个配对条件；其余组合任务保留在完整 benchmark 计划中。三组为普通 CE、连续高斯标签端点 MSE、离散类别后验 CE，均保留 gate、原 ADMM 和各自 Auto C。使用同一 X 预训练、同一 batch/时间/dropout 序列，各组先完成自己的 Y 预热，再独立计算三档 C，用内层验证目标选择，外层测试及真值列不参与选档。终点按 A|g| 排名，同时单列仅输入 X 的标签预测或生成准确率，避免把已看到 Y_t 的验证误差当成分类成绩。

[GPU 运行入口](<../../../studies/feature_ranking/compare_discrete_label_gpu.py>)在 CUDA 上先核 eager 与 Graph 的更新一致性，再完整执行原 1500/3000/6000 步预算。捕获阶段不做优化器更新，每个实际训练步恰好一次 AdamW。首轮在 Auto 校准处因未关闭梯度而失败，已修为无梯度校准，并纳入 GPU 自检；首轮失败日志保留。成功重跑隔离在 `.tmp/discrete-label-gpu-20261219-r2/`，36 组目标/Fold、108 个 C 候选全部完成，退出码为零，用时约364秒，GPU 登记已释放。三组 eager/Graph 的最大参数差均为零。

| 数据集 | CE＋ADMM | 连续 Flow＋ADMM | 离散 Flow＋ADMM |
| --- | ---: | ---: | ---: |
| Ring | 6/6 | 6/6 | 6/6 |
| XOR | 6/6 | 6/6 | 6/6 |

表中为两列真值同时进入 Top-2 的 Fold 数。XOR 三组在 Y 预热末均为 0/6，选中 ADMM 终点均为 6/6；Ring 预热末已均为 6/6。是否由 ADMM 而非继续训练带来变化，需要同预算的无 ADMM 对照。六个 Fold 属于同一个数据 seed，不当作六个独立随机数据集。

[逐 Fold 复算](<20261219-discrete-label-gpu/paired.csv>) · [复算图及报告](<20261219-discrete-label-gpu/report.md>) · [运行与复跑记录](<../运行记录 Run Record/2026-12-19 离散分类 Flow GPU 配对.md>) · [退出码](<../../../.tmp/discrete-label-gpu-20261219-r2/exit.json>) · [GPU 释放](<../../../.tmp/discrete-label-gpu-20261219-r2/gpu-release.json>)

## 已交付的候选

[离散标签模块](<../../../src/deep_regularization/discrete_label_flow.py>)复用已有 32 通道输入表示、时间编码、隐藏骨干、每列 gate 和列块范数。`CategoricalLabelEndpoint` 从已有连续端点模型复制一份骨干，把最后的 K−1 维回归头替换为 K 维类别 logits。类别输入仍用已采用的 Helmert simplex 表示，便于复用标签入口的尺寸。当前构造器要求提供相应 K−1 维入口的骨干，二分类可直接用现有标量模型，七分类接口已核对。

连续端点的线性 skip 和输出缩放在类别 logits 路径中移除。X 的表示、gate 和列块评分继续沿现有定义。多分类候选中的入口/出口尺寸相应变化，不能宣称与标量回归头逐参数相同。

### 离散概率路径与目标

- 源类别 Y₀ 在 K 类中均匀采样，独立于真实类别及 X。线性调度 κ(t)=t。
- 在时间 t，以概率 t 取真实类别 Y，以概率 1−t 取源类别 Y₀。当前状态始终是一个合法类别编号。这是概率混合。
- 网络输入为 gated X、当前离散类别的 simplex 编码和时间，预测干净类别概率。
- 候选采用论文的 clean-target 后验交叉熵训练，时间均匀采样、权重为一。Meta 库另有路径广义 KL 损失，本候选尚未采用该目标。
- 抽样和噪声使用独立 CPU Generator，避免给离散分支加随机数后扰动其他组的 batch、时间和 dropout 流。

原论文第 2 节和训练推导允许学习干净目标后验，由路径构造概率速度。候选沿这一 posterior 参数化编写，不需要安装官方库。[Meta Discrete Flow Matching](https://arxiv.org/abs/2407.15595) · [Meta 离散概率路径](https://facebookresearch.github.io/flow_matching/generated/flow_matching.path.MixtureDiscreteProbPath.html) · [官方广义 KL 对照](https://facebookresearch.github.io/flow_matching/_modules/flow_matching/loss/generalized_loss.html)

### 生成、模型更新与排名接口

| 接口 | 实际含义 |
| --- | --- |
| `sample_label_path` | 从训练类别采样当次离散状态，只服务训练路径 |
| `categorical_objective` | 对干净类别计算 CE，可传整列 feature dropout 掩码 |
| `model_subproblem_loss` | 将任务损失接入原 ρ/2‖g−z+u‖² 模型步，z/u 固定 |
| 原 `update_ratio_admm` | 保留原 shrink、比值缩放及对偶更新，CPU 自检已实际调用 |
| `generate_classes` | 仅输入 X，从均匀随机类别出发按离散跳转概率生成 Y，API 不接收真值 |
| `direct_logits` | 普通 CE 对照，标签入口置零，可接收与其他组相同的时间和 X 基底 |
| `feature_scores` | 对每个原始特征输出 A|g|，不依赖标签生成轨迹 |

候选生成器使用线性混合路径的 Euler 离散化。对目标类别 k≠当前状态，跳转率为预测后验 p(k|X,Y_t,t)/(1−t)。均匀网格的单步混合系数为 1/(剩余步数)，保证转移概率非负。该生成器目前仅验证合法类别、复现性与无真实标签接口，生成质量尚未实测。[官方采样器对照](https://github.com/facebookresearch/flow_matching/blob/main/flow_matching/solver/discrete_solver.py)

整列 dropout 仅影响任务前向，ADMM 使用原始 gate。CPU 自检确认被丢弃列的任务梯度为零，该列仍能通过 ADMM 二次项获得梯度。gate 置零后，该列的输入值不会改变类别输出。

## CPU 核验

[五项自检](<../../../tests/test_discrete_label_flow.py>)覆盖混合路径的两个端点及经验概率、继承骨干的初始列范数、零 gate 的列移除、分类梯度和优化器更新、原 ADMM 更新、多分类编码与类别输出、仅 X 生成，以及 dropout 与 ADMM 的梯度关系。退出码为零，单线程 CPU。[原始回执](<../../../.tmp/discrete-label-candidate-20261219/exit.json>) · [测试日志](<../../../.tmp/discrete-label-candidate-20261219/cpu-tests.log>)

读取 NPZ 时，直接先导入 NumPy 曾在 Conda 派生 venv 中以 `-1066598274` 退出，进程 PATH 补充未解决。本轮复用已通过 CPU 测试的 Torch 优先导入顺序后读取成功，单独原因尚未定位。准备入口因此与测试一样先加载 Torch。共享环境依赖保持原配置，此现象尚未作为 NumPy 版本故障定论。

~~~powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
& '.tmp/all-baselines-20261128/env/Scripts/python.exe' -B -m unittest tests.test_discrete_label_flow -v
& '.tmp/all-baselines-20261128/env/Scripts/python.exe' -B -m studies.feature_ranking.prepare_discrete_label_comparison --cases '.tmp/all-baselines-512-20261128/cases' --output '.tmp/discrete-label-candidate-20261219/paired-plan.json'
~~~

## 完整配对方案

### 先完成 512 维阶段

直接复用现存四任务 XOR、Ring、Ring+XOR、Ring+XOR+Sum 的全部六个 Fold，合计 24 个。原始数据为 1000 行、512 列，原值域已为 [−1,1]，保留已有列置换和真值预算 2、2、4、6。原外层训练有 833 或 834 行，按既有 seed 15 规则留 128 行内层验证，模型拟合为 705 或 706 行。测试行只用于最终诊断。这个内层预算需要单列，不能将其结果直接替换论文 Table 1 的其他方法内部留出协议。[24 Fold 身份](<../../../.tmp/discrete-label-candidate-20261219/paired-plan.json>)

| 对照组 | Y 路径与损失 | 排名 |
| --- | --- | --- |
| 普通 CE | 标签输入置零，保留配对时间和 X 基底，预测真实类别 | 原 A|g| |
| 当前连续版本 | 高斯插值标签，预测干净编码，endpoint MSE | 原 A|g| |
| 离散版本 | 均匀随机类别源和混合路径，预测干净类别，posterior CE | 原 A|g| |

先得到每个 Fold 共用的 X 预训练状态，再分别进入三种 Y 预热。骨干、X 输入块及 gate 初值对齐。离散与普通 CE 的类别头使用同一初始化，两者头尺寸相同；连续头维度不同，需记录新增参数量，不能要求完整参数张量相同。源类别、路径选择和类别头初始化均使用独立随机流。

Y 预热均为 3000 步、50% 整列 feature dropout，骨干与 gate 联合更新。之后为 6000 步 ADMM、每 32 步更新 z/u、ρ=0.03、学习率 0.001、批量 256。正式阶段按既定配方关闭 feature dropout。模型 seed 初定为已有 0，六个 Fold 全保留。不同 Y 目标的预热末权重不同，不能强求从同一 Y 预热检查点比较整套训练效果。

C 使用现有 Auto 校准机制及同一搜索预算，各目标在各自预热末校准，按既有内层验证规则选档。CE 和 MSE 量纲不同，逐组记录实际 C、验证目标、候选数和成本。不能从真值 Top-k 或测试集挑档，也不能拿跨目标原始验证损失的大小选方法。目标专用 Auto 和完整训练 runner 已在本轮 Ring/XOR 的12个配对条件上执行并复算，其余任务尚待运行。

预热末、首个 z 更新、固定后续观察点及终点保存 g、A、z、u、C、逐列分数和完整排名。主指标沿用 Recall@k 与真值全部入选次数。生成准确率如需评估，使用只接收 X 的生成接口和固定随机流，单列生成指标。训练时观察 Y_t 的 CE/MSE 不能冒充无真实标签输入的分类成绩。

该阶段计划三组共 72 个终点。现有连续版结果只有在模型、数据与列置换指纹、内层划分、初始化、训练及 C 协议全部对上后才能复用，否则需要配对重跑。当前没有认定旧成绩已满足全部复用条件。

### 五档维数与真实任务

完整 synthetic benchmark 沿原 128、256、512、1024、2048 维、四任务、六个 Fold 的 120 个条件。512 维的现存 24 份 NPZ 已冻结，其余四档的逐 Fold 原件与当前候选数据身份尚待逐一接入，不能重新生成后称为旧结果的同一配对。

真实任务沿 Higgs、Covertype 的同一划分、50%/75% 噪声及二阶扩列，保留共同 384→256→128 下游、seed 1/2/3、预算 k 和逐列名单。California Housing 属回归，当前连续方法和既有 baseline 结果继续保留，离散类别候选不适用于它。论文七多分类数据集与 Higgs 六条件另按其自身协议续接，不能用本地三数据集四条件的成绩补原表。

## Benchmark 已有覆盖与明确缺项

本表来自一帆固定提交 `f662f68f6b1407ee8fc75be78612366c83cf0193` 的已取得表格及本地运行记录。该轮为资料对齐，没有新增 benchmark 模型拟合。

| 范围 | 已有状态 | 要补的工作 |
| --- | --- | --- |
| Synthetic 主表 | Flow、监督 MarkerMap、GlobalGate、Linear CAE 各 120/120 有效 | 与其余保存结果核代码、数据、筛选和复用口径 |
| Synthetic MarkerMap joint/reconstruction | 有效 112/120、116/120，其余为数值失败 | 保留失败依据，按原方法查原因，不能当待跑或直接填零 |
| Synthetic ConcreteVAE | 有效 27/120，93 个失败 | 核失败与已有 index 诊断的边界 |
| Synthetic CGDFS | 24/120 有效，96 个待跑 | 待按原协议补齐，尚未启动 |
| 论文七多分类数据集 | LassoNet Covtype 中断，若干其他 baseline 为中断或待跑 | 用原数据、共同下游及既定预算续跑缺格，保留已有值 |
| 论文 Higgs 六条件 | CGDFS 0/6，MarkerMap 各 3/6，GlobalGate 1/6，ConcreteVAE 4/6 | 分别核中断/待跑及资源条件 |
| 本地三数据集四扩列条件 | 12 条件的宽 MLP 主比较已完成，276 个逐种子分数 | 复用已有同协议结果，不拿它替代论文另一协议 |

论文七多分类表中的 L1 logistic 缺 ALOI/Covtype，XGBoost 缺 ALOI，adaptive group Lasso、Deep Lasso 和 LassoNet 缺 Covtype。表中的 I 是已中断标记。新增生成式方法的 P 是尚未完成的标记。这些都要按实际保存结果接续，具体缺项来源保留在[审阅来源表快照](<../../../.tmp/overleaf-review-20261219/source/docs/ours-vs-lasso/paper/icml2027/assets/panel-multi.tex>)和[Higgs 表快照](<../../../.tmp/overleaf-review-20261219/source/docs/ours-vs-lasso/paper/icml2027/assets/panel-hi.tex>)。

[本地宽 MLP 结果](<2026-12-17 完整宽 MLP 下游配对.md>) · [冻结版论文与源码审阅](<2026-12-19 Flow 论文与分类训练审阅.md>)

## 高斯映射消融与下一实施点

高斯映射消融应在论文的 32 通道普通 MLP 主骨干上配对。先用现有同 Fold 的原表示作参照，去掉七个高斯响应时保留相同输入槽位、时间四路和 gate，将响应槽清零，让模型容量和维数保持一致。另列只有原值通道时的有效输入容量变化。这是待执行方案，本地 8→4、AdaLN 或其他骨干的旧消融不能代替。

三目标训练 runner、Auto C、候选间模型与优化器状态恢复、逐档结果写出和选中模型保存已完成，GPU 二分类配对与独立汇总复算通过。该 runner 尚无作业中断后的续跑接口。下一阶段保留真实多分类、其余组合任务和完整 benchmark 缺格核查；不能用本轮512维二分类双命中替代这些验收。
