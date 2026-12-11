# 研究计划 Research Plan Deep Regularization

## 一、研究目标与实验分工

2026 年 12 月 9 日范围更新。当前论文聚焦 Flow + gate + ADMM 的选列能力。两套基准组织为[三张主表](ours-vs-lasso/binary-main/README.md)，另列[多分类结果](ours-vs-lasso/multiclass/README.md)。回归只保留已有对照。本轮暂缓去噪、gate 和 ADMM 的组件消融。后文保留早期候选与历史记录。

### 两套基准与三张主表

多分类结果分两种口径报告。表 2 的四个固定划分任务可以和原有随机森林预测直接排名。表 3 的七个多分类任务分别报告同配置的全列对照和双方各 5 个配置的验证集选优结果。文献分数只作参照。

[2,048 维 XOR](ours-vs-lasso/binary-main/table1.md)的原六折只找齐一次，[另外三批数据的配对消融](ours-vs-lasso/xor-label-objective/README.md)中直接预测与去噪均只找齐 1/18 折。两轮训练样本数不同，分别报告。将高维 XOR 作为方法局限与稳健性检查，避免把它作为去噪优势的主要证据。

建议统一使用 1,500 步 X 预训练、3,000 步 Y 预热和 6,000 步 ADMM，正则强度由内部验证选择。[五个数据集的训练轨迹](ours-vs-lasso/binary-main/admm-dynamics/README.md#五个数据集上的训练动态)说明延长训练减少了个别条件下的大幅掉分，尚不能证明 6,000 步对每项都最优。早停仅存为内部诊断。若论文讨论训练动态，采用跨数据集的配对分析，区分选列稳定性、真特征恢复和下游预测成绩。

[15 项定向补跑](ours-vs-lasso/binary-main/retune/README.md)在四项合成条件上都提高了平均恢复率，五项原划分任务中只有一项提高了官方种子分数。Higgs 主要收益来自二阶乘积输入。由于复查对象根据首次排名选出，论文应将结果作为探索性补充。若要更新正式主表，应事先固定各基准的选参规则与预算，并用独立评估验证。

[表 2 的补充验证](ours-vs-lasso/binary-main/wide-refine/README.md)显示，ARCENE 的名次对随机森林种子和列序敏感，DEXTER 的留出分数没有随内部验证分数改善。后续判断稳定性时需分开报告选择器重训与下游评估波动。此次五个种子仅覆盖下游评估。

| 主表 | 回答的问题 | 建议覆盖范围 | 已有结果与缺口 |
|---|---|---|---|
| 1　Feature-Selection-Benchmark 合成任务 | 非线性信号淹没在大量无关列中时，能否找齐真实列 | XOR、Ring、Ring+XOR、Ring+XOR+Sum，各取 128、256、512、1024、2048 维 | [统一六折结果](ours-vs-lasso/binary-main/table1.md)使用完整外层训练折，开发与评测分开。每格只有一个生成种子，泛化到更多实例仍需验证 |
| 2　Feature-Selection-Benchmark 原数据分类 | 选出的列交给随机森林后，能否保留预测信息 | 跟踪[原表 11 项](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/make-real-benchmark-table.py)，9 项核实原划分后排名、2 项单列 | [5 项二分类](ours-vs-lasso/binary-main/table2.md)包括 Flow 与本地 LassoFlexNet。[6 项多分类](ours-vs-lasso/multiclass/table2.md)补充 Flow，Mice Protein 与 COIL-20 仅列原表口径参考名次 |
| 3　LassoFlexNet §7.1 沿用的 NeurIPS 2023 | 给真实表格添加额外特征后，选列能否改善预测 | 12 个数据集 × 3 种新增特征 × 2 档比例，MLP 共 72 种输入条件 | [Higgs 98k](ours-vs-lasso/binary-main/table3.md)完成 6 种输入的等预算搜索及固定 MLP 对照。[7 项多分类](ours-vs-lasso/multiclass/paired/table3.md)完成 42 组全列配对，双方各试 5 个配置后 Flow 赢 31 组。4 项回归只列[原论文基线](ours-vs-lasso/binary-main/published.md) |

两份清单[按名称、来源和任务核对](ours-vs-lasso/LASSOFLEXNET.md)没有交集，合计 23 个不同的表内任务。MADELON 按原仓库列入第二张表，数据本身为人工构造。Higgs 的六组输入只算一个数据集。每张表单独汇总，保留各项名次、与最强可比基线的差距、共同覆盖数及失败项。

### 多分类迁移

[多分类实现](../experiments/ours_vs_lasso/multiclass_flow.py)把 K 类标签编码为 K−1 维的等距向量，中心为零，各类别向量的平均坐标平方为 1。二分类精确回到 −1 和 +1。对于同一样本，各坐标共享时间 t，使用独立高斯噪声。沿用[条件去噪网络](ours-vs-lasso/flow-dimension-dag/source/numerical/conditional_flow.py)的均方误差，扩展标签输入、预训练时的零占位、噪声和输出头。所有类别共用每列一个 gate、一套 ADMM 变量和一份全局排名。缩短训练的[兼容检查](../experiments/ours_vs_lasso/check_multiclass.py)在 CPU 和 GPU 上各自复现了冻结二分类实现的列分数及 ADMM 状态。

2026 年 12 月 8 日核对了本地原始留出标签与[已归档的基线](ours-vs-lasso/binary-main/table2.json)。下列 79 组预测的标签顺序和类别数均与各自原划分相符。ISOLET 的两个本地数据文件仍有 Unix compress 压缩头，读取前需解压。按[原评估程序](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/real-data-benchmark.py)取半数列并使用原有舍入方式，后接 500 棵树的随机森林，以宏平均一对其余 AUROC 和逐类平均 AP 的几何平均计分。

| 数据集 | 类别数 | 训练行 / 留出行 | 选列数 / 总列数 | 标签一致的基线 |
|---|---:|---:|---:|---:|
| HAR | 6 | 7,352 / 2,947 | 280 / 561 | 21 |
| ISOLET | 26 | 6,238 / 1,559 | 308 / 617 | 20 |
| Fashion-MNIST | 10 | 60,000 / 10,000 | 392 / 784 | 20 |
| MNIST | 10 | 60,000 / 10,000 | 392 / 784 | 18 |

HAR 的完整流程检查通过后，沿用该次结果，未重新筛选随机种子。[首轮](ours-vs-lasso/multiclass/table2.md)中 HAR 为 1/22。只在原训练行中[选择正则强度](ours-vs-lasso/multiclass/paired/table2.md)后，ISOLET、Fashion-MNIST、MNIST 分别为 2/21、12/21、4/19。由于调参对象按首轮成绩选出，保留首轮和补充结果。Mice Protein 与 COIL-20 的[公开预测对应不同留出样本](ours-vs-lasso/multiclass/paired/splits.md)，原表口径参考名次单列。

### 代表性消融的预算

主表覆盖与组件消融分开安排。先复用[三批 XOR 数据的直接预测与标签去噪对照](ours-vs-lasso/xor-label-objective/README.md)，保留 1,024 维去噪效果较差的结果。若需要多分类机制证据，预先指定 HAR，复用同配置的完整模型，每个选择器种子只增加三次训练。三组分别为直接预测标签向量、保留可训练 gate 并关闭 ADMM、固定 gate 为 1 并关闭 ADMM。最后两组的比较衡量无 ADMM 时学习 gate 的增量，固定 gate 时按首层列组范数排序。各组使用相同训练行和更新步数，不分别搜索超参数。单种子结果用于初步诊断，不能据此推断组件在所有数据集上都有收益。

### 实验分工

| **实验块** | **数据与任务** | **主要评价** | **保留个数的处理** |
|---|---|---|---|
| A：Feature ranking | 原有 Feature-Selection-Benchmark 的 XOR、Ring 与混合任务，已知真实支持集 | recall@k 为主，补充完整排名 AP / 恢复 AUROC、稳定性和成本 | 方法输出分数，评测端用真值 k 计算命中，不要求方法自动发现 k |
| B：下游预测 | NeurIPS 2023 的十二个数据集及 Feature-Selection-Benchmark 真实数据 | 跟随各基准的评估器和指标，区分联合调参与固定评估器 | 各基准内固定同一 k，正则参数仅按训练或内部验证信息选择 |

表 1 属于实验 A，表 2 和表 3 属于实验 B。当前暂放 DAG、TabZilla、TabReD 和自动选择 k。LassoFlexNet 本轮只对标其特征选择实验。

本计划于2026年11月27日整理。当时已完成文献定向阅读、已有代码及历史结果定位、数据和选模协议核对。科学贡献与性能收益均为待检验主张，正式比较前需冻结第九章列出的参数和接口。

截至2026年11月29日，候选一已初测并暂缓。候选二完成同模型 Gate 与 A × Gate 的多种子排名对照和训练坐标初测。候选三、四已完成合成数据的配对排名初测，结果与下一轮验证入口见 [实验看板](<实验看板 Deep Regularization.md>)。下游预测仍在计划范围内。

11月30日补充：一帆侧去掉稀疏阶段动量的两次 ADMM-L1 对照已完成，主指标为0%／0%；绝对一致性残差下降，但尚未证明收敛。远端短程PQI初测与本地未启动的条件式PQI分开记录。[512维阶段整理](<研究记录 Research Record/2026年11月30日 512维探索进展整理.md>)汇总现有收益、已试改动与下一步建议。新种子统一比较和下游评价仍无完整结果，本次仅整理排名进展，不启动新实验。

11月30日后续只读审计：同批XOR六折的旧版A×Gate为100%、有效gate参照为0%；候选二从旧模型转入有效幅度坐标续训仍100%，但使用另一近似prox。因此优先核对完整训练配方与正则反馈，不将失败归因于有效幅度定义。单一因果因素尚未隔离，详见[XOR代码与结果审计](<研究记录 Research Record/2026年11月30日 XOR共享gate与有效gate代码结果审计.md>)。本轮没有运行新实验。

11月30日用户随后授权的[warm-up对照](<研究记录 Research Record/2026年11月30日 XOR512 Warm-up对照.md>)已完成：120轮纯BCE再120轮ADMM，与240轮全程ADMM的六折恢复率均为0%，预热末尾同样为0%。这是本机恢复数据的内部配对，历史文件哈希和运行环境不同，不能作为历史逐位复现。单独加入该warm-up不足以恢复当前配方的XOR；结果已冻结。

同日继续按用户要求[恢复旧版Mish、dropout和weight decay](<研究记录 Research Record/2026年11月30日 XOR512旧版训练设置对照.md>)，保持有效gate、平方支路及canonical ADMM。新增12次拟合，直接复用上述12份输入、初始化及批次顺序一致的保存对照；全程ADMM从0%升至25%，预热后ADMM从0%升至16.67%。这组设置有局部改善，但多数折仍0%，六折只覆盖一个数据种子，不能归因某一组件。随后完成三因素消融。XOR512 三因素消融已完成。单开 dropout，全程和预热后 ADMM 的六折 Recall@2 都为 25%。关掉 dropout 的四种组合全为 0%。复用 24 份端点，新增 72 次拟合。独立数据种子的确认仍待开展。[11月30日 XOR512 三因素消融](<研究记录 Research Record/2026年11月30日 XOR512三因素消融.md>)

当前配方仅加入 dropout。128 维四任务平均 59.72% → 79.17%，512 维 52.43% → 41.32%，DAG 的 Top-7 和 Top-81 均小幅提高。同批无预热、240 轮配对对照已完成。[当前方法加 dropout 跨任务验证](<研究记录 Research Record/2026年11月30日 当前方法加dropout跨任务验证.md>)

## 二、方法候选与待检验问题

### （一）共同约定

原始数据 X 固定。前三个候选保持输入乘法 gate 与原网络的组合，第四个单独采用 LassoNet 结构。分类时 gate 控制一个原始输入 feature，对全部类别共享，不因输出类别数增加而变成多个独立输入选择器。

score 由预测任务损失产生，作为稀疏更新的 scaling 时执行 stop-gradient，不新增一个可训练 score，也不优化 PQI(score)。稀疏项、辅助变量坐标、importance 读出分开登记。用 g 表示共享 gate，G 表示按稳定 sample ID 保存的逐样本 gate，Z 为稀疏辅助变量，U 为缩放对偶量。

对当前候选的稀疏坐标 A(θ)，ADMM 模型块优化任务损失加一致性项，辅助块更新稀疏副本，再更新对偶量：

$$\theta^{k+1}\approx\arg\min_\theta\left\{\mathcal L(\theta)+\frac\rho2\lVert A(\theta)-Z^k+U^k\rVert_F^2\right\}.$$

$$Z^{k+1}\in\arg\min_Z\left\{\lambda R_{c^k}(Z)+\frac\rho2\lVert Z-A(\theta^{k+1})-U^k\rVert_F^2\right\}.$$

$$U^{k+1}=U^k+A(\theta^{k+1})-Z^{k+1}.$$

向量时使用相应 L2 范数。每轮刷新 c 时属于迭代重加权，有限步神经网络更新也是近似子问题，不据此声称固定目标 ADMM 的全局收敛。λ 表示惩罚强度的通用记号；映射到现有代码时记录实际 C 等配置名，ρ 不能当成同一个参数。

### （二）候选一：只改 score

保持所选旧版本的网络、gate、稀疏坐标和求解器，仅把旧 scaling 的评分来源替换为一阶加经验 Fisher 曲率代理。对每条样本的任务损失 ℓ_n，定义：

$$h_n=x_n\odot g,\qquad t_{nj}=g_j\frac{\partial\ell_n}{\partial g_j}=h_{nj}\frac{\partial\ell_n}{\partial h_{nj}},\qquad s_{nj}=-t_{nj}+\frac12t_{nj}^2.$$

平方先于跨样本平均，保留原始有符号 s。最终排名取绝对值的位置、非负 importance 到 scaling 的映射和刷新频率执行前固定。逐样本梯度平方平均不等于 batch 平均梯度的平方；评分不包含 ADMM 增广项梯度。评分阶段固定 dropout，处理 BatchNorm 的跨样本耦合与损失均值缩放。

检验问题是：与同协议的一阶评分相比，增加平方项是否改善 A 的排名恢复，并在 B 中改善相同保留预算的预测结果。若收益仅来自更多计算、另换骨干或只在调参数据出现，不支持评分本身更有效的结论。经验 Fisher 是曲率代理，逐样本梯度全退化时它也会退化。

### （三）候选二：有效幅度与联合剪枝

普通前向仍为 W(g⊙x)，不在 forward 归一化权重。定义带符号的一致性坐标 q 和非负幅度 a：

$$q_j=g_j\lVert W_{:,j}^{(1)}\rVert_2,\qquad a_j=|q_j|,\qquad A(\theta)=q(g,W).$$

模型块的一致性项通过 q 同时向 gate 和第一层权重反传。列范数是权重的派生量，不另外独立训练。按同一 score 比较原 gate 与有效幅度坐标，再单列与候选一的组合，不能把组合收益只归于一个改动。

这种坐标对 gate 与紧邻权重列的反向缩放保持不变，检验其是否减少尺度补偿引起的读出歧义。它在保留研究快照中已有相近实现，不能包装为完全新概念。最终确定永久删除某输入时，同步清零 gate、整列权重及相应优化器状态。A 只读排名时，不以辅助 Z 为零强迫新增硬剪枝；Z 稀疏和实际预测路径删除分别记录。

### （四）候选三：独立 per-sample gate

保存 G∈R^{N×d}，前向为 f_W(x_n⊙G_n)，W 共享，G 的各行独立。ADMM 跟踪 Z=G，Z/U 与 G 同形。PQI 按整张矩阵的明确向量化定义处理，不能以每个 batch 的独立比值代替同一全局目标。每条样本保存 s_nj，再按固定的绝对值和聚合规则形成全局排名。

主要问题是局部 importance 与聚合排名是否更有用；不以新样本预测泛化作为该候选唯一验收条件。A 的现有任务先评价全局排名，局部真值数据是进一步机制验证，不把未构造的数据集算作已有 benchmark。

B 中仅在训练样本上拟合 G 或 Localized Lasso 的局部系数，聚合训练样本的重要性得到全局排名，再取同一预算的原始列交给统一下游模型。这样不需要为测试样本用测试标签拟合 gate。若另做逐样本预测，必须单独定义未见样本的参数生成规则，不能沿用这一结果冒充部署预测。

局部 G_nj 为零不等于整个 feature 已全局删除，不能因此清零共享权重列。sample ID、G/Z/U、优化器和检查点一起持久化，正确处理全局增广项与 mini-batch 的尺度。存储和逐样本梯度成本进入比较。

### （五）候选四：ADMM-LassoNet，再替换 PQI

先保持 LassoNet 的线性 skip 和 hierarchy，仅将原 Lasso 目标转为 ADMM；核对通过后才替换 PQI。令 B 为 skip 矩阵，W¹ 为第一层，原目标为：

$$\min_{B,W}\ \mathcal L(Bx+f_W(x),y)+\lambda\sum_j\lVert B_{:,j}\rVert_2\quad\mathrm{s.t.}\quad\lVert W_{:,j}^{(1)}\rVert_\infty\le M\lVert B_{:,j}\rVert_2.$$

采用稀疏副本 Z=B 与 hierarchy 副本 P=B、T=W¹。模型块包含三项一致性二次项；第一阶段对 Z 用列组 L1 近端，对 (P,T) 做联合 hierarchy 投影，再更新各自对偶量。实际模型的约束违反量与副本残差同时检查，不把约束副本可行当成实际模型每步可行。

第二阶段仅替换 Z 的稀疏项。例如以 b_j=‖Z_:,j‖₂ 为输入的比值为 (Σ_j b_j)/√(Σ_j b_j²)，但实际 PQI 的指数、归一化和零点定义仍需固定。该比值耦合不同 feature，普通 group soft-thresholding 不再是它的完整精确解。ADMM 分裂不自动提供正确的 PQI 求解器。

比较原版 LassoNet、ADMM-Lasso、ADMM-PQI，分别检验求解器变化与惩罚变化。暂不把前三个候选的 score scaling 混进本候选基本版。其重要性沿用原生路径退出强度或事前固定的对应读出，不与最终预测 checkpoint 的参数混为一谈。

## 三、实验 A：原 Benchmark 的 Feature Ranking

### （一）数据与协议

采用固定的 [feature-selection 分支 benchmark 入口](https://github.com/DreamSoul-AI/Deep-Regularization/blob/555ba11e8872bd6618cd721bd3b08f7128db9e6b/Feature-Selection-Benchmark/main-benchmark.py) 及对应生成器。主任务如下，N=1000，沿原入口6折评价并固定数据、特征置换和划分。

| **任务** | **真实相关特征数 k** | **原入口的输入维度 d** |
|---|---:|---|
| XOR | 2 | 2、4、8、16、32、64、128、256、512、1024、2048 |
| Ring | 2 | 8、16、32、64、128、256、512、1024、2048 |
| Ring+XOR | 4 | 4、8、16、32、64、128、256、512、1024、2048 |
| Ring+XOR+Sum | 6 | 6、8、16、32、64、128、256、512、1024、2048 |

按[上游脚本](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/main-benchmark.py)共有 40 个非 DAG 的任务与维度组合。建议主图统一比较五档高维，其余 20 个点放附录。d=k 时全部列都会入选，只作流程检查。每格建议至少三个预先登记的独立数据种子，每个种子六折。统一样本行、特征置换和训练预算。250 或 500 样本的历史设置单列。

[新种子的 XOR 对照](https://github.com/diaoenmao/Deep-Regularization/blob/2c376cbf3d009ca5c660ea90db4f50028864bde6/docs/ours-vs-lasso/xor-label-objective/README.md)中，标签去噪在 512、1024、2048 维的 Recall@2 分别为 100%、27.78%、5.56%。主图保留高维失效区间。直接预测和去噪在 512 维都能找齐，不能据这一格认定去噪有效。两者差值进入消融表。

每次数据生成保留真值、置换与划分。相关特征的位置先置换，避免按原始列顺序或平局规则获得有利结果。训练所需预处理只在允许的训练数据拟合，若为历史精确复核保留不同预处理，单独标记，不把两种协议混用。历史21个外部方法的结果与后续 Base/Five 不是完整配对，本计划新比较必须使用同批数据。

### （二）读出、指标和参数选择

各方法提交长度 d 的原生重要性分数；归因方法另保留逐样本分数。主指标为 recall@k=前k名命中的真实特征数/k。k 只在评测端使用，不要求我们的方法产生恰好k个非零 gate。FSNet、CAE 等原方法本身需要选择数时，保留其输入依赖并标注“给定k”的对照，不能称为未知预算方法。

保留既有 best-2k 指标以便追溯，注明其分母仍是真特征数k；补充完整排名 AP、恢复 AUROC 与支持/排名稳定性。全维度或某任务缺少负类时，AUROC 等不适用指标记为 N/A，不强算。大量零或并列分数采用预先固定、与真值位置无关的规则，并报告退化情况。

A 的参数先采用可核实的原版配置作为参照。新增参数若需调优，只在独立开发数据实例上用同一排名评价和同等搜索预算选择；选定后在独立确认实例上固定运行，不用最终实例真值选λ、checkpoint、绝对值方式或刷新频率。已知支持只用于这个明确标记的开发评价与最终评分，不当作每个待评价样本的输入。

报告各任务、维度的平均及波动，跨四任务采用等权宏平均。区分数据生成 seed、模型初始化和折，不能将同一实例的多个初始化视作完全独立证据。主表不要求训练下游模型来定义排名好坏。

## 四、实验 B：两套基准的下游预测

### 主表 2　Feature-Selection-Benchmark 原数据分类

按[运行程序](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/real-data-benchmark.py)先选列，再训练 500 棵树的随机森林，以 AUROC 与平均精确率的几何平均值评分。多分类使用一对其余的 AUROC 和类别平均 AP。二分类原 valid 集承担最终评估，不参与调参。

| 阶段 | 数据集 | 列预算及结果使用 |
|---|---|---|
| 本轮二分类 | ARCENE、MADELON、DEXTER、DOROTHEA、GISETTE | 依次选 7,000、20、10,000、50,000、3,500 列。[全量结果](ours-vs-lasso/binary-main/table2.md)中 Flow 和本地 LassoFlexNet 各完成 5 项，含默认配置和训练集内选参记录。[此前的 75% 选列结果](ours-vs-lasso/real-benchmark/README.md)单列 |
| 多分类接口就绪后 | Fashion-MNIST、MNIST、ISOLET、UCI HAR | 按原规则保留约一半列。核对训练和测试样本身份与行序后纳入排名 |
| 留出样本不一致 | Mice Protein、COIL-20 | 原仓库不同方法的留出集不一致。只列成绩和限制，无法核实原划分就不排名，不另造新划分补名次 |

### 主表 3　LassoFlexNet §7.1 与 NeurIPS 2023

#### 主数据集与额外特征

承接 [NeurIPS 2023 十二数据集特征选择 benchmark](https://github.com/vcherepanova/tabular-feature-selection) 与 LassoFlexNet §7.1、C.2–C.3 的对应设置。以下为扩展前的数值特征维度和原数据规模，实际样本与预处理以所固定数据包为准。

| **数据集** | **配置名** | **样本数** | **原维度** | **任务** |
|---|---|---:|---:|---|
| ALOI | aloi | 108,000 | 128 | 1000类分类 |
| California Housing | california_housing | 20,640 | 8 | 回归 |
| Covertype | covtype | 581,012 | 54 | 7类分类 |
| Eye Movements | eye | 10,936 | 26 | 3类分类 |
| Gesture Phase Prediction | gesture | 9,873 | 32 | 5类分类 |
| Helena | helena | 65,196 | 27 | 100类分类 |
| Higgs 98k | higgs_small | 98,050 | 28 | 二分类 |
| House 16H | house | 22,784 | 16 | 回归 |
| Jannis | jannis | 83,733 | 54 | 4类分类 |
| Microsoft | microsoft | 1,200,192 | 136 | benchmark 按回归处理 |
| Otto | otto | 61,878 | 93 | 9类分类 |
| Year | year | 515,345 | 90 | 回归 |

Microsoft 原 benchmark 实验限制为500,000样本，不能按原表全量120万宣称训练规模。House 的命名与文件身份按配置 house 及原 Appendix B 核对。数据从上游 [2021数据包入口](https://github.com/Yura52/tabular-dl-revisiting-models#33-data) 和 [2022数据包入口](https://github.com/Yura52/tabular-dl-num-embeddings#data) 获取。它与 A 的项目不是同一个 benchmark。

建议按 [NeurIPS 2023 表 1–3](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=7)完整覆盖独立高斯、加噪副本和二阶乘积，各占扩列后总输入的 50% 或 75%。原始维数为 d，扩列后有 2d 或 4d 列，统一选 d 列。加噪副本和乘积列可能有预测信息，保留原始列的比例仅作诊断。

[LassoFlexNet 定稿](https://proceedings.mlr.press/v306/lui26a.html)的表 7 对应独立高斯。表 8 的标题与正文对特征构造的描述不一致。[跨表核对](ours-vs-lasso/neurips23-higgs/CLAIMS.md)发现共同基线中 297/348 格与加噪副本一致，19/348 格与二阶乘积一致。原生 LassoFlexNet 每个数据集只有四个报告值。表 8 的两种解读单列，不能将同一对数值作为两次独立实验，也不按哪种解释对我们有利来选择条件。

本轮只训练 Higgs 98k，按数据包实际索引使用 62,752 / 15,688 / 19,610 行，即 64% / 16% / 20%。剩余 11 项只列原文成绩。若后续扩展任务，可先用 Eye Movements 和 California Housing 检验多分类与回归，再按各数据包核对实际划分。

#### 固定预算的主比较

为与该特征选择 benchmark 对齐，令 k=d_original，即加入额外特征前的原始列数。每个选择器提交训练数据产生的全局排名，从扩展后的全部输入列中取前k列，不能预先排除新增列或只在原始列中排序。选择单位是输入feature而非embedding坐标。随后分别训练相同协议的 MLP 与 FT-Transformer。按[公开神经网络评分函数](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/deep_tabular/utils/testing.py#L33-L48)，二分类主报 AUROC，补报准确率，多分类主报准确率，回归报 RMSE。原表对分类统一写作 accuracy，外部报告值保留原标注和条件解释。Top-k 只是统一选择预算，不主张算法自动发现了最优个数。

MLP 主表覆盖 72 个输入条件。按原表范围，FT-Transformer 只在 50% 档覆盖 12 × 3 = 36 个条件，作为跨骨干验证。每个方法每个条件的 100 次搜索同时包含选择器与下游参数。Higgs 已完成本地 Flow 和全列 MLP 的各 6 个条件。两条管线补齐余下条件需 13,200 次验证候选和 1,320 次最终复评，未计新增基线和 FT-Transformer。此为工作量估算。

设置 No-FS 的同一下游骨干作为参照。下游模型从所选列重新训练，与“在旧模型中置零或删除输入但不训练”分开。候选三和 Localized Lasso 按训练样本聚合得排名，下游验证和测试不拟合带标签的局部参数。归因 baseline 在训练选择器阶段产生排名，不使用最终测试标签挑特征。

另保留 LassoFlexNet 按原生结构与自动稀疏路径训练的完整方法行，以对齐论文的整模型结果。它与“选择器→统一下游”的行分组呈现；如果从 LassoFlexNet 导出排名再训练统一下游，该行明确标记为管线适配，不能称为其论文原生数字。原论文部分外部结果引用已有文献，不能与本项目统一重跑结果不加说明地拼成配对表。

分类与回归的数字不直接平均。跨数据集的总体比较采用各任务内一致方向的平均秩等预先固定方式，保留每数据集明细及失败数。原论文用负RMSE统一展示方向时，可作为展示转换，但最终结果仍能回溯原单位。

### 暂缓的综合预测基准

TabZilla 使用 [官方36个hard task名单及OpenML ID](https://github.com/naszilla/tabzilla/blob/main/scripts/HARD_DATASETS_BENCHMARK.sh)，按数值/混合类型、任务与可用实现记录筛选。LassoFlexNet 自述35个任务，所读 Table 10 实际有33个命名行，故不自行拼出所谓完全相同的35任务复现。

TabReD 采用 [官方预处理版本和划分](https://github.com/yandex-research/tabred/blob/main/readme.md)。8个数据集为 Homesite Insurance、Ecom Offers、Homecredit Default、Sberbank Housing、Cooking Time、Delivery ETA、Maps Routing、Weather。分别报告随机与时间划分。当前下载入口需Kaggle身份，尚未下载全数据。它用于B的规模及漂移扩展，不提供全列相关性真值。

## 五、Baseline 与实现状态

| **方法组** | **必须保留的对照** | **本次核对状态与接入要求** |
|---|---|---|
| 传统选择 | Random Forest、Mutual Information、Relief、mRMR | A 的既有分派与历史结果可定位；B 使用对应输入适配与相同下游流程 |
| 神经选择 | 原版LassoNet、FSNet、DeepPINK、Concrete Autoencoder | 既有分派存在；保留k输入、knockoff等依赖，记录分类/回归支持范围 |
| 全局门控 | CancelOut sigmoid、CancelOut softmax、STG | CancelOut有历史结果，softmax保持历史secondary身份；STG在根src接入，嵌套benchmark未注册，先补入口验证 |
| 端到端选择 | E2E-FS | 嵌套benchmark有分派及vendor包装器，根core未接同名分支，现有历史主表无完整对应结果 |
| 输出归因 | Saliency、Input×Gradient、IG_noMul、SmoothGrad、GuidedBackprop、DeepLift、Deconvolution、FeatureAblation、FeaturePermutation、ShapleyValueSampling | 10个Captum分支均可定位。先保留原生读出，核对目标输出、类别与样本范围，按mean(abs(attr))聚合；不把target=0写成多分类损失归因 |
| 树归因与控制 | TreeSHAP、普通NN / No-FS、随机排名 | TreeSHAP虽放在FS分派中但属归因；随机排名已在11月28日128维配对比较中接入并核验。普通NN已作为归因骨干拟合和诊断，No-FS下游重训练仍待B阶段 |
| 新增重点 | LassoFlexNet、Localized Lasso | 均纳入正式baseline。前者当前官方仓库仅README且code coming soon；后者方法已核读，原实现、回归/分类适配及局部到全局读出待核验 |
| B的原生对照 | Deep Lasso、First-Layer Lasso、Adaptive Group Lasso、Univariate、XGBoost、RF、Transformer attention | 沿十二数据集上游实现接入，不因A未包含这些方法就省略；Deep Lasso已有输入梯度正则实现 |
| 本研究对照 | 原方案、候选1/2/3、原版LassoNet、ADMM-Lasso、ADMM-PQI及明确标记的必要组合 | 固定版本、读出与调参协议后分别比较，避免同时改多个因素却归因为单项 |

本表是应覆盖的比较矩阵，不代表每个方法已具备所有任务接口。缺少回归、多分类、knockoff或未见样本规则时，记录不适用或待适配格，不以零分冒充运行结果，也不静默删除难以运行的方法。Sequential Attention 的既有记录尚未定位到闭合调用，作为待核条目，不标作当前已可运行基线。

核心参考包括 [LassoNet](https://jmlr.org/papers/v22/20-848.html)、[LassoFlexNet](https://proceedings.mlr.press/v306/lui26a.html)、[Localized Lasso](https://proceedings.mlr.press/v54/yamada17a.html)、[STG](https://proceedings.mlr.press/v119/yamada20a.html)、[Group Fisher](https://proceedings.mlr.press/v139/liu21ab.html)、[Taylor pruning](https://openaccess.thecvf.com/content_CVPR_2019/html/Molchanov_Importance_Estimation_for_Neural_Network_Pruning_CVPR_2019_paper.html)。11篇新增PDF已正式入库并同步飞书，INVASE、Reweighted ADMM未取得PDF，不计作已入库。相关工作与阅读深度见 [四候选相近文献](<调研 Search/文献调研 Literature Search/文献调研 Literature Search Deep Regularization.md>)。

## 六、正则参数与选模规则

### （一）统一规则

固定预算时，各方法使用同一个k。选择器正则、ρ、优化参数和下游模型的配置只用训练/验证信息选择；选定配置后才计算测试指标。相同的是选择准则与可比预算，不要求不同方法采用相同数值的λ或同一范围。测试分数不用于选择checkpoint、路径位置、score公式或保留数。

### （二）方法论文的主比较与受控对照

主表回答在原评测规则和相同调参预算下，哪种方法的表现更好。跨基准固定我们的方法定义、每列一个 gate、列分数、训练阶段和预先声明的候选范围。每套基准内部固定可见数据、划分、列预算、预处理规则、指标、种子、下游模型类别与搜索空间。允许各方法用自己的验证结果确定最终数值。一次完整管线拟合算一次候选，同样的候选次数未必意味着相同计算成本，另报训练时间和实际拟合次数。

| 基准与问题 | 主评估 | 参数选择与限制 |
|---|---|---|
| XOR、Ring 及混合任务能否恢复真实列 | 同一数据和折上的 Recall@k、找齐真列的折数 | 独立开发实例定参数，冻结后评价新种子。测试真值只用于评分，不用下游准确率替代恢复率 |
| [Feature-Selection-Benchmark 真实数据](ours-vs-lasso/real-benchmark/PROTOCOL.md)能否保留预测信息 | 沿用原随机森林、各数据集的 k 及原评分。五个二分类任务使用 AUROC 和平均精确率的几何平均 | 官方 valid 是最后的评价集。调参仅在 train 内再划分。缩量选列与完整训练集选列分列，无法核实同一划分时不合排名 |
| [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=16)扩列后能否改善预测 | 按输入条件和下游骨干分别比较，同一组的选择器都保留原始维数对应的 k | 每种输入、方法、骨干合计 100 次 Optuna 验证试验。按[原代码](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/tune_full_pipeline.py#L116-L172)联合搜索选择器与下游参数；全列只搜索下游。锁定配置后用 10 个种子重训完整管线 |

固定评估器对照回答哪些列本身更有用。每个数据设置使用同一预先给定的下游配置、训练日程和随机种子，每种方法按各自的排名取同样多的列后从头训练。优先沿用上游默认值，禁止挑对某个方法最有利的下游配置。若以联合调参所得排名做交叉检验，另标其选择过程。端到端 LassoFlexNet 只能直接回答整套管线的预测表现，导出排名后再训统一评估器的结果才能加入固定列预算的选择器比较。

机制消融另表回答增益来自哪里。对照直接预测 Y 和从带噪标签预测 Y 时保留同样的 X 预训练；移除 X 预训练单独比较。去掉 ADMM 时保留 gate 和读出以隔离稀疏约束。固定 gate 为 1 时用列权重范数排名，与无 ADMM 的可训练 gate 对照，避免把失去 gate 后一并失效的 ADMM 归为 gate 的贡献。共享划分、训练预算和下游配置，报告对应任务的配对差值。

同一数据集的多个噪声条件先在数据集内部汇总，再按数据集等权汇总名次。不同指标和不同评测器分表，标明共同覆盖范围、缺失项和失败项。Higgs 已用来开发方法和检查代码，后续结论还需在未据此改动方法的其他数据集上确认。[Higgs 实验协议](ours-vs-lasso/neurips23-higgs/PROTOCOL.md)记录本次限定范围。

原论文LassoFlexNet采用最多200轮预训练、每个λ最多100轮，两个阶段patience为20。其λ起点搜索区间为10⁻⁸至10⁻⁶，终点倍率为10³至10⁵，使用幂间隔路径；这些是作者设置，不能直接当作我们PQI的搜索范围。M、路径长度、EMA和具体骨干配置在获得可核实实现后冻结，不能凭缺失信息补成“官方默认”。TabZilla/TabReD所述40次搜索、ASHA与额外划分是另一协议，不替代B主实验的100次设置。

B主表不让每个方法自行选择不同k。若后续单列自动选预算实验，则所有方法在同一验证目标下选择支持数，并计入逐支持重训成本；该扩展不改变固定k主结果。

### （三）不同方法的正则选择

| **方法** | **需要选择的稀疏参数** | **本计划如何选择** |
|---|---|---|
| 原方案与前三候选 | 代码中的C或等价λ、ρ，以及所选PQI/scaling配置 | A在独立开发实例固定后确认；B按统一验证目标和预算搜索，完整记录映射到代码的名字、范围和实际目标 |
| 原版LassoNet | λ路径、M及网络配置 | 使用原生path或CV接口，保存选中状态与支持。B若重训统一下游，按下游验证结果选配置，不能用LassoNet自身得分代替 |
| ADMM-Lasso / ADMM-PQI | λ、ρ、M与路径/停止配置 | 第一阶段先与原版对齐结构和评价，再替换PQI。不假定比值惩罚的支持单调，有限候选由验证表现选择 |
| LassoFlexNet | 原生稀疏路径与其结构/优化参数 | 复用作者可核实协议，原生整模型与导出排名后的下游适配分开调参和报告 |
| Localized Lasso | λ₁图正则、λ₂平方L1及样本图参数 | 原文有这两个目标参数，不能误读成无须调参。B按训练局部系数聚合后的下游验证表现选择 |
| 其他baseline | 各自原生参数及必要的k | 复用既有或上游官方范围，按A/B各自评价准则与同等搜索预算选择 |

官方 [LassoNet接口](https://lasso-net.github.io/lassonet/api/) 的auto lambda_start只估计路径起点。普通path从稠密模型warm start，逐步增大λ，输出不同支持数的状态，需显式选择并load。ClassifierCV / RegressorCV按各折得分选best_lambda_；当前项目包装器则取path上val_loss最低状态。两者均不是脱离验证数据的最优feature个数保证，也不能将路径跑到末端误当成已选最优模型。

若固定外部预算K，路径未必恰好经过每个整数K。采用排名Top-K或从满足预算的路径点选择时，明确二者不同，不以辅助变量零数冒充已选择K个有效输入。ρ控制一致性，不代替λ的统计正则作用，M控制hierarchy，也不等于预算K。

## 七、有效比较与结果判读

A与B都固定数据身份、划分、随机性和任务定义。报告原始分数、最终排名、选择支持、有效模型路径与完整参数搜索记录。墙钟、峰值显存、模型/梯度求值量、全λ路径和per-sample状态开销一起记账；失败、超时和数值异常保留在覆盖统计中。

两块分别形成：A的任务×维度×方法排名恢复表，B的数据集×额外特征类型×比例×下游模型×方法预测表。主比较配对同实例、同划分和可比随机性，不以旧文献均值替代配对重跑。跨任务宏平均不扩大独立样本数，发现性调参和独立确认分开。

若A改善而B不改善，结论限于排名恢复，不能声称下游获益；若B改善而A不改善，可能是模型或数据条件带来的预测收益，不能反推恢复了真实支持。仅在特定数据/维度有效时按条件报告。排名正确也不保证固定旧模型的删除响应一致，真实支持与模型实际依赖须分别解释。

只做足以解释主要差异的机制检查：同起点比较一阶、纯平方项和两者之和；有效幅度的保持预测缩放；ADMM模型与副本残差；候选四的实际hierarchy违反量。它们服务于两块主结果，不替代数据集与baseline横向对照。不得只因Z稀疏或优化损失下降就宣布完成feature selection。

## 八、执行顺序与交付

1. 先核实四个合成任务五档高维的同种子、同折和相同训练行，复用匹配结果。原数据补 DOROTHEA 全量 Flow，并补齐本地 LassoFlexNet 的同预算缺口。
2. 再扩多分类和回归。用 Eye Movements 和 California Housing 核对损失、输出维数、每原始列一个分数及评分方向。多分类实现同时服务于第一套基准的四项固定划分数据。
3. 完成先行 6 项后，补齐 12 项的 72 个 MLP 条件。优先比较全列、单变量、RF、Lasso、LassoNet、Deep Lasso、XGBoost 选列及本方法。作者报告、本地同条件重跑、原生端到端和固定 k 适配分开标明。
4. 主表稳定后补 FT-Transformer 的 36 个条件、合成低维附录及机制消融。完整保留不利结果、缺失格与计算成本。当前不展开 DAG、TabZilla、TabReD。

正式成果包括两块主结果表、逐数据集/任务明细、搜索与选模依据、参数及数据版本、独立确认结果和必要诊断。完整计划的负责人、执行期限及全批总预算尚未分配，不编造承诺。计划初次交付时尚未启动训练；11月27日至28日用户进一步授权候选一及128维 ranking baseline 的代码实现与配对实验，实际状态见下方实施记录，不扩展为全部候选或下游实验已经开展。

## 九、通读复核、实施依赖与资料入口

本轮已通读方法稿与文献/benchmark稿，并统一以下问题：两块均为正式研究内容；固定k与验证选λ分开；排名恢复与下游预测分开；per-sample参数不使用测试标签支持无标签预测；真实数据原始列不冒充相关性真值；保留既有全部基线而非只列新增两篇。

执行前必须冻结的技术项如下，它们是研究实现依赖，不冒充已解决事项：

- 实际起跑的gate基线分支、快照与配置。main普通MLP、feature-selection入口和后续有效gate研究版本不同，不把任意一个旧版本自动提升为当前实验默认
- score 的绝对值位置、局部到全局聚合、非负scaling映射与刷新频率，保证开发和确认使用同一读出
- PQI实际目标、零点定义、维度归一化、c进入目标的位置及对应求解器，不能把L1软阈值当成完整比值近端
- 各方法 A/B 的搜索范围、路径长度、停止设置与公平预算。B 中 [Higgs 的六种输入](ours-vs-lasso/neurips23-higgs/TUNED.md)已完成 Flow 与全列 MLP 各 100 次搜索和 10 次整套初始化。其他数据集、方法和骨干仍需按协议核对覆盖范围
- Localized Lasso的任务适配和全局读出，STG/E2E-FS入口、DeepPINK输入依赖，候选三全局状态及批量缩放
- LassoFlexNet当前实现缺失、印刷算法2与hierarchy的待核一致性、TabZilla表格任务清单差异。保留方法必比身份，但代码未取得前记为待复现，不伪造结果

这些待核项决定能否开跑对应实验，不影响将两块研究问题、数据与选模协议作为计划发布。公开方法的完整版本、论文阅读范围、算法2的字面反例、旧代码清单及数据下载入口保留在 [Deep Regularization 四个候选相近文献](<调研 Search/文献调研 Literature Search/文献调研 Literature Search Deep Regularization.md>)。

主要执行依据：[本项目固定benchmark入口](https://github.com/DreamSoul-AI/Deep-Regularization/blob/555ba11e8872bd6618cd721bd3b08f7128db9e6b/Feature-Selection-Benchmark/main-benchmark.py)、[既有研究证据](https://github.com/DreamSoul-AI/Deep-Regularization/tree/e0626201327410f20037940658fec0ad60549273/docs/research/20260920-xor-ring-thread)、[十二真实数据集原论文](https://papers.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf)、[其数据与完整管线代码](https://github.com/vcherepanova/tabular-feature-selection)、[LassoFlexNet官方论文](https://proceedings.mlr.press/v306/lui26a.html)、[LassoFlexNet官方仓库](https://github.com/BorealisAI/lassoflexnet)。


## 沟通与同步入口

用户进一步确认保持方法、只做512维 ranking 对照后，已按10月报告恢复独立有效 gate 参照，复用保留的 canonical prox；与同数据上不改方法的现有一阶＋Fisher、LassoNet 比较，见 [有效 gate 的512维 Ranking 对照](<研究记录 Research Record/2026年11月28日 有效 gate 的512维 Ranking 对照.md>)。结果为有效 gate 的 XOR0%、Ring100%；并非历史驱动的逐位复现，也没有将外部 score 插入 canonical 目标。

后续实施更新见 [Baseline 修复与512维复核](<研究记录 Research Record/2026年11月28日 Baseline 修复与512维复核.md>)：mRMR 已修复并跑通；LassoFlexNet 完成本地数值二分类的文本可行变体，保留印刷算法2诊断，官方精确实现仍未取得；128维现为36条完整方法线，512维仅 XOR/Ring 的7条方法线。新512维采用公开 raw-gate 500/120轮，不能替代飞书10月有效 gate GRN-FS 或11月 A—L。现有报告和数学定义可支持有明确命名的后续重建，但本轮未实现 canonical 有效 gate 参照。

11月28日的 [Ranking Baseline 全量对照](<研究记录 Research Record/2026年11月28日 Ranking Baseline 全量对照.md>) 记录本轮实际设置、完整结果入口、Localized Lasso 的适配与数值核验，以及 LassoFlexNet 论文追加的比较清单。它是A部分128维、四任务六折的固定设置运行，不替代B部分12数据集的调参与下游协议。Localized Lasso 的任务适配及 STG/E2E-FS 等接口已在该范围内落实；LassoFlexNet 官方实现和 mRMR 编译依赖的限制仍须保留。

[AI 沟通流程](https://dreamsoul.feishu.cn/docx/BXz0dmV0QoNkjyxcO6Ec6ijencm) 保留讨论和决定的演进。完整沟通原件、用户配置、工具回执及论文 PDF 不随此文档提交。
