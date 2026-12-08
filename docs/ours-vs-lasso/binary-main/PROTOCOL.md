# 三张主表的二分类实验口径

只训练已有的数值二分类模型。多分类、回归只抄录原论文或用已公开预测复算。DAG 不在本轮范围。所有试验共用本地一张 RTX 3060 Ti，CPU 分担传统基线、神经网络基线与结果验证。没有按测试分数删种子或选择配置。

## 冻结选择器

[数值实现](https://github.com/diaoenmao/Deep-Regularization/tree/2c376cbf3d009ca5c660ea90db4f50028864bde6/docs/ours-vs-lasso/flow-dimension-dag/source/numerical)由 Git 对象逐字节校验。32 通道 MLP 先做 1,500 步 X 去噪，再做 3,000 步带 50% 特征 dropout 的 Y 去噪，最后 6,000 步加入 ADMM。后两阶段 AdamW 学习率均为 0.001，ρ 为 0.03，每 32 步更新近端变量，按门控绝对值乘首层对应列组的范数排序。只搜索已有正则系数 C 的倍数。纯 Ring 默认 C 为 0.02043550834，其余为 0.02193534747。

[本地 LassoFlexNet](../LASSOFLEXNET.md)使用数值二分类版本，初始化 1，内部按类别分层划出 20%，在 12 个正则路径点上按验证 BCE 选模型，读取跳连系数绝对值。该实现与论文原生端到端数字分列。

## 表 1 的划分与验证

按[原生成器](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/src/data.py)独立生成每个条件的 1,000 行。评测数据种子为 0，按原始行序分六折，每个方法接收相同的 833 或 834 行及同一列置换。Flow 接收映射到 [−1, 1] 的输入。其余方法沿用项目已有的训练折标准化。模型内部的留出仍由方法自己处理。512 维已有模型从[逐折分数](../../ranking-dashboard/512/verified_results.jsonl)重算，并核对每折支持集位置。mRMR 采用原版 top-k 接口，本轮包含 512 维。

对每项合成任务，另用生成种子 1729、1,024 维第 0 折作为开发样本，只以这份独立合成数据的真值选 C。候选按 1、0.25、2 倍排序，开发集 Recall@k 同分时优先靠前者。同一任务锁定后用于全部五档维度。该搜索可使用模拟器真值，不能将这种选参能力外推到真实任务。六折都保留，各档报告样本标准差和找齐折数。六折不是六份独立生成的数据。

归因法共享一次训练的网络，归因样本取自训练折均匀间隔的 128 行。RF 和 TreeSHAP 共享 500 棵树。基线默认种子 51966，Flow 初始化 0。不同方法保留各自约定的内部种子，配对依据是数据、折与列置换。相同重要性按置换后的稳定列序处理，逐折另保存同分上下界。官方已发布的 [21 个方法](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/tree/8bebfde4cf51554393cda904e088e3f64ad3e350/results)按原数单列，避免混合不同实验协议。

## 表 2 的划分与验证

采用[原评估程序](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/real-data-benchmark.py)的训练、留出行、选列数和 500 棵树。种子 51966。评价环境锁定 NumPy 1.24.4、SciPy 1.10.1、scikit-learn 1.3.2，按原脚本的 float32 精度计算分数和名次。现有 21 种方法优先从[归档预测](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/tree/8bebfde4cf51554393cda904e088e3f64ad3e350/results/external-data)复算，逐项核对 AUROC、平均精确率和标签序列。原归档的缺失不记零分。Mice Protein 和 COIL-20 不计算跨划分排名。

用相同的 75% 官方训练行比较原参数和 0.25 倍正则，MADELON 另试 2 倍。复用[缩量阶段的分数](../real-benchmark/evidence/)，候选只在剩余 25% 官方训练行上按随机森林的主指标选优。固定分层种子 51966，开发阶段批量 64。选定后用全部官方训练行重拟合，默认胜出时复用原全量结果。DOROTHEA 只有默认配置，受显存限制两种选列器均用批量 16，全部 800 行仍保留。其余四项 Flow 全量批量 256，LassoFlexNet 在 ARCENE 和 MADELON 为 512，DEXTER 和 GISETTE 为 64。

DOROTHEA 的 Flow 缓存存于主机，按索引取回每个小批次。缩小规模的同种子检查要求权重、门控、近端变量、对偶变量和列分数完全一致。改变的是内存放置与批量，网络结构、训练阶段和步数不变。原表和验证选定表都保留，即使验证策略降低了测试成绩也不回退。

## 表 3 的模型与验证

[Higgs 原始协议与搜索记录](../neurips23-higgs/TUNED.md)覆盖 6 组输入，每组对全列和 Flow 各搜索 100 次。按验证 AUROC 锁定，使用种子 0 到 9 重新训练完整管线。训练、验证、测试固定为 62,752、15,688、19,610 行。另用默认 MLP 和种子 0、1、2 对照固定的各组列，目的是隔离选列和 MLP 搜索收益。固定配置对照只重训下游，不能当作三次完整选列。二者分开统计。

固定 MLP 为 100 × 100，dropout 0.1，AdamW 初始目标学习率 0.001，权重衰减 0.0002。按同一预处理、留出及验证早停评测。传统基线用 F 检验、L1 逻辑回归、200 棵深度 10 的树及直方图 XGBoost。神经选择器使用本地固定预算。1L Lasso、AGL 和 Deep Lasso 每阶段最多 40 轮，正则权重 0.1，AGL 两阶段，AM 最多 10 轮，只在论文提供的 50% 条件下运行。LassoNet 的路径倍数为 1.5。具体设置见[控制组入口](../../../experiments/ours_vs_lasso/main_higgs.py)。这些对照没有复制论文的整套超参数搜索。FT 下游只列论文值。

[NeurIPS 原表](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=7)与 [LassoFlexNet 定稿](https://proceedings.mlr.press/v306/lui26a.html)均保留原精度。LassoFlexNet 表 8 的输入定义和分类表注与公开评分代码的不一致见[原表核对](../neurips23-higgs/CLAIMS.md)。不能按对本方法更有利的一种解释直接宣称超越论文。
