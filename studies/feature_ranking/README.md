# 特征排序实验

## 半监督实验与轻量结果

在仓库根目录运行以下命令。第一条只用 Python 3.11 及以上的标准库，校验高维收尾附件，从 5,184 条逐 Fold 记录复算相对普通监督的增益、三个 seed 的变化、负对数似然变化、边界命中差和停止判据。第二条需要项目测试环境。

```powershell
python -B -m studies.feature_ranking.verify_ssl_publication
python -B -m unittest tests.test_ssl_two_columns tests.test_softmatch_two_columns tests.test_consistency_two_columns tests.test_few_noise_ssl tests.test_ssl_label_grid tests.test_ssl_volume
```

[结果与分组图](<../../docs/记录 Records/研究记录 Research Record/2026-12-26 少标签与维度全表.md>) · [实验目录](../../docs/README.md)

- 两列分类从 [原始模型及训练](ssl_two_columns.py) 开始。对照包括[真实 X 隐藏标签复验](replay_ssl_two_columns.py)、[SoftMatch](softmatch_two_columns.py) 和[边界比较](consistency_two_columns.py)。
- 少标签实验先[准备输入](prepare_few_noise_ssl.py)，再运行[极少标签对照](few_noise_ssl.py)。最后一轮[准备嵌套划分](prepare_ssl_label_grid.py)，由[全表实验](ssl_label_grid.py)补齐新组合，[汇总程序](report_ssl_label_grid.py)合并复用结果。
- 运行记录中的 `.tmp` 命令保留当时的本机执行方式。GPU 登记包装、原始缓存、权重、样本池和逐样本预测留在本机。完整训练和原始数组复核需要匹配的数据指纹、运行环境及共享资源登记。新增大产物写入 `.shared/artifacts` 下独立目录。

## 2048 维合成扩样

2048维单轮合成扩样使用[`ranking_ssl_volume_gpu.py`](ranking_ssl_volume_gpu.py)，CPU语义检查用`python -m unittest tests.test_ssl_volume`。GPU执行需显式`--execute --workspace <已配置资源台账的工作区>`，并先准备原benchmark缓存；没有CUDA、登记或缓存时拒绝运行，不自动下载。默认只预检。完整报告由[`report_ssl_volume_gpu.py`](report_ssl_volume_gpu.py)复算，`--require-complete`要求864候选/288条件/36实例齐全。

[研究合同](<../../docs/高维单轮合成扩样 研究计划.md>) · [初步结果](<../../docs/记录 Records/研究记录 Research Record/2026-12-24 2048维单轮合成扩样初步结果.md>) · [收尾结果](<../../docs/记录 Records/研究记录 Research Record/2026-12-26 合成扩样收尾与两列验证方向.md>)。

数据seed×初始化seed的完整阶段清单准备使用 `python -I -B studies/feature_ranking/prepare_flow_crossed_initialization.py --output .tmp/新的准备目录`。此入口只用标准库读原数据合同／结果／检查点回执，写完整324条件清单和资源估算，不训练、不推断、不申请GPU。当前已补隔离训练／通用诊断／报告入口及Ring数据适配，无训练契约通过，真实GPU路径与Ring模型前向未执行。[完整合同](<../../docs/研究计划 Research Plan Deep Regularization 数据与初始化交叉配对.md>) · [准备与就绪状态](<../../docs/研究记录 Research Record/2026-12-19 数据与初始化交叉配对阶段准备.md>)。

后续工程准备已另补`ranking_flow_crossed_initialization`、`diagnose_flow_crossed_initialization`与`report_flow_crossed_initialization`，三者默认只预检；完整命令和未验范围见上述准备记录。`check_flow_crossed_preparation`核36数据与三个默认入口，不运行模型前向或训练。实际GPU训练需显式`--execute`与属于当前PID的有效`--lease-receipt`，本轮未执行该路径。

已有2048维XOR模型的输入置换诊断使用 `python -m studies.feature_ranking.diagnose_flow_label_permutations --output .tmp/新的诊断目录/run`。入口只做CPU单线程前向，需原18 Fold完整检查点、原512维数据和检查点哈希清单，不训练或改变原排名；覆盖三目标、预热／6000／12000共162状态。独立复算使用 `python -m studies.feature_ranking.report_flow_label_permutations --input .tmp/实际诊断目录/run --output .tmp/实际诊断目录/report`，需要父目录真实退出回执，完整包装命令见[运行记录](<../../docs/运行记录 Run Record/2026-12-19 XOR冻结检查点输入置换诊断.md>)。已保存诊断仅按相同协议和权重哈希复用。

离散 Y 候选的 CPU 检查使用 `python -m unittest tests.test_discrete_label_flow -v`。配对清单用 `python -m studies.feature_ranking.prepare_discrete_label_comparison --cases .tmp/all-baselines-512-20261128/cases --output .tmp/discrete-label-candidate-20261219/paired-plan.json` 准备。当前两个入口只做接口验证与数据身份锁定，完整训练状态见[候选记录](<../../docs/研究记录 Research Record/2026-12-19 离散标签生成候选与 Benchmark 接续.md>)。

GPU 分类配对由 [`compare_discrete_label_gpu.py`](compare_discrete_label_gpu.py) 执行，调用 `python -m studies.feature_ranking.compare_discrete_label_gpu --output .tmp/新的独立目录`。先按共享 GPU 台账登记，再启动单 worker；程序要求 CUDA，包含 GPU 更新一致性自检。默认复用 512 维 Ring/XOR 各六个 Fold，三目标分别 Auto C。完成后用 `python -m studies.feature_ranking.report_discrete_label_gpu --input .tmp/实际运行目录 --output .tmp/实际运行目录/report` 复算选档、排名和图。不得复用已初始化目录覆盖旧结果。

Covertype 七分类与1024/2048维扩展使用 [`compare_discrete_label_extended.py`](compare_discrete_label_extended.py)：`python -m studies.feature_ranking.compare_discrete_label_extended --output .tmp/新的独立目录`。默认串行完成Covertype四种扩列条件、三目标选列和相同下游MLP三次初始化，再完成Ring/XOR两种维数各六个Fold。完整输出由 `python -m studies.feature_ranking.report_discrete_label_extended --input .tmp/实际运行目录 --output .tmp/实际运行目录/report` 复算。中断后仅复用冻结协议一致的已完成分支，未完成的选择器从固定种子重新开始；不宣称中途优化器状态无缝恢复。`--stage real`／`synthetic` 是分阶段入口，应使用不同输出目录，部分阶段不能当作完整报告通过。

固定预热的2048维配对由 [`compare_flow_postwarm_paired.py`](compare_flow_postwarm_paired.py) 执行：`python -m studies.feature_ranking.compare_flow_postwarm_paired --output .tmp/新的独立目录`。先登记GPU，默认12个任务/Fold、三目标全覆盖，保存预热模型与AdamW，比较C=0及原所选C的6000步，旧另外两档不重扫。完成后用 `python -m studies.feature_ranking.report_flow_postwarm_paired --input .tmp/实际运行目录 --output .tmp/实际运行目录/report` 独立复算并生成候选模型/原始列号清单。此入口不改变默认Auto；残留的不完整checkpoint拒绝覆盖。[已验阶段](<../../docs/研究记录 Research Record/2026-12-19 2048维预热后配对诊断.md>)。

2048维18个配对Fold与训练时长比较由 [`ranking_flow_seed_duration.py`](ranking_flow_seed_duration.py) 执行：`python -m studies.feature_ranking.ranking_flow_seed_duration --output .tmp/新的独立目录`。需要前两阶段本地结果及完整预热检查点，默认引用目录可用`--reference`和`--warm-reference`指定。先登记单GPU资源；三个数据／模型seed各六个Fold，每组原三档Auto在6000步选C，再保留模型、AdamW、Z/u及新随机序列尾段继续至12000。已完成分支或所存6000步可复用，不保证任意中途崩溃恢复。全量结束后用 `python -m studies.feature_ranking.report_flow_seed_duration --input .tmp/实际运行目录 --output .tmp/实际运行目录/report --check-checkpoints` 核数据、选档、完整终点状态和图。[实际执行状态与资源回执](<../../docs/运行记录 Run Record/2026-12-19 2048维18 Fold与延长训练GPU运行.md>)。

在仓库根目录运行命令。模型、门控和评分实现位于[项目源码](../../src/deep_regularization/)，已验证结果见[实验看板](<../../docs/实验看板 Deep Regularization.md>)。

仓库里的 512 维证据可以直接核对。核验只读取已有分数、标准答案和汇总结果，使用 Python 标准库。

```console
python -m studies.feature_ranking.verify_baseline_evidence docs/ranking-dashboard/512
```

| 要做什么 | 阅读位置 |
| --- | --- |
| 比较少量高斯响应及四路直拼 | [2048 维配对与复跑](<../../docs/研究记录 Research Record/2026-12-14 2048维少量高斯响应与直拼.md#复跑>) |
| 对原始投影扫 C 并对照 7 与 15 个高斯响应 | [2048 维配对复跑](<../../docs/研究记录 Research Record/2026-12-14 原始投影扫 C 与高斯基增宽.md#复跑>) |
| 复跑 2048 个原始 X 乘 gate 后直投 128 维 | [架构与排名](<../../docs/研究记录 Research Record/2026-12-14 2048维原始 X 直投影.md#配对和复跑>) |
| 比较 2048 维训练阈值与终点排名中的 A | [四组配对与复跑](<../../docs/研究记录 Research Record/2026-12-14 2048维 ADMM 去掉 A 的配对.md#复跑>) |
| 在 2048 Ring 和 XOR 复验去掉前置 LayerNorm 或 RMSNorm | [配对排名与复跑](<../../docs/研究记录 Research Record/2026-12-14 2048维去除前置归一化.md#复跑>) |
| 在 1024 Ring 对照 LayerNorm、无归一化与 WeightNorm | [排名和 gate 干预复跑](<../../docs/研究记录 Research Record/2026-12-14 Ring 的 LayerNorm 与 WeightNorm 消融.md#复跑>) |
| 比较前置 G 在 Linear 后加第二个 LayerNorm | [输入结构和复跑](<../../docs/研究记录 Research Record/2026-12-14 前置 G 的第二层 LayerNorm 消融.md#复跑>) |
| 补跑 8→6，与原 8→4 和 8 路直连对照 | [逐 Fold 增减和复跑](<../../docs/研究记录 Research Record/2026-12-14 前置 G 的六路投影消融.md#复跑>) |
| 复跑前置 G 的 8 路直连、时间 MLP 与直接预测 Y | [输入、时间和目标函数对照](<../../docs/研究记录 Research Record/2026-12-14 前置 G 的输入压缩与时间编码消融.md#复跑>) |
| 比较两种前置归一化与静态 LayerScale、时间残差门 | [四组配对与复跑](<../../docs/研究记录 Research Record/2026-12-14 前置归一化与残差缩放完整消融.md#复跑>) |
| 固定前置 Q，只比较 AdaRMSNorm 和 AdaLN | [配对排名及复跑](<../../docs/研究记录 Research Record/2026-12-14 前置 Q 的 AdaLN 与 AdaRMSNorm 消融.md#复跑>) |
| 在原 Q 上只把 AdaRMSNorm 放到 Linear 前面 | [配对排名及复跑](<../../docs/研究记录 Research Record/2026-12-14 原 Q 的前置 AdaRMSNorm 消融.md#复跑>) |
| 在原 G 上只把 AdaLN 放到 Linear 前面 | [配对排名及复跑](<../../docs/研究记录 Research Record/2026-12-14 原 G 的前置 AdaLN 消融.md#复跑>) |
| 在原 G 上比较 8→4 与 32→4 局部时间基 | [1024、2048 维配对对照与复跑](<../../docs/研究记录 Research Record/2026-12-14 原 G 的 32 路局部时间消融.md#复跑>) |
| 复跑 2048 维 G 和时间 MLP 版的六档 C 对照 | [扫参和排名诊断](<../../docs/研究记录 Research Record/2026-12-14 2048维 G 的 XOR 排名与 C 扫描.md#复跑>) |
| 复跑 G、Q 的双层 FFN 和时间编码消融，含 2048 维 | [配对结果和复跑](<../../docs/研究记录 Research Record/2026-12-14 G 与 Q 的双层 FFN 和时间编码.md#复跑>) |
| 保留 G 的 AdaLN，仅将 LayerScale 换成时间残差门 | [直接时间门 R 与复跑](<../../docs/研究记录 Research Record/2026-12-13 G 用时间残差门替换 LayerScale.md#复跑>) |
| 固定单层 G，比较 AdaLN、AdaRMSNorm 和时间残差门 | [G 单层残差配对与复跑](<../../docs/研究记录 Research Record/2026-12-13 G 单层残差的归一化与时间门.md#复跑>) |
| 在 LayerScale 上加 SwiGLU、时间残差门和 RMSNorm | [逐项对照与复跑](<../../docs/研究记录 Research Record/2026-12-13 LayerScale 与 SwiGLU 逐项对照.md#复跑>) |
| 比较单层和双层残差块有无 128 维缩放 | [固定 C 的 LayerScale 与双层 FFN](<../../docs/研究记录 Research Record/2026-12-13 固定 C 的 LayerScale 与双层 FFN.md#复跑与核验>) |
| 固定 C，单独改变残差、激活、归一化或时间编码 | [512 与 1024 维骨干消融](<../../docs/研究记录 Research Record/2026-12-13 512与1024维固定 C 骨干消融.md#复跑与核验>) |
| 比较同一固定 C 与逐 Fold Auto，并检查 Ring 的 8→4 投影 | [固定 C 消融与复跑](<../../docs/研究记录 Research Record/2026-12-13 512维固定 C 与输入投影消融.md#复跑与核验>) |
| 查看相同样本下 512 和 1024 维的真值排名与训练曲线 | [512 维复验与跨维度对照](<../../docs/研究记录 Research Record/2026-12-13 512维骨干与正则化后排名.md#复跑与核验>) |
| 查看联合 AdaLN 和 H3 的训练、验证误差与排名曲线 | [原选中档的配对回放](<../../docs/研究记录 Research Record/2026-12-13 1024维骨干训练曲线与过拟合.md#复跑与核验>) |
| 保持 Y 预热 50% 列 dropout，比较 ADMM 期间关闭与继续使用 | [1024 维配对结果与复跑](<../../docs/研究记录 Research Record/2026-12-13 1024维 H3 正式训练列 dropout.md#复跑与核验>) |
| 对比 H3 风格前馈残差的正余弦时间与标量时间 | [1024 维结果与复跑](<../../docs/研究记录 Research Record/2026-12-13 1024维 H3 时间条件与门控残差.md#复跑与核验>) |
| 核对 LayerNorm、AdaLN、去掉入口时间与 X/Y 联合编码 | [1024 维对照与复跑](<../../docs/研究记录 Research Record/2026-12-13 1024维中间层时间调制与联合输入.md#复跑与核验>) |
| 核对训练软阈值、终点分数与实验产物 | [代码架构与关键变量](<../../docs/开发 Development/代码架构设计 Code Architecture Design Deep Regularization.md>) |
| 核对 128 维 baseline 的依赖、数据和命令 | [128 维 baseline 记录](<../../docs/研究记录 Research Record/20261128-baselines-128/README.md>) |
| 核对或刷新 512 维对照 | [512 维证据说明](../../docs/ranking-dashboard/512/README.md) |
| 校准正则范围并比较 LassoNet 起点 | [512 维正则扫描与复跑](../../docs/ranking-dashboard/penalty-sweep/README.md#512-维稠密校准试跑) |
| 分别运行平方、交叉项的 auto 对照 | [512 维 Auto Poly 排名与复跑](<../../docs/研究记录 Research Record/2026-11-29 512维 Auto Poly 排名.md>) |
| 复跑残差、平方衰减或 LassoFlexNet 编码对照 | [512 维残差与显式分支先导](<../../docs/研究记录 Research Record/2026-11-30 512维 残差与显式分支先导.md#核验与复跑>) |
| 复跑逐列线性投影后的拼接与求和 | [1024 维条件 Flow Matching 拼接与求和](<../../docs/研究记录 Research Record/2026-12-12 1024维逐列投影拼接与求和.md#复跑>) |
| 复跑旧 32 通道与逐列线性投影的受控对照 | [512 维条件 Flow Matching 新旧模型消融](<../../docs/研究记录 Research Record/2026-12-12 512维条件 Flow Matching 新旧桥接消融.md#复跑>) |
| 复跑原始输入的 warm-up dropout 或渐进 C | [512 维原始输入 gate 训练对照](<../../docs/研究记录 Research Record/2026-11-30 512维 原始输入 gate 训练对照.md#协议与核验>) |
| 复跑原数据上的无标签 VAE 特征选择 | [512 维 VAE 特征选择](<../../docs/研究记录 Research Record/2026-11-30 512维 VAE 特征选择.md#证据与复跑>) |
| 检查无正则 Flow Matching 的无条件采样 | [512 维无正则 Flow Matching 生成检查](<../../docs/研究记录 Research Record/2026-11-30 512维 无正则 Flow Matching 生成检查.md#复跑>) |
| 查看候选二到四的复跑参数 | [候选方案配对排名](../../docs/ranking-dashboard/candidate-followups/README.md) |
| 按文档运行现有代码测试 | [代码验证入口](<../../docs/开发 Development/README.md>) |

模型相关命令沿用已有 PyTorch 环境。额外比较所用的包见 [requirements-baselines.txt](requirements-baselines.txt)，依赖按各实验需要准备。复核旧 checkpoint 时，沿用运行记录里的数据与源码版本。若有效 gate 的旧记录引用了更早的驱动，可在 `python -m studies.feature_ranking.verify_effective_gate` 中通过 `--runner-source` 传入归档脚本核对哈希。

Windows 上复用共享 Conda 的 PyTorch 环境时，包含两者的训练入口先导入 PyTorch，再导入 NumPy。启动 GPU 批次前，用同一个解释器做 NumPy 矩阵乘法和 CUDA 张量预检。这个顺序已避开本机 BLAS 初始化错误 `0xC06D007E`。
