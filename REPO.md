# Deep-Regularization 仓库约定



Research evidence and reproducibility notes. Consult the retained research index and existing execution restrictions below.



## 研发入口



- [项目首页](README.md) 维护用途、安装和使用方式。

- [研发文档导航](docs/README.md) 定位现行设计、计划与历史记录。



## XOR / Ring thread integrated — 2026-09-20



The user requested summarizing this research thread into main. The bounded integration contains documentation and evidence snapshots, not a replacement of main's model implementation. Start with [the thread summary](docs/research/20260920-xor-ring-thread/README.md), [meeting report](docs/research/20260920-xor-ring-thread/MEETING_REPORT.md), and [provenance](docs/research/20260920-xor-ring-thread/PROVENANCE.md).



- New experiments have been paused by the user since 2026-09-18. This documentation integration does not authorize training, inference, tuning, retries, paper rewrites, or default promotion.

- The audited research ledger is 4080 selectors; 24 earlier selected-support refits are separate.

- GRN-FS-Five-v1 and Five-SlowPath-v1 are retained research candidates. Ring gains are established in their stated comparisons, but the original joint non-regression gate and minimality claim remain unmet. High-dimensional XOR and DAG limitations must remain visible.

- Legacy-poly2 (old Ring full polynomial configuration) and WN-legacy (raw-input historical path) are different references. Do not splice their results into one curve or claim exact historical runtime recovery.

- Gate/score theory, A/D controls and passive alternative-score diagnostics were already discussed on 09/06. An active gradient-score feedback algorithm remains unimplemented; distinguish it from completed diagnostics.

- Use Top-k recovery as the primary metric. Preserve dataset identities, pairing limitations, failed screens, and the distinction between retained versions and promoted defaults.

- Source snapshots preserve original bytes and may contain links specific to their original workspace. They are evidence, not runnable main modules. Full checkpoints and runtime artifacts remain in the integration research workspace.



The original research workspace keeps retained research under `research/legacy-migration/`. Do not alter or retire that workspace as incidental cleanup. This main worktree contains a portable report/evidence package with a standard-library verifier; see its README for the verification command.



## Workspace 采用记录



- 来源 [Workspace 098bd2e](https://github.com/DreamSoul-AI/workspace/tree/098bd2eccf23eb1e6d77a3eec6db51e6bc387daf)。采用范围为Learnings 命名与分发、文档规范配置、长作业检查点与恢复、调研、研究计划与研究结论归档。项目专用流程见本文件。

- 单项更新：[Workspace 65657c5](https://github.com/DreamSoul-AI/workspace/tree/65657c50cf6d98ac1898ae0183cb9ca98498e0a9)。采用旧对话重读、新对话定位、文档主动补链接、浏览器收尾、飞书专节及 CLI 任务临时目录、共享资源主动检查；保留项目专有约定和原整版基线。共享 data/models 直接复用，仅 artifacts 按仓库隔离，接入示例见 [Workspace 教程](https://github.com/DreamSoul-AI/workspace/blob/main/templates/software-engineering/examples/shared-resources/README.md)。

- 单项更新：[Workspace f01fab8](https://github.com/DreamSoul-AI/workspace/tree/f01fab8598f570a45eca8320e546d636268b700a)。采用通用文档规范及飞书/GitHub 平台章节入口、首次接入默认值和已有选择保留、代码架构设计与代码结构设计并列命名；图表简洁要求随通用规范读取。保留本项目专有约定、既有文档路径及原整版基线。[规范分发副本](https://github.com/DreamSoul-AI/workspace/blob/f01fab8598f570a45eca8320e546d636268b700a/%E6%96%87%E6%A1%A3/%E8%A7%84%E8%8C%83/%E9%80%9A%E7%94%A8/%E9%80%9A%E7%94%A8%E6%96%87%E6%A1%A3%E8%A7%84%E8%8C%83.md)。

- 单项更新：[Workspace b21fec8](https://github.com/DreamSoul-AI/workspace/tree/b21fec8aad842db7b8fd11042554e560dbe4b49d)。共享资源仓内入口推荐 `.shared/data`、`.shared/models`、`.shared/artifacts`；数据和模型按资源组织，产物按项目隔离，路径仍按项目配置。保留原整版基线及项目约定。
- 单项更新：[Workspace 823d496](https://github.com/DreamSoul-AI/workspace/tree/823d4965035899d66a2d57751f1d28fbf934f99a)。采用临时产物与共享入口分工、资料根定位、目录升级检查、双端文档先改本地及面向读者的汇报；源码、测试、项目 docs 与专有约定保留，原整版基线继续沿用。
- 单项更新：[Workspace ea16de5](https://github.com/DreamSoul-AI/workspace/tree/ea16de5eda676aadaeefc1897ce0b83c062de2b6)。采用常规问题直接处理、结合目标和进度主动建议下一步；Knowledge 能力更新沿 [Workspace 教程](https://github.com/DreamSoul-AI/workspace/blob/main/资料/教程和工具/使用教程.md#workspace-与-knowledge-更新) 默认接入，保留通用与个人来源、项目专有约定和原整版基线。
- 单项更新：[Workspace f020aa5](https://github.com/DreamSoul-AI/workspace/tree/f020aa5b6965766f7308fa31b0836e478c9da914)。采用加粗只包文字、所有标点放在外面的统一写法，移除未采用的本机配置默认目录及专门忽略项；配置位置和相应保护沿用项目约定，保留其他规则及原整版基线。
- 单项更新：[Workspace a9da11e](https://github.com/DreamSoul-AI/workspace/tree/a9da11e30412aa3ec52a88cf76150da129b5063b)。文档按用途和目标读者组织正文，补齐独立阅读所需的背景与依据；保留原整版采用基线及项目约定。
- 本轮适用更新：[Workspace 84f9696](https://github.com/DreamSoul-AI/workspace/tree/84f969679eb06b7d742ee7b384c13e371df9d425)。核对并合并当前适用的共用规则，补充新对话项目选择和按场景理解输入的约定，保留项目专有内容、个人配置、现有布局及原整版采用基线。
- 2026年11月29日适用增量：[Workspace 0539f70](https://github.com/DreamSoul-AI/workspace/tree/0539f70a3298fdbde255b9bcb5c9f61cd46cf961)。采用关联资料工作区轻读入口与主任务、临时实验分区约定。正式来源 [8ff6eef](https://github.com/DreamSoul-AI/workspace/tree/8ff6eefc7ac1aaa3306eab0e3c18451e04ee5f72) 随后更新采用记录和教程入口，适用模板内容一致。保留项目专有约定和原整版采用基线。

## 候选一代码与排名初测，2026年11月27日

本次用户明确授权建立独立分支、修复代码并测试候选一，只做 feature ranking。新增[运行入口](experiments/ranking_taylor_fisher.py)及[实现与结果记录](<docs/研究记录 Research Record/2026年11月27日 候选一 Ranking 初测.md>)。已完成128维 XOR/Ring 的配对初测；这项授权不扩展为候选二至四、下游重训、完整参数搜索或默认版本提升，原历史证据不改写。

## 原方案复现与候选一排名对照，2026年11月28日

用户随后要求先复现原方案，再比较一阶及一阶加二阶。已完成固定公开版本的128维四任务、6折、500/120轮排名复现，并逐参数核验24个原训练结果；[本轮记录](<docs/研究记录 Research Record/2026年11月28日 原方案复现与候选一 Ranking 对照.md>)保留总表、实施差异和证据。范围仍限ranking，不改变下游、其他候选或默认提升的执行边界。

## Ranking baseline 扩展授权，2026年11月28日

用户进一步要求跑齐原有 baseline、Localized Lasso，以及 LassoFlexNet 论文中应补的特征筛选比较对象。执行限定为上述同一批四任务、128维、六折的 ranking 比较，使用固定参数并登记原版/迁移设置、失败和缺失实现。可按实际空闲情况使用CPU或GPU；不干预其他任务，不启动下游重训练、其他候选或自动调参搜索。实现、全表与复跑入口见 [Ranking Baseline 全量对照](<docs/研究记录 Research Record/2026年11月28日 Ranking Baseline 全量对照.md>)。LassoFlexNet 缺少官方代码时保留待复现，不用猜写结果补行。

## Baseline 修复与高维复核新增授权，2026年11月28日

用户随后要求修复 mRMR 编译依赖、自行实现 LassoFlexNet，并核对会议所述512维失败及飞书项目文件夹。已完成 mRMR 原生构建与两个包装接口修复、数值二分类 LassoFlexNet 本地可行变体，以及公开 raw-gate 512维 XOR/Ring 对照；[记录与证据](<docs/研究记录 Research Record/2026年11月28日 Baseline 修复与512维复核.md>)区分官方代码、本地文本变体和历史版本。128维补齐为36方法、864条记录。飞书数学定义/10月报告使用有效 gate、canonical prox 等不同协议；11月 A—L 源码未找到，本次公开快照不替代其精确复现。范围仍为ranking，不包含下游、候选二至四、无界搜索或默认提升。

## 有效 gate 512维参照新增授权，2026年11月28日

用户要求按10月9日报告和数学定义恢复有效 gate 参照，再与 LassoNet 和现有一阶加二阶方案比较；随后明确“保持方法，只做512维对照”。新增独立参照入口，复用仓内保留的 canonical 数值求解器，不改既有方法或调参。完成512维 XOR/Ring 六折，现有两个方法复用同数据已验证分数，结果见 [有效 gate 的512维 Ranking 对照](<docs/研究记录 Research Record/2026年11月28日 有效 gate 的512维 Ranking 对照.md>)。这是按报告恢复，未取得10月原驱动，不能称为历史逐位复现；执行范围仍不包含下游或额外算法改动。

## 当前统一看板与512维全量授权，2026年11月28日

用户要求512维四任务跑齐全部已接入 baseline、核对原仓库commit，并采用一个持续更新的当前看板。[实验看板](<docs/实验看板 Deep Regularization.md>)为唯一当前汇总入口，日期记录保留追溯。范围为四任务×六折，既有方法和参数不改，新增原公开包装器的512维ρ200默认参照；旧ρ50行明确标作固定128配方扩维。所有完整/缺折/失败按实际证据显示，不以部分任务均值冒充四任务Macro，不扩展到下游、自动调参或其他候选。刷新入口为 `experiments/update_ranking_dashboard.py`。

用户随后要求保留原方案并运行 gate 阈值对照。沿用512维四任务六折和ρ50配方，先跑统一阈值，再比较 A × gate 与一阶、纯二阶、一阶加二阶各自乘 A 的结果。所有方法统一按最终 |s| 排名。原列范数、一阶和一阶加二阶复用同配方已核验分数。公式与结果写入现有看板，逐折数据见 [score 对照汇总](docs/ranking-dashboard/score-ablation-512/summary.json)。

后续软阈值实验分别比较四种评分乘 A 或不乘 A，在训练中启用或跳过软阈值。沿用上述数据、模型及预算。每对最终用同一评分排名，另保存统一 |s| 的读出以衔接上轮结果。跳过软阈值时各评分共用同一个训练模型，并保留 ADMM 的其余更新。结果仍在 [实验看板](<docs/实验看板 Deep Regularization.md>)。

当前读出约定为在训练终点计算设阈值的评分，从大到小排名。关闭软阈值时仍沿用同一公式。共有阈值的纯 gate 对照按 |s| 排，外部方法按原生评分排。既有128维、512维主表已从保存模型重算，旧 |s| 证据保留为历史。有软阈值的512维训练模型分别追加 q 和 Aq 的同模型排名对照。详见 [评分证据](docs/ranking-dashboard/score-readout/README.md)。

最新512维消融固定原方法阈值 C/(ρA) 及其数值保护，乘 A 与否只改变 soft 左边的输入。分别验证原训练后的排名评分、在 z 步改用评分、以及在 z 步改用 A(s+u)。前面的评分进阈值分母一组作为历史对照。新增结果及失败状态见 [固定阈值对照](docs/ranking-dashboard/fixed-threshold-512/README.md)。

用户明确要求在训练 z 步去掉右侧分母的 A。512维继续用同一组 Aq 左输入和原训练配方，将 C/(ρA) 与 C/ρ 配对重训。最终两组用相同的软阈值公式读出，结果与此前只改最终读出的实验分开记录。

后续用户要求固定原训练并用独立数据种子比较排名。使用数据种子1–5及128、256、512、1024维，每折只训练一个原方法模型，复用既有评分与 soft 读出。按数据种子汇总 Gate、一阶、纯二阶和一阶加二阶的配对差值。旧512维种子0仅用于复现核验。看板汇总，逐折证据见 [多种子对照](docs/ranking-dashboard/seed-sweep/README.md)。

## 候选二至四的排名验证，2026年11月29日

用户确认候选一暂缓，要求对比不乘与乘第一层列范数的 gate 排名，并启动候选三、四。已在固定原模型上完成两档训练强度的多种子配对读出，另外检验了有效幅度一致性坐标。候选三完成 128／512 维初测和 512 维五种子续训。候选四完成相同骨干的组 L1 与组 L1/L2 短程 ADMM 初测，层级副本和导出权重可行，原始训练参数仍有一致性残差。后续需先与原生 LassoNet 对齐 L1 路径。见 [候选二至四对照](docs/ranking-dashboard/candidate-followups/README.md)。实验仍限特征排名。
- 2026年11月30日适用增量：[Workspace a399b6a](https://github.com/DreamSoul-AI/workspace/tree/a399b6a1a042b2fdce26e1af98ccaa6c4b5f429d)。采用按项目及个人入口查询模糊词库、明确纠正后合并去重及保留来源记录的条款；共用规范沿已有入口读取，保留项目专有约定、原整版基线、个人配置和业务代码，不分发个人词条。
- 2026年12月3日适用增量：[Workspace 34604a9](https://github.com/DreamSoul-AI/workspace/tree/34604a98e4a17a4781ed70f4d051176bdc9efb0f)。采用目标模式、Python 环境核对、项目／仓库／个人词库查找与纠正写回规则，以及现有空白个人模板或示例的对话输入语言字段。共用文档与调研规范沿 Workspace 正式入口读取，保留项目专有约定及原整版采用基线。

- 2026年12月9日适用增量：采用 [Workspace 主动文档整理规则](https://github.com/DreamSoul-AI/workspace/blob/a4d06de9580ee3a7378373855d63b886ab8f6ffb/templates/software-engineering/AGENTS.template.md)。按独立主题、文档职责和当前／历史状态整理，保留项目专有约定及原整版采用基线。

## Ours vs Lasso 同步与稳定性对照，2026年11月30日

用户要求汇总并持续同步一帆侧实验进展，建立 [ours-vs-lasso](docs/ours-vs-lasso/README.md) 专题；采用团队现有 LassoFlexNet 本地复现，不重复茂哥已经完成的实验。每个后续工作阶段先获取远端进展，按数据、参数、种子和读出核查重复，再提交代码和轻量证据。完整检查点、训练输入与运行环境留本地。该约定不创建无人值守的周期任务。

本次新增范围仅为候选4的两个 ADMM-L1 稳定性对照：去掉稀疏阶段 SGD 动量，其他条件保持不变，复用四份11月29日已完成对照；主指标仍为 Top-K 恢复。完整软件预检后冻结，训练、审计和报告合计最多两小时，不自动重试、扩展或运行 PQI。LassoFlexNet 复用原有24折分数并核对数据与源码身份，明确为非官方可行变体；没有新训练或下游重训。当前状态和证据从专题入口查看，历史暂停和失败记录保留。

本轮已完成并独立核验：两次新ADMM-L1训练约10.9分钟，Recall@2为0%/0%、无边界并列。绝对B–Z差距从360.897降至约0.0154，但相对差距仍为100%，不宣称充分一致或ADMM收敛。721项软件检查、34个输出哈希及258次更新回放通过；既有记录不变，本轮关闭，不追加训练或默认提升。

## 有效gate warm-up新增授权，2026年11月30日

用户在XOR只读审计后要求尝试warm-up。新增范围为[六折XOR512的配对对照](docs/ours-vs-lasso/warmup-20261130/PROTOCOL.md)：120轮仅BCE再120轮ADMM，与全程240轮ADMM比较，固定其他设置；记录环境差异，不重复团队已有baseline。此授权覆盖所需实现、针对性测试、12次拟合、核验和同步，不扩展到其他任务、参数扫描或PQI。

该对照已完成并核验，两组六折最终恢复率均0%。恢复数据与历史NPZ哈希不一致，训练前已明确限定为本轮两臂配对，不声称历史数据精确相同；协议保留预检失败和修订。本轮关闭，未提升默认模型或追加实验。

## 有效 gate 恢复旧版训练设置授权，2026年11月30日

用户随后要求恢复旧版 Mish、dropout 和 weight decay，保留有效 gate，检验 XOR 排名。[本轮协议](docs/ours-vs-lasso/legacy-recipe-20261130/PROTOCOL.md)限定为两种既有日程各六折、共十二次新拟合；直接复用上一轮十二份已核验对照及相同输入。其余模型、有效坐标、canonical ADMM、参数和总训练量固定。仅判断整组设置的作用，不扩展为单因素扫描、其他数据种子、下游或默认提升。

本轮已完成并核验：[全程ADMM为25%、预热后ADMM为16.67%](<docs/研究记录 Research Record/2026年11月30日 XOR512旧版训练设置对照.md>)，相同输入的原保存对照均0%。分别两折、一折命中，多数折仍失败；只建立整组设置在当前数据上的局部收益，未证明单因素因果或跨数据稳定性。本轮关闭。

用户随后确认进行 Mish、dropout、weight decay 三因素消融。[配对协议](docs/ours-vs-lasso/recipe-ablation-20261130/PROTOCOL.md)沿用同一批六折输入、有效 gate 与两种日程，全开和全关的 24 份端点直接复用，补齐六种缺失组合，按最终 Recall@2 比较单项收益与组合效应。

用户根据消融结果确认[当前有效 gate 配方](docs/ours-vs-lasso/current-dropout/PROTOCOL.md)采用 ReLU、旧版两类 dropout、240 轮全程 ADMM、零 weight decay。128/512 维四个任务及既有 DAG 的两套标注按六折与关闭 dropout 配对验证。512 维 XOR 直接复用。

用户要求将同一配方的 dropout 开关对照延伸至更高维度。[高维协议](docs/ours-vs-lasso/current-dropout/highdim/PROTOCOL.md)覆盖 1024、2048 维的四个合成任务，每档每任务一个数据种子、配对六折。[维度折线图与结果](docs/ours-vs-lasso/current-dropout/dimension-benchmark/README.md)保留完整原始数据。当前研究的主要对照为神经选择器与神经网络归因。可视化保留非 NN 方法作为参照，合成任务的显示顺序为 XOR、RING、XOR+RING、XOR+RING+SUM。真实数据历史 ROC 的统一下游评测器依据原协议标注。
