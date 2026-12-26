# 研发文档导航

## 半监督分类与选列 · 2026 年 12 月 26 日收尾

[少标签与维度全表](<记录 Records/研究记录 Research Record/2026-12-26 少标签与维度全表.md>) · [冻结方案](<两列分类与半监督诊断 研究计划.md>) · [本地复算说明](../studies/feature_ranking/README.md)

Ring 和 XOR 各 48 组标签量与维度组合。相对普通监督，FixMatch 平均变化 −0.005 个百分点，SoftMatch 为 −0.287 个百分点。两者均为 0/96 组同时满足准确率提高至少 1 个百分点、三个 seed 均改善、负对数似然不升。

- 分类对照依次见[两列与隐藏标签](<记录 Records/研究记录 Research Record/2026-12-26 两列分类与半监督诊断.md>)、[SoftMatch](<记录 Records/研究记录 Research Record/2026-12-26 SoftMatch 两列分类对照.md>)、[边界比较](<记录 Records/研究记录 Research Record/2026-12-26 两列半监督边界比较.md>)和[极少标签与无关列](<记录 Records/研究记录 Research Record/2026-12-26 极少标签与无关列对照.md>)。
- 选列实验另见[512 维 XY 自举](<记录 Records/研究记录 Research Record/2026-12-24 512维XY自举排名实验.md>)和[2048 维扩样收尾](<记录 Records/研究记录 Research Record/2026-12-26 合成扩样收尾与两列验证方向.md>)。后者停在 460/864 个候选，只有 Ring 12 个、XOR 7 个 Fold 可做完整配对。

## 其他研究入口

当前统一入口：[Deep Regularization 实验看板](<实验看板 Deep Regularization.md>)。512维全部方法、四任务逐格结果、完成状态、原commit审计和证据入口在此持续更新；日期记录保留为历史，不再承担当前总表。

下一阶段方案：[数据seed×初始化seed完整交叉合同](<研究计划 Research Plan Deep Regularization 数据与初始化交叉配对.md>)。原seed值、2048上限和训练配方不变；配对清单已备、108条件复用、216条件拟新增，未启动训练。[实际准备与当前就绪状态](<记录 Records/研究记录 Research Record/2026-12-19 数据与初始化交叉配对阶段准备.md>)。

机制诊断：[2048维XOR既有162状态的真值／噪声输入干预](<记录 Records/研究记录 Research Record/20261219-flow-xor-label-permutation/report.md>)。离散检出3/18双列收益、其中1/18原排名漏选；多数状态未检出明确双列收益。[结论与具体反例](<记录 Records/研究记录 Research Record/2026-12-19 XOR真值利用与Gate排名诊断.md>)。

最新18 Fold复验：[2048维、原Auto ADMM、6000→12000步的总表与配对图](<记录 Records/研究记录 Research Record/20261219-flow-seed-duration/report.md>)。原离散5/6的优势在新增seed上没有稳定保持，Ring当前连续更好，XOR离散仅2/18。[研究结论与边界](<记录 Records/研究记录 Research Record/2026-12-19 2048维18 Fold与延长训练排名复验.md>)。

真实多分类与扩维参照：[Covertype共用下游、512→2048维排名与配对图](<记录 Records/研究记录 Research Record/20261219-discrete-label-extended/report.md>)。三目标均为gate＋ADMM＋Auto C，真实数据与synthetic指标分别判读。

后续完整诊断：[2048维同预热无ADMM／原ADMM、Auto候选保护与曲线](<记录 Records/研究记录 Research Record/20261219-flow-postwarm-paired/report.md>)，36组原终点参数数值完全复现，默认选档尚未修改。

Research evidence and reproducibility notes. Consult the retained research index and existing execution restrictions below.

| 任务 | 入口 |
| --- | --- |
| 项目说明与使用 | [README.md](../README.md) |
| 仓库专用工作约定 | [REPO.md](../REPO.md) |
| 查训练流程、评分和关键变量 | [代码架构设计](<代码架构设计 Code Architecture Design Deep Regularization.md>) |
| 查条件 Flow Matching 的输入、Y 与时间编码 | [条件输入与时间编码](<代码架构设计 Code Architecture Design Deep Regularization 条件输入与时间编码.md>) |
| 查源码、实验入口和证据格式 | [代码结构设计](<代码结构设计 Code Structure Design Deep Regularization.md>) |
| 特征排序命令 | [特征排序实验入口](../studies/feature_ranking/README.md) |
| 调研与证据 | [调研与证据](<调研 Search/README.md>) |
| 开发与验证 | [开发与验证](<开发 Development README.md>) |

现行设计与计划从对应入口维护。历史开发、运行证据和研究素材按原有记录定位，保留实际日期、版本及证据来源。

## Deep Regularization 研究计划

- [离散标签生成候选、CPU 验证与 Benchmark 缺项（2026-12-19）](<记录 Records/研究记录 Research Record/2026-12-19 离散标签生成候选与 Benchmark 接续.md>)
- [Flow 论文、分类 Y 训练及理论审阅（2026-12-19）](<记录 Records/研究记录 Research Record/2026-12-19 Flow 论文与分类训练审阅.md>)
- [研究计划与实验协议](<研究计划 Research Plan Deep Regularization.md>)
- [输入门控、LassoNet 与 ADMM 方法推导](<通用调研 General Search Deep Regularization 输入门控与 LassoNet.md>)
- [四候选文献、baseline 与 benchmark 对照](<文献调研 Literature Search Deep Regularization.md>)

当前计划包含四个候选，以及 feature ranking、LassoFlexNet 协议下游效果两块正式实验。11月27日至28日完成候选一初测和配对基线。11月29日暂缓候选一，并启动候选二至四的排名验证。

- [候选一 ranking 初测与实现记录](<记录 Records/研究记录 Research Record/2026年11月27日 候选一 Ranking 初测.md>)
- [原方案500轮复现与四任务ranking总表](<记录 Records/研究记录 Research Record/2026年11月28日 原方案复现与候选一 Ranking 对照.md>)
- [全部 ranking baseline、论文新增方法与运行限制](<记录 Records/研究记录 Research Record/2026年11月28日 Ranking Baseline 全量对照.md>)
- [mRMR 修复、LassoFlexNet 本地实现与512维版本复核](<记录 Records/研究记录 Research Record/2026年11月28日 Baseline 修复与512维复核.md>)
- [保持方法的有效 gate 512维 ranking 对照](<记录 Records/研究记录 Research Record/2026年11月28日 有效 gate 的512维 Ranking 对照.md>)
- [候选二至四配对排名与复跑入口](ranking-dashboard/candidate-followups/README.md)
- [512 维 Auto Poly 排名对照](<记录 Records/研究记录 Research Record/2026-11-29 512维 Auto Poly 排名.md>)
- [512 维 Auto Poly 直接排名补跑](<记录 Records/研究记录 Research Record/2026-11-29 512维 Auto Poly 直接排名补跑.md>)
- [512 维 Ring 排名复核与 LassoFlexNet 对照](<记录 Records/研究记录 Research Record/2026-11-29 512维 Ring LassoFlexNet 配对排名.md>)
- [512 维残差后端、显式平方衰减与 LassoFlexNet 编码先导](<记录 Records/研究记录 Research Record/2026-11-30 512维 残差与显式分支先导.md>)
- [512 维原始输入 gate 的 warm-up dropout 与渐进 C](<记录 Records/研究记录 Research Record/2026-11-30 512维 原始输入 gate 训练对照.md>)
- [生成式特征排名文献调研](<文献调研 Literature Search Deep Regularization 生成式特征排名.md>)
- [512 维原数据的 VAE 特征选择](<记录 Records/研究记录 Research Record/2026-11-30 512维 VAE 特征选择.md>)
- [真实 MNIST 上的 TorchCFM 无标签生成复跑](<记录 Records/研究记录 Research Record/2026-11-30 真实 MNIST TorchCFM 复跑.md>)
- [Ring 条件生成的 2 至 128 列维数对照](<记录 Records/研究记录 Research Record/2026-11-30 Ring 条件生成维数对照.md>)

此前已完成 mRMR、本地 LassoFlexNet 数值二分类实现，以及512维 XOR/Ring 的固定设置比较。随后按报告恢复有效 gate 参照，并扩展到512维四任务全部既定方法。最新覆盖与结果见当前看板。10月原驱动及11月 A—L 源码仍未取得，下游实验尚未执行。

## 条件生成研究分篇

- [2026-11-30 Ring 条件生成与维数对照](<记录 Records/研究记录 Research Record/2026-11-30 Ring 条件生成与维数对照.md>)
- [2026-12-01 Ring 与 XOR 条件生成及 gate 对照](<记录 Records/研究记录 Research Record/2026-12-01 Ring 与 XOR 条件生成及 gate 对照.md>)
- [2026-12-02 XOR 监督对照与 ADMM 排名轨迹](<记录 Records/研究记录 Research Record/2026-12-02 XOR 监督对照与 ADMM 排名轨迹.md>)
- [2026-12-02 512维延迟软阈值与排名稳定性](<记录 Records/研究记录 Research Record/2026-12-02 512维延迟软阈值与排名稳定性.md>)


## 当前文档与记录入口

当前设计、计划、使用说明及各课题调研在本目录直接维护。按日记录归入 `记录 Records/`，分别沿开发、运行和研究记录定位。

- [03cb8bf8d7043c540d6d](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/03cb8bf8d7043c540d6d.md>)
- [09c329eb4dc449a35176](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/09c329eb4dc449a35176.md>)
- [10d49f5d71b3e6f2281c](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/10d49f5d71b3e6f2281c.md>)
- [228d406e90e0d931243b](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/228d406e90e0d931243b.md>)
- [274ba2e5d2d07b856d30](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/274ba2e5d2d07b856d30.md>)
- [2cfae8757e5b18e8b7cd](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/2cfae8757e5b18e8b7cd.md>)
- [2e4b576d50e1a744fe70](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/2e4b576d50e1a744fe70.md>)
- [3c9948a442aa23198d42](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/3c9948a442aa23198d42.md>)
- [52997bc150d9ef5bb3fc](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/52997bc150d9ef5bb3fc.md>)
- [52ad9334837743892872](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/52ad9334837743892872.md>)
- [6579b792f9b5e37c885e](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/6579b792f9b5e37c885e.md>)
- [7f6cf24a96adecb4dabf](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/7f6cf24a96adecb4dabf.md>)
- [93a13b8e92afeffeff2f](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/93a13b8e92afeffeff2f.md>)
- [a0aff02bd37153fe4ade](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/a0aff02bd37153fe4ade.md>)
- [a4fa4fc9f6a7b5ef6371](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/a4fa4fc9f6a7b5ef6371.md>)
- [abeb9636b67c61339f19](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/abeb9636b67c61339f19.md>)
- [b217c867e11cbf8a28c9](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/b217c867e11cbf8a28c9.md>)
- [baseline_128_table](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/baseline_128_table.md>)
- [c48e64e51045964a3c30](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/c48e64e51045964a3c30.md>)
- [d0abd25c8e1af38a09e0](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/d0abd25c8e1af38a09e0.md>)
- [d85a623707eb7755fb7f](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/d85a623707eb7755fb7f.md>)
- [da99f5730f69fcfd4891](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/da99f5730f69fcfd4891.md>)
- [MEETING_REPORT](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/MEETING_REPORT.md>)
- [PROVENANCE](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/PROVENANCE.md>)
- [research 20260920-xor-ring-thread README](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/README.md>)
- [TECHNICAL_APPENDIX](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/TECHNICAL_APPENDIX.md>)
- [实验看板 Deep Regularization](<实验看板 Deep Regularization.md>)
- [开发 Development README](<开发 Development README.md>)
- [文献调研 Literature Search Deep Regularization](<文献调研 Literature Search Deep Regularization.md>)
- [研究计划 Research Plan Deep Regularization](<研究计划 Research Plan Deep Regularization.md>)
- [调研与证据](<调研与证据.md>)
- [通用调研 General Search Deep Regularization 输入门控与 LassoNet](<通用调研 General Search Deep Regularization 输入门控与 LassoNet.md>)
- [运行记录 Run Record](<记录 Records/运行记录 Run Record/>)
- [研究记录 Research Record](<记录 Records/研究记录 Research Record/>)


## 条件生成研究分篇

- [2026-11-30 Ring 条件生成与维数对照](<记录 Records/研究记录 Research Record/2026-11-30 Ring 条件生成与维数对照.md>)
- [2026-12-01 Ring 与 XOR 条件生成及 gate 对照](<记录 Records/研究记录 Research Record/2026-12-01 Ring 与 XOR 条件生成及 gate 对照.md>)
- [2026-12-02 XOR 监督对照与 ADMM 排名轨迹](<记录 Records/研究记录 Research Record/2026-12-02 XOR 监督对照与 ADMM 排名轨迹.md>)
- [2026-12-02 512维延迟软阈值与排名稳定性](<记录 Records/研究记录 Research Record/2026-12-02 512维延迟软阈值与排名稳定性.md>)


## 当前文档与记录入口

当前设计、计划、使用说明及各课题调研在本目录直接维护。按日记录归入 `记录 Records/`，分别沿开发、运行和研究记录定位。

- [03cb8bf8d7043c540d6d](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/03cb8bf8d7043c540d6d.md>)
- [09c329eb4dc449a35176](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/09c329eb4dc449a35176.md>)
- [10d49f5d71b3e6f2281c](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/10d49f5d71b3e6f2281c.md>)
- [228d406e90e0d931243b](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/228d406e90e0d931243b.md>)
- [274ba2e5d2d07b856d30](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/274ba2e5d2d07b856d30.md>)
- [2cfae8757e5b18e8b7cd](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/2cfae8757e5b18e8b7cd.md>)
- [2e4b576d50e1a744fe70](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/2e4b576d50e1a744fe70.md>)
- [3c9948a442aa23198d42](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/3c9948a442aa23198d42.md>)
- [52997bc150d9ef5bb3fc](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/52997bc150d9ef5bb3fc.md>)
- [52ad9334837743892872](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/52ad9334837743892872.md>)
- [6579b792f9b5e37c885e](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/6579b792f9b5e37c885e.md>)
- [7f6cf24a96adecb4dabf](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/7f6cf24a96adecb4dabf.md>)
- [93a13b8e92afeffeff2f](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/93a13b8e92afeffeff2f.md>)
- [a0aff02bd37153fe4ade](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/a0aff02bd37153fe4ade.md>)
- [a4fa4fc9f6a7b5ef6371](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/a4fa4fc9f6a7b5ef6371.md>)
- [abeb9636b67c61339f19](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/abeb9636b67c61339f19.md>)
- [b217c867e11cbf8a28c9](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/b217c867e11cbf8a28c9.md>)
- [baseline_128_table](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/baseline_128_table.md>)
- [c48e64e51045964a3c30](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/c48e64e51045964a3c30.md>)
- [d0abd25c8e1af38a09e0](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/d0abd25c8e1af38a09e0.md>)
- [d85a623707eb7755fb7f](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/d85a623707eb7755fb7f.md>)
- [da99f5730f69fcfd4891](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/da99f5730f69fcfd4891.md>)
- [MEETING_REPORT](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/MEETING_REPORT.md>)
- [PROVENANCE](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/PROVENANCE.md>)
- [research 20260920-xor-ring-thread README](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/README.md>)
- [TECHNICAL_APPENDIX](<记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/TECHNICAL_APPENDIX.md>)
- [实验看板 Deep Regularization](<实验看板 Deep Regularization.md>)
- [开发 Development README](<开发 Development README.md>)
- [文献调研 Literature Search Deep Regularization](<文献调研 Literature Search Deep Regularization.md>)
- [研究计划 Research Plan Deep Regularization](<研究计划 Research Plan Deep Regularization.md>)
- [调研与证据](<调研与证据.md>)
- [通用调研 General Search Deep Regularization 输入门控与 LassoNet](<通用调研 General Search Deep Regularization 输入门控与 LassoNet.md>)
- [运行记录 Run Record](<记录 Records/运行记录 Run Record/>)
- [研究记录 Research Record](<记录 Records/研究记录 Research Record/>)
