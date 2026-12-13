# Ours vs Lasso：特征排名探索

[1,024 维 XOR 的 AdaLN 与预热对照](xor-adaln/README.md)比较两种网络、两种预热长度和两种整列 dropout 调度。6 组新数据上，固定 50% dropout 的 AdaLN 两种预热长度均找回 6/12 列，完整恢复 3/6 组。

[英文论文稿（PDF）](paper/feature-selection.pdf)与[LaTeX 源稿](paper/feature-selection.tex)介绍输入预训练、逐列共享门控及两种监督目标。主文表 1 分两页列出 23 个选择器在[四个合成任务、五档维度](binary-main/table1.md)上的完整恢复率，表 2 汇总九个固定划分数据集的[二分类 RF](binary-main/table2.md)和[多分类 RF](multiclass/paired/table2.md)全量结果。[表 3A（七个多分类数据集）](paper/feature-selection.pdf#page=9)汇总[本地同 MLP 对照](multiclass/p0/auto-admm/README.md)和[两篇论文的基线](multiclass/paired/paper-report/README.md)，含 LassoFlexNet 表 7 的全部 21 个方案。[表 3B（Higgs 98k）](paper/feature-selection.pdf#page=10)汇总文献报告值、[本地固定 MLP 对照](binary-main/table3.md)和[等预算搜索](neurips23-higgs/TUNED.md)。附录 A 说明选参协议和划分的使用，附录 B 给出与 LassoFlexNet 论文表 7 的参考名次，附录 C 解释门控稀疏更新的径向缩放，附录 D 给出代表方法按维度的平均恢复率，以及 Mice Protein 和 COIL-20 在本地划分上的评估结果。[四任务维度折线图](paper/figure1-recovery.pdf)由[逐折记录](binary-main/folds.json)绘制。[含噪全列](paper/all-columns/results.csv)、[互信息与随机森林选列](paper/classical-controls/README.md)以及两个神经选择器都使用各数据集锁定的同一 MLP。[图表复算](../../experiments/ours_vs_lasso/paper_exhibits.py)、[经典选择器](../../experiments/ours_vs_lasso/paper_classical_controls.py)和[全列对照](../../experiments/ours_vs_lasso/paper_all_columns.py)提供复现入口。表 4 给出[输入预训练与共享门控的配对消融](paper/components/README.md)。其他组件分析见[XOR 直接预测对照](xor-label-objective/README.md)、[多分类直接预测对照](multiclass/p0/matched-selectors/README.md)和[Eye Movements 训练调度对照](multiclass/p0/checkpoint-study/README.md)。

[多分类配对与调参](multiclass/paired/README.md)包括[固定划分的最新名次](multiclass/paired/table2.md)、[两项文献参考名次](multiclass/paired/splits.md)和 [42 组扩列配对](multiclass/paired/table3.md)。另附[首轮多分类结果](multiclass/README.md)。

[三张主表与运行记录](binary-main/README.md)覆盖[合成特征恢复](binary-main/table1.md)、[原始划分随机森林评估](binary-main/table2.md)和 [Higgs 98k](binary-main/table3.md)。

[高维 XOR 新种子配对对照](xor-label-objective/README.md)。512 维直接预测与标签去噪均 18/18 折找齐；1024 维分别为 7/18 与 5/18；2048 维均为 1/18。

[条件标签去噪选列的五档维度与 DAG 对照](flow-dimension-dag/README.md)汇总 114 个本地拟合和茂哥在 512 维的 36 个逐折结果。内含基线折线图、DAG 两档预算、逐折命中与重绘入口。

本目录集中维护一帆这边的有效 gate、LassoNet 组件和候选4探索，与茂哥的已有实验互相引用。
**合成任务的主指标是 Top-K 真特征恢复率**。真实数据按各自的下游评估协议计分。不同数据、模型版本和读出不合并成同一胜负表。

## 512维探索总览

[11月30日阶段整理](<../研究记录 Research Record/2026年11月30日 512维探索进展整理.md>)汇总远端状态、三条实现路线、四候选、已做的XOR组件探索和下一步建议。

- **旧版共享 gate 的读出已有收益**：C=0.1、A×Gate在五种子四任务上为65.21%，同批RF63.89%，但按种子2胜1平2负；仍是扫描后结果，尚未独立确认。
- **Ring的平方表示有明确局部结果**：有效gate加平方并按A×Gate排名，在旧种子六折达到100%；同设置的XOR仍为0%。
- **当前有效gate／RatioNorm尚未稳定解决XOR512**：先前恢复旧版Mish、dropout和weight decay后，全程ADMM为25%、预热后ADMM为16.67%，同批保存对照均0%；六折仅一个数据种子。另一批LassoNet骨干内的联合RatioNorm强尺度达到50%／50%，尚无独立确认。
- **候选4仍卡在ADMM-L1基线**：去动量后两个输入恢复率均0%；绝对残差下降不等于收敛。远端短程PQI已做，本地条件式PQI未启动，分别记录。

11月30日10:39的阶段整理只读取已有证据，当时[PR #17](https://github.com/DreamSoul-AI/Deep-Regularization/pull/17)待合并。随后本机新增的warm-up及旧版训练设置对照见下方；两轮执行时获取远端，dev和茂哥分支均无新实验提交。

## 当前工作

[XOR 结构对标与可借鉴部件](<../调研 Search/文献调研 Literature Search/文献调研 Literature Search Deep Regularization.md#十六xor-的结构对标与可借鉴部件>)对照 LassoNet、LassoFlexNet、NODE、TabNet 的输入表示、混合方式与选择约束，复用历史结构消融。当前先核对结构依据；固定轮次裁切保留为诊断，双层验证损失方案未被采用。本次没有新训练或模型修改。

[512 维 XOR 每轮有效 gate 硬阈值与软阈值](current-dropout/xor-epoch-threshold/README.md)使用同一 ε 对照两种永久锁零规则，提供逐折逐轮列数、真列退出及最终翻转预测。

[512 维 XOR 首裁推迟到第 36 轮](current-dropout/xor-budget-first36/README.md)复用第 24 轮六折对照。原先失败的四折仍在首裁各退出一列真特征，最终找全两列由两折减为一折。

[512 维 XOR 输入 gate 预算对照](current-dropout/xor-budget/README.md)复用了全输入六折。最终 Recall@2 从 25.00% 升至 33.33%，首轮减半时四折各退出一列真特征。

[纯 XOR 诊断](current-dropout/xor-diagnosis.md)追踪 512 维有效 gate 在训练中如何使用真列和噪声列。屏蔽两列真特征后，最终模型在原训练折仍全部判对，独立 XOR 准确率约为 50%。

[交互式特征选择图谱](current-dropout/dimension-benchmark/benchmark-explorer.html)覆盖合成、DAG 与真实数据任务，支持点击曲线查看方法框架。主比较为神经选择器与神经网络归因，图中同时保留非 NN 参照。

[开关 dropout 的维度折线图与配对结果](current-dropout/dimension-benchmark/README.md)覆盖 128、512、1024 和 2048 维。四个任务分别比较同一有效 gate 的两种设置，灰线给出原 benchmark 的 16 种神经方法及 5 种非 NN 参照，并标出 LassoFlexNet 的本地结果。

当前 dropout 版本的 DAG 两档特征预算与 benchmark 的 21 种方法已汇总，其中 16 种神经方法为主要对照。[折线图与全表](current-dropout/dag-benchmark/README.md)

当前配方仅加入 dropout。128 维四任务平均 59.72% → 79.17%，512 维 52.43% → 41.32%，DAG 的 Top-7 和 Top-81 均小幅提高。[逐任务报告](<../研究记录 Research Record/2026年11月30日 当前方法加dropout跨任务验证.md>)

XOR512 三因素消融已完成。单开 dropout，全程和预热后 ADMM 的六折 Recall@2 都为 25%。关掉 dropout 的四种组合全为 0%。复用 24 份端点，新增 72 次拟合。[完整报告](<../研究记录 Research Record/2026年11月30日 XOR512三因素消融.md>)

11月30日上一轮：[有效gate恢复旧版训练设置](<../研究记录 Research Record/2026年11月30日 XOR512旧版训练设置对照.md>)已完成并核验。恢复Mish、dropout和weight decay后，全程ADMM的六折恢复率从0%升至25%，预热后ADMM从0%升至16.67%；分别只有两折、一折命中，尚未稳定恢复。新增12次拟合约3.7分钟，直接复用上一轮12份对照，输入、初始化与批次顺序一致；[协议和证据](legacy-recipe-20261130/PROTOCOL.md)。三项一起改变，尚未做单因素归因或独立数据种子确认。

11月30日前一轮：[XOR512 warm-up对照](<../研究记录 Research Record/2026年11月30日 XOR512 Warm-up对照.md>)已完成。120轮纯BCE加120轮ADMM，与全程240轮ADMM相比，六折最终恢复率均0%，没有边界并列；预热末尾也为0%。本轮12次拟合约3.8分钟，检查点核验通过。恢复数据与历史文件哈希不同，仅比较本轮两臂，不声称历史数据精确复用；[协议和证据](warmup-20261130/PROTOCOL.md)保留限制。结果冻结，供上述新对照复用。

11月30日后续：[XOR旧版与有效 gate 审计](<../研究记录 Research Record/2026年11月30日 XOR共享gate与有效gate代码结果审计.md>)已完成，只读代码与既有结果。同批六折旧版A×Gate为100%，有效gate参照为0%；旧模型转入有效幅度坐标续训仍为100%，因此不能归因为坐标定义本身。训练起点、骨干与正则反馈同时变化，尚未锁定单一原因。[复核数据](xor-gate-audit-20261130.json)与[标准库审计入口](../../experiments/ours_vs_lasso/audit_xor_gate.py)已保留；没有新增训练或模型推理。

11月30日：两次新的 ADMM-L1 对照已完成并独立核验，复用四份旧对照，运行约10.9分钟。
去掉稀疏阶段动量后，两个输入的 **Recall@2 均为0%，无边界并列**。
B–Z绝对差距从约360.897降到0.0154，但Z全零、B仍小幅非零，相对差距仍为100%，
尚不能认定ADMM已收敛。两个真实特征都在第一个保存的正则路径点被副本删除。
**这项局部稳定性修复没有解决特征排名问题**。
[本轮简明报告](evidence/results/analyses/candidate4_stability_closeout_20261130_v1/SUMMARY.md)。

完整复检721/721通过、零跳过；独立核验116冻结文件、192父研究文件、34输出哈希和258次更新回放。
首轮CPU/GPU测试进程状态差异已修复，精确校验保持不变。原冻结研究不改写，不追加训练或PQI。
LassoFlexNet 已接入团队本地复现版的证据复用入口，核对了24折，新增训练为零。

## 最近结果

| 研究 | 原生 LassoNet：输入1 / 输入2 | 该轮探索结果 | 判断 |
|---|---|---|---|
| 11月21日双向迁移 | 100% / 0% | 当前方法各臂0% / 0%；LassoNet连续Adam为100% / 100% | 未找到对当前方法有效的迁移 |
| 11月23日结构/渐进组合 | 100% / 100% | 当前 RatioNorm 所有渐进臂0% / 0% | 未恢复高维 XOR |
| 11月24日机制对照 | 100% / 100% | 联合 RatioNorm 强尺度50% / 50%；中心存在50–100%同分范围 | 有部分恢复，未满足独立确认条件 |
| 11月29日候选4初测 | 100% / 0% | ADMM-L1两输入均0–100%同分范围 | 不能宣称恢复成功；PQI未运行 |
| 11月30日稳定性修复 | 复用11月29日对照 | ADMM-L1为0% / 0%，无并列；绝对残差下降 | 未改善排名，仍未证明收敛 |

各行是不同冻结轮次，不能跨行计算配对增益。完整记录包括完成、停止和接续情况：
[全部研究进展](HISTORY.md)。旧研究未重跑，停止父记录与完成的接续记录分别保留。

## 资料入口

- [茂哥报告与我们的口径对齐](PROTOCOL_ALIGNMENT.md)
- [LassoFlexNet：代码、后训练和已有 baseline](LASSOFLEXNET.md)
- [后续报告形式与同步约定](REPORT_FORMAT.md)
- [本轮 ADMM-L1 稳定性对照](evidence/results/analyses/candidate4_stability_closeout_20261130_v1/SUMMARY.md)
- [候选4上一轮完整报告](evidence/results/studies/candidate4_20261129_v1/SUMMARY.md)
- [上一轮一致性与稳定性诊断](evidence/results/analyses/candidate4_closeout_20261129_v1/SUMMARY.md)
- [本轮冻结协议](evidence/docs/plans/PLAN_20261130_CANDIDATE4_STABILITY_V1.md)
- [LassoNet与RatioNorm组件比较](evidence/docs/reports/LASSONET_VS_RATIONORM_20261121.html)
- [此前改动清单](evidence/docs/reports/EXPLORATORY_MODIFICATIONS_20261127.html)

## 同步与复用

本次先获取远端最新 dev，再从该版本创建独立研究分支整合。茂哥的已完成训练、
分数和看板保持原样；本目录保留不同口径的来源，统一入口只复用现有结果。
LassoFlexNet 本地版与原生 LassoNet、Random Forest 的复用命令见相应基线说明。

便携证据不含大检查点、训练输入或完整逐步状态；原冻结数据留本地。
`evidence/` 保存报告、轻量汇总、图表、配置与源码，作为审阅材料；完整训练复跑还需原输入及环境。
复制清单核对原文件哈希，已有软件和科学核验的范围以原报告为准。

```powershell
python docs/ours-vs-lasso/verify_evidence.py
python experiments/ours_vs_lasso/baselines.py --list
```
