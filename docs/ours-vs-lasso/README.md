# Ours vs Lasso：特征排名探索

本目录集中维护一帆这边的有效 gate、LassoNet 组件和候选4探索，与茂哥的已有实验互相引用。
**唯一研究主指标是 Top-K 真特征恢复率。不同数据、模型版本和读出不合并成同一胜负表。**

## 当前工作

11月30日：修复候选4稀疏阶段的动量不稳定分支，两个新的 ADMM-L1 配对训练
于北京时间09:49:33启动；沿用上轮数据、种子和所有其他参数，复用四份已完成对照。
完整复检721/721通过、零跳过；冻结116文件，保留192份父研究文件。
首轮检查暴露的CPU/GPU测试进程状态差异已通过独立进程夹具修复，逐项精确校验保持不变。
冻结哈希 `36bcecb03a5d9276f1ded8956ef15da805d49981c7617101ad3bc1abbb008d97`。
LassoFlexNet 已接入团队本地复现版的证据复用入口，核对了24折，新增训练为零。

## 最近结果

| 研究 | 原生 LassoNet：输入1 / 输入2 | 该轮探索结果 | 判断 |
|---|---|---|---|
| 11月21日双向迁移 | 100% / 0% | 当前方法各臂0% / 0%；LassoNet连续Adam为100% / 100% | 未找到对当前方法有效的迁移 |
| 11月23日结构/渐进组合 | 100% / 100% | 当前 RatioNorm 所有渐进臂0% / 0% | 未恢复高维 XOR |
| 11月24日机制对照 | 100% / 100% | 联合 RatioNorm 强尺度50% / 50%；中心存在50–100%同分范围 | 有部分恢复，未满足独立确认条件 |
| 11月29日候选4初测 | 100% / 0% | ADMM-L1两输入均0–100%同分范围 | 不能宣称恢复成功；PQI未运行 |
| 11月30日稳定性修复 | 复用11月29日对照 | 两次新训练执行中 | 完成核验后报告结果 |

各行是不同冻结轮次，不能跨行计算配对增益。完整记录包括完成、停止和接续情况：
[全部研究进展](HISTORY.md)。旧研究未重跑，停止父记录与完成的接续记录分别保留。

## 资料入口

- [茂哥报告与我们的口径对齐](PROTOCOL_ALIGNMENT.md)
- [LassoFlexNet：代码、后训练和已有 baseline](LASSOFLEXNET.md)
- [后续报告形式与同步约定](REPORT_FORMAT.md)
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
