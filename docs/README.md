# 研发文档导航

当前统一入口：[Deep Regularization 实验看板](<实验看板 Deep Regularization.md>)。512维全部方法、四任务逐格结果、完成状态、原commit审计和证据入口在此持续更新；日期记录保留为历史，不再承担当前总表。

Research evidence and reproducibility notes. Consult the retained research index and existing execution restrictions below.

| 任务 | 入口 |
| --- | --- |
| 项目说明与使用 | [README.md](../README.md) |
| 仓库专用工作约定 | [REPO.md](../REPO.md) |
| 调研与证据 | [调研与证据](<调研 Search/README.md>) |
| 开发与验证 | [开发与验证](<开发 Development/README.md>) |

现行设计与计划从对应入口维护。历史开发、运行证据和研究素材按原有记录定位，保留实际日期、版本及证据来源。

## Ours vs Lasso 探索

[维度与特征恢复率对照](ours-vs-lasso/current-dropout/dimension-benchmark/README.md)汇总 128 至 2048 维四个任务的 dropout 开关配对结果，以及原 benchmark 的 16 种神经网络基线与 5 种非 NN 参照。

当前配方仅加入 dropout。128 维四任务平均 59.72% → 79.17%，512 维 52.43% → 41.32%，DAG 的 Top-7 和 Top-81 均小幅提高。[当前方法加 dropout 跨任务验证](<研究记录 Research Record/2026年11月30日 当前方法加dropout跨任务验证.md>)

XOR512 三因素消融已完成。单开 dropout，全程和预热后 ADMM 的六折 Recall@2 都为 25%。关掉 dropout 的四种组合全为 0%。复用 24 份端点，新增 72 次拟合。[11月30日 XOR512 三因素消融](<研究记录 Research Record/2026年11月30日 XOR512三因素消融.md>)

[2026年11月30日：有效gate恢复旧版Mish、dropout和weight decay](<研究记录 Research Record/2026年11月30日 XOR512旧版训练设置对照.md>)已完成12次新拟合，复用上一轮12份对照。全程ADMM的六折恢复率从0%升至25%，预热后ADMM从0%升至16.67%；有局部改善，但多数折仍为0%，尚未做单因素归因或独立数据确认。

[2026年11月30日：XOR512 warm-up对照](<研究记录 Research Record/2026年11月30日 XOR512 Warm-up对照.md>)已完成12次拟合；纯BCE预热后ADMM与等总预算的全程ADMM，六折恢复率均0%。仅比较本机恢复数据上的新两臂，历史数据字节身份未建立。

[独立研究目录](ours-vs-lasso/README.md)收录一帆侧的既有探索、候选4更新稳定性工作和本地 LassoFlexNet 复用入口。它与上述四任务六折结果的口径不同，不合成同一张胜负表。

[2026年11月30日：512维探索进展整理](<研究记录 Research Record/2026年11月30日 512维探索进展整理.md>)按实现版本汇总已确认收益、失败对照、远端状态和待验证问题；本次整理没有新增训练。

[2026年11月30日：XOR旧版与有效 gate 审计](<研究记录 Research Record/2026年11月30日 XOR共享gate与有效gate代码结果审计.md>)核对同批六折排名、坐标续训证据与训练机制，区分已排除的解释和仍未隔离的因果因素；无新实验。

## Deep Regularization 研究计划

- [研究计划与实验协议](<研究计划 Research Plan Deep Regularization.md>)
- [输入门控、LassoNet 与 ADMM 方法推导](<调研 Search/通用调研 General Search/通用调研 General Search Deep Regularization 输入门控与 LassoNet.md>)
- [四候选文献、baseline 与 benchmark 对照](<调研 Search/文献调研 Literature Search/文献调研 Literature Search Deep Regularization.md>)

当前计划包含四个候选，以及 feature ranking、LassoFlexNet 协议下游效果两块正式实验。11月27日至28日完成候选一初测和配对基线。11月29日暂缓候选一，并启动候选二至四的排名验证。

- [候选一 ranking 初测与实现记录](<研究记录 Research Record/2026年11月27日 候选一 Ranking 初测.md>)
- [原方案500轮复现与四任务ranking总表](<研究记录 Research Record/2026年11月28日 原方案复现与候选一 Ranking 对照.md>)
- [全部 ranking baseline、论文新增方法与运行限制](<研究记录 Research Record/2026年11月28日 Ranking Baseline 全量对照.md>)
- [mRMR 修复、LassoFlexNet 本地实现与512维版本复核](<研究记录 Research Record/2026年11月28日 Baseline 修复与512维复核.md>)
- [保持方法的有效 gate 512维 ranking 对照](<研究记录 Research Record/2026年11月28日 有效 gate 的512维 Ranking 对照.md>)
- [候选二至四配对排名与复跑入口](ranking-dashboard/candidate-followups/README.md)
- [只扩散 Y 的条件生成、特征排名与 XOR 两列对照](<研究记录 Research Record/2026-11-30 Ring 条件生成维数对照.md>)

此前已完成 mRMR、本地 LassoFlexNet 数值二分类实现，以及512维 XOR/Ring 的固定设置比较。随后按报告恢复有效 gate 参照，并扩展到512维四任务全部既定方法。最新覆盖与结果见当前看板。此前审计未取得10月原驱动及11月 A—L 源码；11月30日已补入[一帆侧当前源码、逐轮报告与冻结身份](ours-vs-lasso/README.md)。这些资料不等于10月历史驱动的逐位复现，下游实验仍未执行。

## 条件生成研究分篇

- [2026-11-30 Ring 条件生成与维数对照](<研究记录 Research Record/2026-11-30 Ring 条件生成与维数对照.md>)
- [2026-12-01 Ring 与 XOR 条件生成及 gate 对照](<研究记录 Research Record/2026-12-01 Ring 与 XOR 条件生成及 gate 对照.md>)
- [2026-12-02 XOR 监督对照与 ADMM 排名轨迹](<研究记录 Research Record/2026-12-02 XOR 监督对照与 ADMM 排名轨迹.md>)
- [2026-12-02 512维延迟软阈值与排名稳定性](<研究记录 Research Record/2026-12-02 512维延迟软阈值与排名稳定性.md>)
