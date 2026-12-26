# 半监督学习实验（废案）

**2026 年 12 月 26 日停止推进**。此目录仅用于复核历史实验。XY 自举、合成扩样和少标签分类均已退出开发计划，主线模型、特征排序、ADMM 和默认测试入口沿用原实现。

## 为什么停止

| 研究问题 | 配对结果 | 判断 |
| --- | --- | --- |
| [512 维 XY 自举能否改善选列](<../../docs/记录 Records/研究记录 Research Record/2026-12-24 512维XY自举排名实验.md>) | 两列真值同时排进前二，Ring 从 18/18 到 17/18，XOR 从 18/18 到 8/18 | 本轮自产配对没有改善排名 |
| [2048 维置信扩样能否改善选列](<../../docs/记录 Records/研究记录 Research Record/2026-12-26 合成扩样收尾与两列验证方向.md>) | 4 倍置信扩样在 Ring 从 6/12 到 10/12，新增命中集中在一个 seed。XOR 仍为 0/7 | 只完成 460/864 个候选，完整配对范围内未见跨任务的稳定收益 |
| [隐藏部分真实标签后，少标签分类是否改善](<../../docs/记录 Records/研究记录 Research Record/2026-12-26 少标签与维度全表.md>) | Ring、XOR 各 48 种组合。FixMatch 与 SoftMatch 相对普通监督的平均准确率变化分别为 −0.005 和 −0.287 个百分点 | 两种方法各有 0/96 组同时满足准确率提高至少 1 个百分点、3 个 seed 均改善、负对数似然不升 |

分类对照只衡量预测效果。结论限于这些数据、模型和训练条件，不能据此外推其他半监督方法。实验已收尾，缺失格保留原状。

## 代码和原始记录

- [XY 自举](ranking_xy_bootstrap_gpu.py)、[样本池诊断](diagnose_xy_bootstrap_pools.py)、[扩样与置信筛选](ranking_ssl_volume_gpu.py)、[高维复算](report_ssl_volume_gpu.py)和[标签工具](ssl_labels.py)保留在本目录。详见[扩样计划](<../../docs/高维单轮合成扩样 研究计划.md>)和[调研](<../../docs/生成式半监督选列 Generative Semi-Supervised Feature Selection 文献调研 Literature Search.md>)。
- [两列分类](ssl_two_columns.py)、[隐藏标签复验](replay_ssl_two_columns.py)、[SoftMatch](softmatch_two_columns.py)、[边界比较](consistency_two_columns.py)、[极少标签对照](few_noise_ssl.py)和[最终组合](ssl_label_grid.py)沿用各自的训练及复算模块。查看[预定方案](<../../docs/两列分类与半监督诊断 研究计划.md>)、[逐 Fold 记录](<../../docs/记录 Records/研究记录 Research Record/20261226-ssl-two-columns/final-grid-folds.csv>)和[分组图](<../../docs/记录 Records/研究记录 Research Record/20261226-ssl-two-columns/final-grid.png>)。
- 历史运行命令沿用[归档前的提交](https://github.com/DreamSoul-AI/Deep-Regularization/tree/579ee103499728b664ba8fca62a8cd6a77bbc186)。搬迁后的模块导入、源码路径和文档链接有所调整。核对原始训练源码指纹时，以当时保存的源码快照为准。早期 185 个候选的复核脚本与其哈希清单一起保存在 [evidence](evidence/20261224-ssl-volume-partial/)。

## 离线复核

在仓库根目录执行。前两条只读轻量附件，使用 Python 3.11 及以上的标准库。第三条使用项目测试环境。均不发起 GPU 训练。

```powershell
python -B -m deprecated.semi_supervised_learning.verify_ssl_publication
python -B deprecated/semi_supervised_learning/evidence/20261224-ssl-volume-partial/verify_partial.py
python -B -m unittest discover -s deprecated/semi_supervised_learning/tests -t .
```

首条命令从 5,184 条逐 Fold 结果复算最终分类对照，并核对高维收尾附件。第二条只核对[首批结果](<../../docs/记录 Records/研究记录 Research Record/2026-12-24 2048维单轮合成扩样初步结果.md>)。原始数据、样本池、逐样本预测、模型权重、本机日志和资源登记均未纳入 Git。
