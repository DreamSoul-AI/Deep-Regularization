# Deep-Regularization

[Flow + gate + ADMM 三张主表](docs/ours-vs-lasso/binary-main/README.md)汇总合成任务的真特征恢复、原划分随机森林评估和 Higgs 98k 的 MLP 评估。各表分别列出可比较的基线、调参预算和复现入口。

[多分类验证与选参](docs/ours-vs-lasso/multiclass/paired/README.md)覆盖两套基准的 13 个数据集。[表 3 文献对照](docs/ours-vs-lasso/multiclass/paired/paper-report/README.md)列出 Flow 与 NeurIPS 2023、ICML 2026 定稿中各方法的成绩、共同条件数和逐项名次。

早期有效 gate 排名配方为 **ReLU + dropout、全程 240 轮 ADMM**。在仓库根目录导入 `from experiments.ours_vs_lasso.current_method import fit_current`，传入训练折 `X_train, y_train` 后，从 `fit_current(X_train, y_train)["scores"]` 读取每个原始特征的最终有效幅度。CPU 环境、两类 dropout 及验证口径见[配方与协议](docs/ours-vs-lasso/current-dropout/PROTOCOL.md)。

当前实验状态与完整结果统一从 [Deep Regularization 实验看板](<docs/实验看板 Deep Regularization.md>) 查看。看板区分512维全量配对运行、原仓库默认及历史均值，未完成项明确保留；下列日期记录用于追溯。

[Ours vs Lasso 探索与本地 LassoFlexNet 基线](docs/ours-vs-lasso/README.md)：一帆侧10—11月研究记录、候选4稳定性对照及跨版本口径说明。已有团队实验直接复用。

## Research notes

- [XOR / Ring 研究线程总结（2026-09-20）](docs/research/20260920-xor-ring-thread/README.md)
- [会议汇报：承接 09/06 讨论](docs/research/20260920-xor-ring-thread/MEETING_REPORT.md)
- [128 维全部 baseline 对照](docs/research/20260920-xor-ring-thread/baseline_128_table.md)

上述2026年9月历史总结包含五项候选、高维 XOR / Ring、两条 legacy 路径及后续诊断的结论、图表和来源快照，当时仅合入文档与证据。11月新增授权后的代码和实验状态以当前看板及 REPO.md 为准，不据此改写旧暂停记录。

可运行以下命令核对便携证据包，无需训练环境：

```sh
python docs/research/20260920-xor-ring-thread/verify_bundle.py
```

## Repository maintenance

See [repository conventions](REPO.md) and the [engineering document index](docs/README.md) for maintenance.

## Deep Regularization 研究计划

- [研究计划与实验协议](<docs/研究计划 Research Plan Deep Regularization.md>)
- [输入门控、LassoNet 与 ADMM 方法推导](<docs/调研 Search/通用调研 General Search/通用调研 General Search Deep Regularization 输入门控与 LassoNet.md>)
- [四候选文献、baseline 与 benchmark 对照](<docs/调研 Search/文献调研 Literature Search/文献调研 Literature Search Deep Regularization.md>)

当前计划包含四个候选，以及 feature ranking、LassoFlexNet 协议下游效果两块正式实验。排名进展包括原训练与基线复现、候选一初测、候选二的有效幅度对照、候选三的逐样本 gate，以及候选四的 ADMM-LassoNet 初测。当前覆盖与设置见实验看板。
