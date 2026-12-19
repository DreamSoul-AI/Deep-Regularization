# Development and validation

Use these sources to interpret the preserved evidence. Existing execution limits remain documented in REPO.md.

[返回研发文档导航](<README.md>)

在仓库根目录用 `python -m unittest discover -s tests` 运行现有测试。测试包含候选四的 LassoNet 检查，使用装有 `lassonet==0.0.22` 和现有 PyTorch 的 baseline 环境。

- [特征排序实验入口与测试命令](<../studies/feature_ranking/README.md>)
- [代码架构设计与关键变量](<代码架构设计 Code Architecture Design Deep Regularization.md>)
- [代码结构设计与核验入口](<代码结构设计 Code Structure Design Deep Regularization.md>)
- [开发计划](<开发计划 Development Plan Deep Regularization.md>)
- [目录对齐与验证记录](<开发记录 Development Record/2026-11-29 RPipe 目录对齐.md>)
- [Regularizers](<../src/deep_regularization/regularizers.py>)
- [Training and evaluation implementation](<../src/deep_regularization/train_test.py>)

- [候选一 ranking 初测与实现记录](<记录 Records/研究记录 Research Record/2026年11月27日 候选一 Ranking 初测.md>)
- [Ranking 运行入口](<../studies/feature_ranking/ranking_taylor_fisher.py>)
- [原方案500轮复现与四任务ranking总表](<记录 Records/研究记录 Research Record/2026年11月28日 原方案复现与候选一 Ranking 对照.md>)
