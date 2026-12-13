# 特征排序实验

在仓库根目录运行命令。模型、门控和评分实现位于[项目源码](../../src/deep_regularization/)，已验证结果见[实验看板](<../../docs/实验看板 Deep Regularization.md>)。

仓库里的 512 维证据可以直接核对。核验只读取已有分数、标准答案和汇总结果，使用 Python 标准库。

```console
python -m studies.feature_ranking.verify_baseline_evidence docs/ranking-dashboard/512
```

| 要做什么 | 阅读位置 |
| --- | --- |
| 保留 G 的 AdaLN，仅将 LayerScale 换成时间残差门 | [直接时间门 R 与复跑](<../../docs/研究记录 Research Record/2026-12-13 G 用时间残差门替换 LayerScale.md#复跑>) |
| 固定单层 G，比较 AdaLN、AdaRMSNorm 和时间残差门 | [G 单层残差配对与复跑](<../../docs/研究记录 Research Record/2026-12-13 G 单层残差的归一化与时间门.md#复跑>) |
| 核对 128 维 baseline 的依赖、数据和命令 | [128 维 baseline 记录](<../../docs/研究记录 Research Record/20261128-baselines-128/README.md>) |
| 核对或刷新 512 维对照 | [512 维证据说明](../../docs/ranking-dashboard/512/README.md) |
| 查看候选二到四的复跑参数 | [候选方案配对排名](../../docs/ranking-dashboard/candidate-followups/README.md) |
| 按文档运行现有代码测试 | [代码验证入口](<../../docs/开发 Development/README.md>) |

模型相关命令沿用已有 PyTorch 环境。额外比较所用的包见 [requirements-baselines.txt](requirements-baselines.txt)，依赖按各实验需要准备。复核旧 checkpoint 时，沿用运行记录里的数据与源码版本。若有效 gate 的旧记录引用了更早的驱动，可在 `python -m studies.feature_ranking.verify_effective_gate` 中通过 `--runner-source` 传入归档脚本核对哈希。
