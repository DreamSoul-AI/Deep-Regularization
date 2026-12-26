# SoftMatch 两列半监督分类运行

> 本记录保留原运行路径。代码已按废案归档，当前复算命令见[归档说明](../../../deprecated/semi_supervised_learning/README.md)。

2026 年 12 月 26 日，基于本地 dev 的 `906b6686` 及当前未提交工作树。新增条件 SoftMatch 已完成 36/36，复用[原始对照和隐藏标签复跑](<2026-12-26 两列分类与半监督运行.md>)，没有重跑旧组。见[结果、方法依据和解释边界](<../研究记录 Research Record/2026-12-26 SoftMatch 两列分类对照.md>)。

## 运行与隔离

- 沿用项目本机环境，Python 3.13.9、PyTorch 2.11.0+cu130、单张 RTX 5090 D v2，计算线程限制为 1。训练包装和回执位于本机 `.tmp/ssl-two-columns-20261226/`。包装先校验本机共享目录、隐藏标签文件与资源，在激活 CUDA 前查看 3 次运行占用与台账，间隔 8 秒，完成申请和登记后才运行。工作进程退出后核进程并释放。
- 首次任务名 `ssl-two-columns-20261226-softmatch` 在第一步更新前退出，返回码 1。原增强函数要求二维输入。将步和批次合并为一维，调用后还原，未改随机样本或扰动。保留错误回执，登记已关闭。
- 正式任务名 `ssl-two-columns-20261226-softmatch-v2`，登记期间工作进程运行 77.66 秒，退出码 0，峰值张量约 28.07 MiB。相应控制目录的 `finish.json` 确认关闭后无活动登记。共享区同名目录含 36 份输出和 `complete.json`，共 66,452,951 字节。未保存每步模型。共享目录经仓库 `.shared/artifacts/` 链接到 E 盘项目专属产物目录。
- 训练读取 `ssl-two-columns-20261226-redacted` 的固定清单和四个数组，文件不含辅助行标签和测试标签，测试 X 只在完成训练后前向。输入、模型、训练代码、初始参数与输出摘要保存在共享区清单。旧基线从 `ssl-two-columns-20261226-real-only` 读终点，原始逐步记录来自 `ssl-two-columns-20261226`。离线重算依赖旧数据索引与固定拆分，见[输入加载](../../../deprecated/semi_supervised_learning/ssl_two_columns.py)。

## 命令

从仓库根目录执行。下列训练行是本次实际记录。包装与台账依赖本机配置，已有任务名不可覆盖。只核验现有证据时跳过训练行，复算命令默认只输出统计。

```powershell
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:PYTHONUTF8="1"
$py = '.tmp/all-baselines-20261128/env/Scripts/python.exe'
& $py -B -u .tmp/ssl-two-columns-20261226/launch_softmatch.py ssl-two-columns-20261226-softmatch-v2
& $py -B -m studies.feature_ranking.report_softmatch_two_columns --run .shared/artifacts/ssl-two-columns-20261226-softmatch-v2 --replay .shared/artifacts/ssl-two-columns-20261226-real-only --original .shared/artifacts/ssl-two-columns-20261226
& $py -B -m unittest discover -s tests -p 'test_*two_columns.py'
```

复算命令可加 `--csv <新文件> --plot <新图片> --font C:/Windows/Fonts/msyh.ttc`。首次复算得到[指标表](../研究记录%20Research%20Record/20261226-ssl-two-columns/softmatch.csv)。增加分段统计后，两个新路径复算的[完整表](../研究记录%20Research%20Record/20261226-ssl-two-columns/softmatch-phase.csv)字节一致。[曲线](../研究记录%20Research%20Record/20261226-ssl-two-columns/softmatch.png)按每 100 步汇总。

## 核验范围

- 36 个 Fold 的标签划分、每批两种索引、强视图数组和模型初值均与原记录匹配。逐个比对清单、输入与输出，旧基线与隐藏标签复跑的测试 logits 相同。
- 由保存的弱视图两类概率，使用 NumPy 双精度重建全部 5,529,600 个训练权重。最大绝对差 0.00001196，低于 0.00005。未重放每步网络前向。原始标签仅在训练后离线评价时读取。
- [训练方法](../../../deprecated/semi_supervised_learning/softmatch_two_columns.py) · [复算和图](../../../deprecated/semi_supervised_learning/report_softmatch_two_columns.py) · [针对性测试](../../../deprecated/semi_supervised_learning/tests/test_softmatch_two_columns.py)。本次核验仅覆盖两列分类相关代码，未跑整仓测试、下游排名或其他新方法。
