# 512 维 Ring 的平方特征排名对照

在同一批 512 维 Ring 数据折上，比较只输入原始列和加入平方列。每个训练折分别标准化原始列，平方项用训练折均值中心化。扩展后有 1,024 个输入渠道，排名依然以 512 个原始特征为单位。六折来自原数据种子 0，每折评价 Top-2 真实特征恢复率。

## Gate 与 Random Forest

有效 Gate 延续 10 月报告参照的 120 轮、相同初始参数和 canonical 比值近端。平方版复用此前的六个检查点，线性控制只关闭从零初始化的平方支路，保留同一套模型、初始化、损失、优化器和 ADMM 配置。

| 排名方式 | 只用原始项 | 原始项加平方项 |
| --- | ---: | ---: |
| 原始 Gate 幅度 | 0.00% | 75.00% |
| A × Gate 幅度 | 0.00% | 100.00% |

平方版直排在六折中三折找回两个、三折找回一个真实特征。乘 A 后六折都找齐两个。此处 A 使用线性与平方两组对应权重共同的列范数。旧板上的 Random Forest 使用原始 512 列，本批为 100.00%。这套有效 Gate 的线性控制沿用了 10 月参照训练，原先的 adaptive thresholding 线是另外一套协议。

Ring 的标签由两列到中心的平方距离是否落在一段区间决定。本次从保存的两列原始数据重算，完整吻合标签。六个训练折分别计算每列与标签的绝对 Pearson 相关，两个真特征用原始项时排在第 315–496 名，平方后每折都排前二。这个诊断与模型排名分开计算。历史 Legacy-poly2 还包含两两交叉项，只用其已有的 128 维结果作历史参照。 [数据生成器](../../../src/deep_regularization/feature_selection_data.py#L31) · [历史版本核对](<../../记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/MEETING_REPORT.md>)

## LassoNet 配对协议

两组均运行原生 LassoNet CPU 路径，沿用 32×32 隐层、固定的内部验证随机划分、原起点 `3.2768` 和几何倍率 `1.02`，持续到每个输入渠道退出。输入平方组保持原生 LassoNet 的逐输入渠道惩罚。每个原始特征取其线性和平方渠道中较高的首次退出 λ，得到父特征排名。两组只报告相同外层六折上的排名回收。

只用原始项的 LassoNet 六折均未在前两名找到真特征，合计 0/12。加入平方项后六折均找齐两个真特征，合计 12/12。

## 共享权重的交叉项排名初测

在同一数据种子的 512 维 XOR 和 Ring 各六折上，保留线性和中心化平方支路，再加入所有异列交叉项。交叉项复用对应的线性权重和两个父 gate，每对只算一次，系数设为 1。训练与平方版使用相同的初始化、120 轮有效 Gate ADMM 和现有线性、平方组的比值正则。每折训练一个带交叉项的模型，表中前六行从同一模型读出。

| 每个原始特征的分数 | XOR Top-2 | Ring Top-2 |
| --- | ---: | ---: |
| Gate 幅度 | 0.00% | 75.00% |
| 自身线性、平方的 A × Gate | 0.00% | 91.67% |
| 交叉项各给两个父特征一半，再求和 | 0.00% | 33.33% |
| 取所有相关项中的最大值 | 0.00% | 100.00% |
| 对所有相关项取 L2 | 0.00% | 75.00% |
| 去掉该列的第一层变化均方根 | 0.00% | 66.67% |
| 平方版参照，按 A × Gate | 0.00% | 100.00% |

按组内最大项找回的 12 个 Ring 真特征，主导分数均来自平方项。XOR 的真交叉项在六折的交叉权重排名中均在第 237 名或之后。第一层变化评分只用训练折特征，不取标签。初测核对了显式交叉和关 gate 前后的第一层差值。统一入口复跑后回读检查点，逐折重算各项排名并核对数据、训练配置和初始化。[交叉项与原始 XOR 逐折核验](gate-extension-summary.json)

XOR 另补了六折纯原始输入的对照，使用相同的有效 Gate 训练配置和初始化。用 A × Gate 排，原始、加平方、加平方和交叉三组都是 0/12。直接按 Gate 排，原始输入是 2/12，另两组都是 0/12。[原始输入逐折记录](gate-extension-summary.json)

历史完整展开的 128 维配置给每个项独立 gate。主读出将线性和平方分数全给对应原始列，交叉各分一半。在该批保存模型上，平分求和、整项求和、取最大和 L2 在 XOR 上均为 100.00%，Ring 均为 83.33%。仅把同列线性和平方 gate 的幅度相乘时，两项分别为 0.00% 和 50.00%。[历史聚合实现](<../../记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/2c88066e61d0af3aec2a.py#L169>) · [历史逐折结果](<../../记录 Records/研究记录 Research Record/research/20260920-xor-ring-thread/sources/f33197d3350fcb1cdcdb.json>)

## 核验与复跑

[实验看板](<../../实验看板 Deep Regularization.md>) · [结果汇总](summary.json) · [逐折结果及 LassoNet 路径](verified-folds.jsonl)

统一入口为 `studies/feature_ranking/ranking_polynomial.py`。Ring 参照分别使用 `--method gate` 和 `--method lassonet`、`--basis linear` 和 `--basis square`，逐折设置 `--fold 0` 至 `--fold 5`。补测用 `--method gate`，XOR 的 `--task xor` 覆盖 `linear`、`square`、`cross`，Ring 补 `--task ring --basis cross`。输入来源和输出目录见下方。新跑的分数写入空目录，核验时通过 `--runs` 和 `--gate-extension-runs` 指向对应运行。

```powershell
python -m studies.feature_ranking.ranking_polynomial --cases .tmp/all-baselines-512-20261128/cases --square-gate .tmp/effective-gate-512-20261128/run --task xor --method gate --basis cross --fold 0 --output .tmp/polynomial-gate-replay
python -m studies.feature_ranking.verify_ring_polynomial --cases .tmp/all-baselines-512-20261128/cases --square-gate .tmp/effective-gate-512-20261128/run --runs .tmp/ring-polynomial-512 --gate-extension-runs .tmp/polynomial-gate-replay --output docs/ranking-dashboard/ring-polynomial-512
python -m studies.feature_ranking.update_ranking_dashboard
```
