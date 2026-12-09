# 表 3 · 多分类的配对结果与验证集选优

每组按原始维度选列。两侧使用同一组数据与相同的 5 套 MLP 参数，分别按验证准确率选优。固定结果只使用默认配置。数值为测试准确率，差值为 Flow 减去全列的百分点。胜平负按未舍入的结果统计。六种输入共用一个数据划分。

| 数据集或输入 | 固定 Flow | 固定全列 | 差值 | 胜/平/负 | 选优 Flow | 选优全列 | 差值 | 胜/平/负 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ALOI | 91.44% | 90.75% | +0.69 | 4/0/2 | 94.24% | 92.32% | +1.92 | 4/0/2 |
| Covertype | 88.06% | 88.88% | -0.82 | 0/0/6 | 94.43% | 92.88% | +1.54 | 4/0/2 |
| Eye Movements | 55.61% | 54.65% | +0.97 | 4/0/2 | 56.58% | 55.45% | +1.13 | 4/0/2 |
| Gesture | 48.40% | 47.95% | +0.45 | 4/0/2 | 50.36% | 49.39% | +0.97 | 3/0/3 |
| Helena | 35.12% | 35.19% | -0.07 | 3/0/3 | 37.96% | 36.14% | +1.82 | 4/0/2 |
| Jannis | 71.50% | 69.23% | +2.27 | 6/0/0 | 71.63% | 69.07% | +2.55 | 6/0/0 |
| Otto | 77.43% | 76.91% | +0.52 | 4/0/2 | 78.79% | 76.95% | +1.84 | 6/0/0 |
| 总体 | 66.79% | 66.22% | +0.57 | 25/0/17 | 69.14% | 67.46% | +1.68 | 31/0/11 |

## 按额外特征汇总

| 数据集或输入 | 固定 Flow | 固定全列 | 差值 | 胜/平/负 | 选优 Flow | 选优全列 | 差值 | 胜/平/负 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 高斯 | 65.98% | 64.41% | +1.57 | 11/0/3 | 67.61% | 64.72% | +2.88 | 13/0/1 |
| 加噪副本 | 66.62% | 66.02% | +0.60 | 9/0/5 | 68.92% | 66.97% | +1.96 | 13/0/1 |
| 二阶乘积 | 67.78% | 68.23% | -0.45 | 5/0/9 | 70.90% | 70.68% | +0.21 | 5/0/9 |

## 与 NeurIPS 2023 原论文的每个 MLP 方法比较

对应原文[表 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=7)、[表 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=8)、[表 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/82f39c7409155b74d15d73b048f06771-Paper-Datasets_and_Benchmarks.pdf#page=9)。同一数据集、扩列类型、占比及下游模型分别匹配。本地使用验证选优后的测试准确率。胜平负统一按原表的三位小数判断，均值和分差使用可得原数。

| 论文方法 | 共同条件 | 论文均值 | 同条件 Flow | 差值（百分点） | Flow 胜 / 平 / 负 |
|---|---:|---:|---:|---:|---:|
| No FS + MLP | 42 | 68.99% | 69.14% | +0.16 | 23 / 0 / 19 |
| Univariate + MLP | 42 | 68.44% | 69.14% | +0.70 | 16 / 1 / 25 |
| Lasso + MLP | 42 | 69.98% | 69.14% | -0.83 | 10 / 1 / 31 |
| 1L Lasso + MLP | 42 | 70.33% | 69.14% | -1.19 | 5 / 2 / 35 |
| AGL + MLP | 42 | 70.43% | 69.14% | -1.29 | 4 / 1 / 37 |
| LassoNet + MLP | 42 | 70.45% | 69.14% | -1.30 | 9 / 2 / 31 |
| AM + MLP | 21 | 70.85% | 69.18% | -1.66 | 3 / 0 / 18 |
| RF + MLP | 42 | 71.22% | 69.14% | -2.08 | 5 / 2 / 35 |
| XGBoost + MLP | 42 | 69.69% | 69.14% | -0.55 | 6 / 0 / 36 |
| Deep Lasso + MLP | 42 | 70.94% | 69.14% | -1.79 | 2 / 1 / 39 |

Flow 插入逐条件原表后，平均参考名次 8.29，50% 时共 11 个方法，75% 时共 10 个。AM 只在 50% 有分数。两个名为 RF 或 XGBoost 的行都指树模型选列、MLP 做预测。此排名只用当前七个多分类任务，不能与论文给出的 12 数据集平均名次直接对照。

[逐项参考排名、原论文得分和其他预测器](paper-report/README.md) · [ICML 2026 表 7、8 的单独对照](paper-report/icml.md)

## 逐组结果

配置栏的两个编号依次为 Flow 和全列的胜出配置，编号从 0 起，见[配置表](RUN.md)。固定两列用完全相同的默认 MLP。选优后两列允许不同的获胜配置。每行的输入链接指向两侧完整的验证曲线。

| 数据集 | 额外特征 | 固定 Flow | 固定全列 | 差值 | 配置 | C 倍数 | 选优 Flow | 选优全列 | 差值 | 论文最佳 MLP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALOI | [高斯 50%](search/aloi/random_feats-50/trials.json) | 90.85% | 90.79% | +0.06 | 4 / 4 | 0.25 | 93.65% | 92.38% | +1.27 | 96.0% |
| ALOI | [高斯 75%](search/aloi/random_feats-75/trials.json) | 91.64% | 88.09% | +3.55 | 1 / 0 | 1 | 93.90% | 88.09% | +5.81 | 96.0% |
| ALOI | [加噪副本 50%](search/aloi/corrupted_feats-50/trials.json) | 91.54% | 91.47% | +0.07 | 1 / 4 | 1 | 93.96% | 93.03% | +0.93 | 95.5% |
| ALOI | [加噪副本 75%](search/aloi/corrupted_feats-75/trials.json) | 90.82% | 88.83% | +1.99 | 4 / 2 | 0.25 | 93.68% | 89.91% | +3.77 | 95.9% |
| ALOI | [二阶乘积 50%](search/aloi/secondorder_feats-50/trials.json) | 91.87% | 92.54% | -0.67 | 1 / 1 | 1 | 95.21% | 95.27% | -0.06 | 96.1% |
| ALOI | [二阶乘积 75%](search/aloi/secondorder_feats-75/trials.json) | 91.93% | 92.80% | -0.87 | 1 / 1 | 1 | 95.06% | 95.25% | -0.19 | 96.0% |
| Covertype | [高斯 50%](search/covtype/random_feats-50/trials.json) | 87.87% | 88.76% | -0.89 | 4 / 4 | 0.25 | 94.52% | 93.24% | +1.28 | 97.0% |
| Covertype | [高斯 75%](search/covtype/random_feats-75/trials.json) | 87.58% | 87.63% | -0.05 | 4 / 4 | 0.25 | 94.37% | 90.24% | +4.13 | 97.0% |
| Covertype | [加噪副本 50%](search/covtype/corrupted_feats-50/trials.json) | 88.46% | 88.98% | -0.53 | 4 / 4 | 0.25 | 94.56% | 93.55% | +1.02 | 96.9% |
| Covertype | [加噪副本 75%](search/covtype/corrupted_feats-75/trials.json) | 87.51% | 88.05% | -0.53 | 4 / 4 | 0.25 | 94.04% | 91.00% | +3.04 | 96.9% |
| Covertype | [二阶乘积 50%](search/covtype/secondorder_feats-50/trials.json) | 88.59% | 89.70% | -1.12 | 4 / 4 | 0.25 | 94.60% | 94.64% | -0.04 | 97.0% |
| Covertype | [二阶乘积 75%](search/covtype/secondorder_feats-75/trials.json) | 88.33% | 90.14% | -1.81 | 4 / 4 | 0.25 | 94.47% | 94.65% | -0.18 | 96.9% |
| Eye Movements | [高斯 50%](search/eye/random_feats-50/trials.json) | 54.39% | 54.34% | +0.05 | 2 / 2 | 1 | 53.47% | 52.15% | +1.33 | 59.0% |
| Eye Movements | [高斯 75%](search/eye/random_feats-75/trials.json) | 54.75% | 50.37% | +4.39 | 1 / 4 | 1 | 53.02% | 49.77% | +3.24 | 58.4% |
| Eye Movements | [加噪副本 50%](search/eye/corrupted_feats-50/trials.json) | 54.62% | 56.12% | -1.51 | 1 / 4 | 1 | 53.88% | 56.03% | -2.15 | 58.8% |
| Eye Movements | [加噪副本 75%](search/eye/corrupted_feats-75/trials.json) | 53.43% | 50.87% | +2.56 | 0 / 2 | 1 | 53.43% | 51.69% | +1.74 | 57.1% |
| Eye Movements | [二阶乘积 50%](search/eye/secondorder_feats-50/trials.json) | 57.86% | 58.46% | -0.59 | 4 / 4 | 0.25 | 61.88% | 62.07% | -0.18 | 64.8% |
| Eye Movements | [二阶乘积 75%](search/eye/secondorder_feats-75/trials.json) | 58.64% | 57.72% | +0.91 | 4 / 4 | 0.25 | 63.80% | 60.97% | +2.83 | 65.4% |
| Gesture | [高斯 50%](search/gesture/random_feats-50/trials.json) | 44.15% | 45.16% | -1.01 | 1 / 0 | 1 | 44.46% | 45.16% | -0.71 | 59.4% |
| Gesture | [高斯 75%](search/gesture/random_feats-75/trials.json) | 46.84% | 42.48% | +4.35 | 4 / 1 | 0.25 | 45.11% | 41.62% | +3.49 | 61.0% |
| Gesture | [加噪副本 50%](search/gesture/corrupted_feats-50/trials.json) | 50.53% | 50.38% | +0.15 | 4 / 4 | 0.25 | 53.37% | 52.41% | +0.96 | 56.8% |
| Gesture | [加噪副本 75%](search/gesture/corrupted_feats-75/trials.json) | 49.06% | 48.96% | +0.10 | 1 / 1 | 1 | 51.54% | 48.41% | +3.14 | 53.3% |
| Gesture | [二阶乘积 50%](search/gesture/secondorder_feats-50/trials.json) | 49.16% | 50.94% | -1.77 | 4 / 4 | 0.25 | 53.57% | 54.48% | -0.91 | 61.9% |
| Gesture | [二阶乘积 75%](search/gesture/secondorder_feats-75/trials.json) | 50.63% | 49.77% | +0.86 | 4 / 4 | 0.25 | 54.13% | 54.28% | -0.15 | 61.5% |
| Helena | [高斯 50%](search/helena/random_feats-50/trials.json) | 35.21% | 34.99% | +0.21 | 4 / 2 | 0.25 | 38.27% | 35.64% | +2.62 | 38.6% |
| Helena | [高斯 75%](search/helena/random_feats-75/trials.json) | 34.54% | 33.60% | +0.94 | 4 / 0 | 0.25 | 37.61% | 33.60% | +4.01 | 38.7% |
| Helena | [加噪副本 50%](search/helena/corrupted_feats-50/trials.json) | 34.90% | 35.32% | -0.42 | 4 / 2 | 0.25 | 38.21% | 36.46% | +1.75 | 38.8% |
| Helena | [加噪副本 75%](search/helena/corrupted_feats-75/trials.json) | 34.88% | 34.26% | +0.62 | 4 / 0 | 0.25 | 37.79% | 34.26% | +3.53 | 38.6% |
| Helena | [二阶乘积 50%](search/helena/secondorder_feats-50/trials.json) | 35.86% | 36.40% | -0.54 | 4 / 2 | 0.25 | 38.03% | 38.26% | -0.23 | 38.4% |
| Helena | [二阶乘积 75%](search/helena/secondorder_feats-75/trials.json) | 35.34% | 36.58% | -1.24 | 4 / 2 | 0.25 | 37.87% | 38.60% | -0.74 | 38.8% |
| Jannis | [高斯 50%](search/jannis/random_feats-50/trials.json) | 70.97% | 69.45% | +1.52 | 4 / 4 | 0.25 | 70.69% | 68.54% | +2.15 | 72.2% |
| Jannis | [高斯 75%](search/jannis/random_feats-75/trials.json) | 70.81% | 65.56% | +5.24 | 4 / 1 | 0.25 | 71.06% | 65.60% | +5.46 | 72.1% |
| Jannis | [加噪副本 50%](search/jannis/corrupted_feats-50/trials.json) | 71.67% | 69.45% | +2.22 | 0 / 0 | 1 | 71.67% | 69.45% | +2.22 | 72.4% |
| Jannis | [加噪副本 75%](search/jannis/corrupted_feats-75/trials.json) | 71.32% | 67.93% | +3.39 | 4 / 4 | 0.25 | 71.39% | 67.87% | +3.52 | 72.1% |
| Jannis | [二阶乘积 50%](search/jannis/secondorder_feats-50/trials.json) | 72.00% | 71.73% | +0.27 | 4 / 0 | 0.25 | 72.21% | 71.73% | +0.48 | 73.5% |
| Jannis | [二阶乘积 75%](search/jannis/secondorder_feats-75/trials.json) | 72.23% | 71.24% | +1.00 | 4 / 0 | 0.25 | 72.73% | 71.24% | +1.49 | 74.1% |
| Otto | [高斯 50%](search/otto/random_feats-50/trials.json) | 77.59% | 76.47% | +1.12 | 4 / 1 | 0.25 | 78.26% | 75.99% | +2.27 | 80.8% |
| Otto | [高斯 75%](search/otto/random_feats-75/trials.json) | 76.54% | 74.11% | +2.42 | 4 / 0 | 0.25 | 78.09% | 74.11% | +3.98 | 80.8% |
| Otto | [加噪副本 50%](search/otto/corrupted_feats-50/trials.json) | 77.26% | 77.53% | -0.27 | 4 / 0 | 0.25 | 78.78% | 77.53% | +1.25 | 80.3% |
| Otto | [加噪副本 75%](search/otto/corrupted_feats-75/trials.json) | 76.68% | 76.10% | +0.58 | 4 / 2 | 0.25 | 78.60% | 75.94% | +2.67 | 80.4% |
| Otto | [二阶乘积 50%](search/otto/secondorder_feats-50/trials.json) | 78.50% | 79.23% | -0.74 | 2 / 2 | 1 | 79.61% | 79.38% | +0.23 | 80.8% |
| Otto | [二阶乘积 75%](search/otto/secondorder_feats-75/trials.json) | 78.00% | 77.99% | +0.01 | 4 / 2 | 0.25 | 79.38% | 78.77% | +0.61 | 80.7% |

## 验证集选择分布

| 配置 | Flow 入选次数 | 全列入选次数 |
|---|---:|---:|
| 0 | 2 | 9 |
| 1 | 8 | 6 |
| 2 | 2 | 10 |
| 3 | 0 | 0 |
| 4 | 30 | 17 |

Flow 在 30/42 组采用了 0.25 倍正则。正则与 MLP 配置一起变化，单靠胜出次数无法断定正则强弱的独立作用。

## 论文参照

调参后 Flow 有 23/42 组高于论文全列 MLP，0/42 组高于各条件的论文最佳 MLP。在有明确对应关系的 14 组高斯输入上，0 组高于 LassoFlexNet 表 7。论文报告值保留三位小数，本轮的搜索预算、初始化次数也不同。以上只作数值参照。

[固定配置与论文逐项比较](../table3.md) · [汇总数据](mlp_summary.json) · [运行与复核](RUN.md) · [结果摘要](README.md)
