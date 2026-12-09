# 表 3 补充 · 七个多分类任务的扩列评估

本表保留首轮与文献的对比，另见[本地全列配对和双方各 5 个配置的验证选优](paired/table3.md)。

下表为固定配置的单次测试准确率，均以百分比表示。每项沿用原数据集的 MLP 和预处理配置。50% 表示添加与原列数相同的额外列，75% 表示添加三倍。两种设置均选择与原列数相同的列数。

| 数据集 | 类数 | 选列 | 高斯 50% | 高斯 75% | 副本 50% | 副本 75% | 乘积 50% | 乘积 75% | 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [ALOI](neurips23/aloi/) | 1,000 | 128 | 90.85 | 91.64 | 91.54 | 90.82 | 91.87 | 91.93 | 91.44 |
| [Covertype](neurips23/covtype/) | 7 | 54 | 87.87 | 87.58 | 88.46 | 87.51 | 88.59 | 88.33 | 88.06 |
| [Eye Movements](neurips23/eye/) | 3 | 26 | 54.39 | 54.75 | 54.62 | 53.43 | 57.86 | 58.64 | 55.61 |
| [Gesture](neurips23/gesture/) | 5 | 32 | 44.15 | 46.84 | 50.53 | 49.06 | 49.16 | 50.63 | 48.40 |
| [Helena](neurips23/helena/) | 100 | 27 | 35.21 | 34.54 | 34.90 | 34.88 | 35.86 | 35.34 | 35.12 |
| [Jannis](neurips23/jannis/) | 4 | 54 | 70.97 | 70.81 | 71.67 | 71.32 | 72.00 | 72.23 | 71.50 |
| [Otto](neurips23/otto/) | 9 | 93 | 77.59 | 76.54 | 77.26 | 76.68 | 78.50 | 78.00 | 77.43 |
| 七项均值 | — | — | 65.86 | 66.10 | 67.00 | 66.25 | 67.69 | 67.87 | 66.79 |

## 同一输入下的论文参照

下表改用 0 至 1 的准确率。全列、Deep Lasso 和最佳 MLP 来自 [NeurIPS 2023 表 1–3 的原文记录](../binary-main/published.md)。LassoFlexNet 仅列公开表 7 的独立高斯结果。表 8 的扩列方式有歧义，未用于比较。

参考名次把本地结果插入该条件已发表的 MLP 行。最佳 MLP 包括使用全部特征的 MLP，不包含 FT-Transformer 或另列的 LassoFlexNet。论文报告经过搜索的结果，本轮固定配置、每组一次。参考名次无法用于同预算或显著性判断。原值保留三位小数，接近的名次可能受四舍五入影响。

选回原列表示入选集合包含的原始输入列数。原始列本身可能无关，加噪副本和二阶乘积也可能有预测力，因此这列不等于真特征恢复率。

### 高斯

| 数据集 | 扩列占比 | 选回原列 | Flow | 全列 | Deep Lasso | 最佳 MLP | 参考名次 | LassoFlexNet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [ALOI](neurips23/aloi/random_feats-50.json) | 50% | 99/128 | 0.9085 | 0.941 | 0.959 | 0.960 | 11/11 | 0.962 |
| [ALOI](neurips23/aloi/random_feats-75.json) | 75% | 103/128 | 0.9164 | 0.925 | 0.957 | 0.960 | 10/10 | 0.958 |
| [Covertype](neurips23/covtype/random_feats-50.json) | 50% | 38/54 | 0.8787 | 0.961 | 0.968 | 0.970 | 11/11 | 0.969 |
| [Covertype](neurips23/covtype/random_feats-75.json) | 75% | 32/54 | 0.8758 | 0.955 | 0.969 | 0.970 | 10/10 | 0.968 |
| [Eye Movements](neurips23/eye/random_feats-50.json) | 50% | 13/26 | 0.5439 | 0.538 | 0.573 | 0.590 | 10/11 | 0.720 |
| [Eye Movements](neurips23/eye/random_feats-75.json) | 75% | 15/26 | 0.5475 | 0.502 | 0.569 | 0.584 | 7/10 | 0.665 |
| [Gesture](neurips23/gesture/random_feats-50.json) | 50% | 8/32 | 0.4415 | 0.466 | 0.485 | 0.594 | 11/11 | 0.609 |
| [Gesture](neurips23/gesture/random_feats-75.json) | 75% | 7/32 | 0.4684 | 0.417 | 0.479 | 0.610 | 7/10 | 0.602 |
| [Helena](neurips23/helena/random_feats-50.json) | 50% | 19/27 | 0.3521 | 0.366 | 0.383 | 0.386 | 11/11 | 0.396 |
| [Helena](neurips23/helena/random_feats-75.json) | 75% | 18/27 | 0.3454 | 0.348 | 0.387 | 0.387 | 10/10 | 0.392 |
| [Jannis](neurips23/jannis/random_feats-50.json) | 50% | 30/54 | 0.7097 | 0.703 | 0.720 | 0.722 | 10/11 | 0.730 |
| [Jannis](neurips23/jannis/random_feats-75.json) | 75% | 24/54 | 0.7081 | 0.671 | 0.721 | 0.721 | 8/10 | 0.721 |
| [Otto](neurips23/otto/random_feats-50.json) | 50% | 67/93 | 0.7759 | 0.773 | 0.802 | 0.808 | 10/11 | 0.815 |
| [Otto](neurips23/otto/random_feats-75.json) | 75% | 53/93 | 0.7654 | 0.749 | 0.800 | 0.808 | 8/10 | 0.805 |

### 加噪副本

| 数据集 | 扩列占比 | 选回原列 | Flow | 全列 | Deep Lasso | 最佳 MLP | 参考名次 | LassoFlexNet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [ALOI](neurips23/aloi/corrupted_feats-50.json) | 50% | 85/128 | 0.9154 | 0.946 | 0.955 | 0.955 | 11/11 | — |
| [ALOI](neurips23/aloi/corrupted_feats-75.json) | 75% | 72/128 | 0.9082 | 0.921 | 0.959 | 0.959 | 10/10 | — |
| [Covertype](neurips23/covtype/corrupted_feats-50.json) | 50% | 37/54 | 0.8846 | 0.965 | 0.968 | 0.969 | 11/11 | — |
| [Covertype](neurips23/covtype/corrupted_feats-75.json) | 75% | 24/54 | 0.8751 | 0.956 | 0.968 | 0.969 | 10/10 | — |
| [Eye Movements](neurips23/eye/corrupted_feats-50.json) | 50% | 13/26 | 0.5462 | 0.557 | 0.577 | 0.588 | 11/11 | — |
| [Eye Movements](neurips23/eye/corrupted_feats-75.json) | 75% | 10/26 | 0.5343 | 0.518 | 0.554 | 0.571 | 8/10 | — |
| [Gesture](neurips23/gesture/corrupted_feats-50.json) | 50% | 18/32 | 0.5053 | 0.525 | 0.525 | 0.568 | 11/11 | — |
| [Gesture](neurips23/gesture/corrupted_feats-75.json) | 75% | 14/32 | 0.4906 | 0.503 | 0.517 | 0.533 | 8/10 | — |
| [Helena](neurips23/helena/corrupted_feats-50.json) | 50% | 18/27 | 0.3490 | 0.370 | 0.388 | 0.388 | 10/11 | — |
| [Helena](neurips23/helena/corrupted_feats-75.json) | 75% | 14/27 | 0.3488 | 0.356 | 0.386 | 0.386 | 9/10 | — |
| [Jannis](neurips23/jannis/corrupted_feats-50.json) | 50% | 35/54 | 0.7167 | 0.703 | 0.721 | 0.724 | 9/11 | — |
| [Jannis](neurips23/jannis/corrupted_feats-75.json) | 75% | 23/54 | 0.7132 | 0.686 | 0.718 | 0.721 | 7/10 | — |
| [Otto](neurips23/otto/corrupted_feats-50.json) | 50% | 62/93 | 0.7726 | 0.778 | 0.801 | 0.803 | 11/11 | — |
| [Otto](neurips23/otto/corrupted_feats-75.json) | 75% | 49/93 | 0.7668 | 0.762 | 0.804 | 0.804 | 8/10 | — |

### 二阶乘积

| 数据集 | 扩列占比 | 选回原列 | Flow | 全列 | Deep Lasso | 最佳 MLP | 参考名次 | LassoFlexNet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [ALOI](neurips23/aloi/secondorder_feats-50.json) | 50% | 87/128 | 0.9187 | 0.960 | 0.961 | 0.961 | 10/11 | — |
| [ALOI](neurips23/aloi/secondorder_feats-75.json) | 75% | 58/128 | 0.9193 | 0.952 | 0.959 | 0.960 | 9/10 | — |
| [Covertype](neurips23/covtype/secondorder_feats-50.json) | 50% | 35/54 | 0.8859 | 0.969 | 0.969 | 0.970 | 11/11 | — |
| [Covertype](neurips23/covtype/secondorder_feats-75.json) | 75% | 21/54 | 0.8833 | 0.969 | 0.969 | 0.969 | 9/10 | — |
| [Eye Movements](neurips23/eye/secondorder_feats-50.json) | 50% | 18/26 | 0.5786 | 0.631 | 0.648 | 0.648 | 11/11 | — |
| [Eye Movements](neurips23/eye/secondorder_feats-75.json) | 75% | 15/26 | 0.5864 | 0.630 | 0.647 | 0.654 | 9/10 | — |
| [Gesture](neurips23/gesture/secondorder_feats-50.json) | 50% | 19/32 | 0.4916 | 0.605 | 0.600 | 0.619 | 11/11 | — |
| [Gesture](neurips23/gesture/secondorder_feats-75.json) | 75% | 20/32 | 0.5063 | 0.598 | 0.582 | 0.615 | 10/10 | — |
| [Helena](neurips23/helena/secondorder_feats-50.json) | 50% | 15/27 | 0.3586 | 0.383 | 0.384 | 0.384 | 10/11 | — |
| [Helena](neurips23/helena/secondorder_feats-75.json) | 75% | 11/27 | 0.3534 | 0.388 | 0.378 | 0.388 | 8/10 | — |
| [Jannis](neurips23/jannis/secondorder_feats-50.json) | 50% | 29/54 | 0.7200 | 0.719 | 0.733 | 0.735 | 10/11 | — |
| [Jannis](neurips23/jannis/secondorder_feats-75.json) | 75% | 22/54 | 0.7223 | 0.717 | 0.740 | 0.741 | 8/10 | — |
| [Otto](neurips23/otto/secondorder_feats-50.json) | 50% | 64/93 | 0.7850 | 0.800 | 0.805 | 0.808 | 11/11 | — |
| [Otto](neurips23/otto/secondorder_feats-75.json) | 75% | 57/93 | 0.7800 | 0.792 | 0.805 | 0.807 | 10/10 | — |

[全部 42 组对应的 MLP 参照值](summary.json) · [协议与运行记录](RUN.md) · [多分类汇总](README.md)
