# 512 维 XOR 与 Ring 正则扫描实验

本页为既有研究／运行记录的资料副本，本轮只整理文档。文中历史阶段、分支与执行结果保留原义；标明为历史材料的本地原始载荷未随本次提交发布。当前任务与验收以现行计划为准。

独立确认的两任务平均 Recall@2 为 ADMM 固定 C 72.50%、校准 C 71.67%。LassoNet 固定起点和 auto 分别为 47.50% 和 49.17%。

比较训练前按稠密模型校准 ADMM 的 C，以及 LassoNet 的 auto 起点，评价指标为真实特征 Recall@2。开发种子为 1–5，独立确认种子为 6–10。每个种子生成 1,000 条数据，每任务 6 折，总计 120 个配对任务折。配对方法使用相同特征置换、训练划分和训练折标准化。随机性来自独立数据种子，模型初始化沿原设置固定。

## 独立确认

| 方法 | XOR | Ring | 两任务等权均值 |
| --- | ---: | ---: | ---: |
| 稠密 warm-up | 88.33% | 13.33% | 50.83% |
| ADMM 固定 C | 100.00% | 45.00% | 72.50% |
| ADMM 校准 C | 100.00% | 43.33% | 71.67% |
| LassoNet 固定起点 | 95.00% | 0.00% | 47.50% |
| LassoNet auto | 98.33% | 0.00% | 49.17% |
| Random Forest | 0.00% | 100.00% | 50.00% |

![独立确认集的 Recall@2 与逐种子结果](02-confirmation-ranking.png)

每个空心点是一个独立数据种子在六折上的平均。两任务等权平均。

| 配对比较 | 任务 | Recall@2 差值 | 95% 配对 bootstrap 区间 | 胜 / 平 / 负 |
| --- | --- | ---: | ---: | ---: |
| ADMM calibrated − fixed | XOR | +0.00 pp | [+0.00, +0.00] pp | 0 / 5 / 0 |
| ADMM calibrated − fixed | Ring | -1.67 pp | [-6.67, +3.33] pp | 1 / 2 / 2 |
| ADMM calibrated − fixed | 两任务均值 | -0.83 pp | [-3.33, +1.67] pp | 1 / 2 / 2 |
| LassoNet auto − fixed | XOR | +3.33 pp | [+0.00, +10.00] pp | 1 / 4 / 0 |
| LassoNet auto − fixed | Ring | +0.00 pp | [+0.00, +0.00] pp | 0 / 5 / 0 |
| LassoNet auto − fixed | 两任务均值 | +1.67 pp | [+0.00, +5.00] pp | 1 / 4 / 0 |

区间按 5 个配对数据种子重采样 20,000 次。同一种子的六折先平均。
固定 C 与校准 C 在确认折的终点非零 Z 中位数分别为 14.5 与 2。

## 开发集与冻结配置

开发集选出固定 C=0.1 和校准第 2 档。选择规则为 XOR/Ring 等权 Recall@2，平局取较低档。确认折只根据自己的训练数据计算已冻结档位的 C，实际范围 0.2010–0.2378。稠密参考和所有训练档位沿用原评分。

![开发集的正则强度、排名和非零 Z](01-development-sweep.png)

全部 120 折中，120 折以软阈值饱和点计算网格。各折在首次 prox 受上限限制的列数为 508–512。校准曲线的横坐标为各折 C 的中位数，横线为第 10 至第 90 百分位。

| 网格 | 档位 | XOR | Ring | 等权均值 |
| --- | --- | ---: | ---: | ---: |
| 固定 | 0.0125 | 90.00% | 35.00% | 62.50% |
| 固定 | 0.025 | 91.67% | 35.00% | 63.33% |
| 固定 | 0.05 | 93.33% | 45.00% | 69.17% |
| 固定 | 0.1 | 93.33% | 55.00% | 74.17% |
| 校准 | 第 1 档 | 93.33% | 48.33% | 70.83% |
| 校准 | 第 2 档 | 93.33% | 50.00% | 71.67% |
| 校准 | 第 3 档 | 83.33% | 33.33% | 58.33% |
| 校准 | 第 4 档 | 76.67% | 13.33% | 45.00% |
| 校准 | 第 5 档 | 76.67% | 11.67% | 44.17% |

## LassoNet 路径

![LassoNet 固定起点与自动起点的稀疏路径](03-lassonet-paths.png)

曲线显示各任务确认折在给定正 λ 时的非零输入数中位数，阴影为中间 50%。当前支持数可以随训练波动，两种设置都按每个特征的第一次退出强度排名，路径倍率为 1.02。

| 确认集 | 起点范围 | 首次退出 λ 中位数 | 正 λ 档数中位数 | 完整路径 |
| --- | ---: | ---: | ---: | ---: |
| fixed | 3.2768–3.2768 | 3.690 | 215.5 | 60/60 |
| auto | 0.8192–1.6384 | 2.119 | 318.5 | 60/60 |

## 复核与复跑

ADMM 复用 500/120 轮、初始 ρ=50、自适应训练阈值和最终 A × Gate 加软阈值的读出。稠密 warm-up 直接按 A × Gate 排名。Random Forest 固定 500 棵树。LassoNet 使用 0.0.22 的原生完整路径。所有训练均使用 CPU，稀疏校准使用训练折。

共核验 120 组数据哈希、ADMM 原分数与排名、240 条 LassoNet 完整路径及首次退出分数。开发集固定 C 使用已核验的原检查点。

[逐折数据](fold_metrics.csv) · [汇总数据](summary.json) · [扫参图 SVG](01-development-sweep.svg) · [确认结果 SVG](02-confirmation-ranking.svg) · [LassoNet 路径 SVG](03-lassonet-paths.svg)

本地逐折分数、配置、日志与运行脚本位于 `.tmp/ranking-calibration-full-20261129-051411/`。独立确认的训练入口读取开发阶段保存的 selection.json。开发集固定档的复跑命令见[既有扫描记录](../README.md)。

以下从仓库根目录执行。训练命令会按数据和配置哈希续跑。

~~~powershell
$run = '.tmp/ranking-calibration-full-20261129-051411'
$python = '.tmp/all-baselines-20261128/env/Scripts/python.exe'
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $python $run/run_admm.py $run development 3
& $python $run/run_admm.py $run confirmation 3
& $python $run/run_lassonet_low_cpu.py $run 4
& $python $run/make_report.py --input $run --output 'docs/ranking-dashboard/penalty-sweep/full-512'
~~~
