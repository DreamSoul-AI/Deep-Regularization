# 1,024 维 XOR 的选列恢复率：AdaLN、预热长度与整列 dropout

2026 年 12 月 13 日 · 6 份新数据 · 8 种固定配置 · 48 个训练终点

**优先复核 AdaLN A、Y 预热 1,500 步、固定 50% 整列 dropout。** 这组与 3,000 步固定遮列组并列最高，Recall@2 都是 50%，两种长度都在 6 组中找齐了 3 组。短组总更新数为 9,000，长组为 10,500，短组少 14.3%。两组找齐的实例不完全相同。短组在 121455 找齐，长组在 121456 找齐。121452、121453 的八种配置均未选到真列。

![六份独立数据的逐组命中情况](recovery.png)

[矢量图 PDF](recovery.pdf)

## 同一批数据上的八组对照

| Y 预热 | 整列 dropout | MLP 命中 | MLP Recall@2 | MLP 全中 | AdaLN 命中 | AdaLN Recall@2 | AdaLN 全中 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,500 步 | 固定 50% | 0/12 | 0% | 0/6 | **6/12** | **50.00%** | **3/6** |
| 1,500 步 | P2 余弦衰减 | 2/12 | 16.67% | 1/6 | 5/12 | 41.67% | 2/6 |
| 3,000 步 | 固定 50% | 0/12 | 0% | 0/6 | **6/12** | **50.00%** | **3/6** |
| 3,000 步 | P2 余弦衰减 | 2/12 | 16.67% | 1/6 | 4/12 | 33.33% | 2/6 |

- **更换网络带来的差异最大。** 同一份数据内先平均四种预热配置，AdaLN 在四份数据上领先，两份持平，平均高 35.42 个百分点。不同网络的输入投影、时间条件及容量同时发生变化。
- **延长 Y 预热没有提高平均恢复率。** MLP 两种长度的真列命中逐例一致。AdaLN 固定遮列的两组总分打平，余弦衰减长组少命中一列。
- **P2 的收益不能直接迁移到 AdaLN。** 在 MLP 上，两种长度的 P2 都只在 121451 找齐两列。AdaLN 上，P2 相对固定遮列在短组、长组分别少命中 1 列、2 列。优先保留固定 50% 作为 AdaLN 对照。

## 预设的三项配对比较

每个实例先平均其余两个因素的四种组合，再比较所关心的因素。下表每项的独立配对数均为 6。列命中总数用于计算均值，不将 48 个模型视为独立样本。

| 比较 | 两侧平均 Recall@2 | 变化（百分点） | 胜 / 平 / 负 | 双侧 p | Holm 校正后 p |
|---|---:|---:|---:|---:|---:|
| MLP → AdaLN | 8.33% → 43.75% | +35.42 | 4 / 2 / 0 | 0.125 | 0.375 |
| 1,500 → 3,000 步 | 27.08% → 25.00% | −2.08 | 1 / 3 / 2 | 1 | 1 |
| 固定 → P2 | 25.00% → 27.08% | +2.08 | 2 / 3 / 1 | 1 | 1 |

双侧精确符号检验剔除平局。只有六个新种子和一个网络初始化，三项比较均未达到校正后的 0.05 水平。这些数值支持确定下一轮优先顺序，不能证明方法在其他数据或初始化上稳定占优。下一步宜固定 AdaLN A 与 50% dropout，先核对上游的数据生成和优化配方，再判断剩余差距来自哪里。

## 两套网络怎样比较

两组都用相同的 FM 目标、列门控、AdamW、ADMM 和终点打分规则。在每个实例、每种网络内，四种预热配方从同一份 X 预训练权重开始。Y 预热 1,500 或 3,000 步，之后均使用同一批 6,000 步稀疏更新抽样。P2 仅在 Y 预热阶段让整列 dropout 按余弦曲线从 75% 降到 25%，与固定 50% 组共用均匀随机数，平均遮列概率相同。

| 项目 | MLP | AdaLN A |
|---|---|---|
| 逐列输入 | 8 个空间通道 × 4 个时间通道 | 每个 X 列及 Y 各有 8 到 4 维投影 |
| 时间条件 | 逐列时间基和全局 Fourier 向量 | Fourier 向量调制三层 LayerNorm 的缩放和平移 |
| 终点列分数 | 门控绝对值乘首层列块范数 | 门控绝对值乘首层列块与投影转置之积的范数 |
| Y 模型参数量 | 4,247,297 | 621,473 |

AdaLN 采用无残差的 [joint A 版](https://github.com/DreamSoul-AI/Deep-Regularization/blob/434a278698ab73973c3acc0992b5e2064d8a78ef/studies/feature_ranking/compare_flow_adaln.py)。在 11 维和 1,024 维的随机输入上，与该提交逐项核对了网络初始权重、投影及列范数。将时间调制层设为相同非零权重后，CPU 前向预测和 gate 梯度的最大绝对差均为 0。比较涉及投影宽度、时间条件、归一化和参数量等多项变化，不能把差异单独归因于 LayerNorm。

### 和上游实验的区别

[上游数据生成](https://github.com/DreamSoul-AI/Deep-Regularization/blob/434a278698ab73973c3acc0992b5e2064d8a78ef/studies/feature_ranking/ranking_seed_sweep.py)先生成 512 维，再追加噪声列。[上游 A 版对照](https://github.com/DreamSoul-AI/Deep-Regularization/blob/434a278698ab73973c3acc0992b5e2064d8a78ef/studies/feature_ranking/compare_flow_fixed_backbones.py)使用三个数据种子的前两折。本轮直接生成 1,024 维，每个新种子取第一折，每例同样使用 705 个训练样本。上游的 [X 预训练](https://github.com/DreamSoul-AI/Deep-Regularization/blob/434a278698ab73973c3acc0992b5e2064d8a78ef/studies/feature_ranking/compare_grouped_flow.py)使用固定学习率并在 CPU 初始化临时输出头，[ADMM 抽样](https://github.com/DreamSoul-AI/Deep-Regularization/blob/434a278698ab73973c3acc0992b5e2064d8a78ef/studies/feature_ranking/compare_flow_fixed_c_512.py)另起种子 77。本轮两组均沿用本地余弦 X 学习率、GPU 临时输出头和种子 17 的后续抽样。相同的 XOR 定义和模型结构不足以使两批实验一一对应。

## 复核与复现

[预设协议](PROTOCOL.md) · [逐例排名](paired.csv) · [配置汇总](summary.csv) · [三项配对差值](contrasts.csv) · [训练设计](run/design.json) · [运行状态](run/status.json) · [校验记录](verification.json)

[训练程序](../../../experiments/ours_vs_lasso/xor_adaln.py)和[对照网络](../../../experiments/ours_vs_lasso/conditional_flow.py)只依赖 NumPy 和 PyTorch。[复核程序](../../../experiments/ours_vs_lasso/report_xor_adaln.py)使用保存的 48 份门控和有效列范数重新排序，重建每个种子的真实列位置，核对已锁定的 Top-2 列和源文件哈希。逐例 CSV 中的列号为置换前的索引，从 0 开始，真实列的排名从 1 开始。每个实例做两次 X 预训练，共 12 次。没有按测试集、真实列位置或中途排名选择停止步。

在仓库根目录用以下命令只读复核已有结果。此命令仅需 NumPy。

~~~bash
python -m experiments.ours_vs_lasso.report_xor_adaln
~~~

实测环境为 Python 3.10、NumPy 2.2.6、PyTorch 2.5.1+cu121、GeForce RTX 3060 Ti。训练使用 CUDA Graph，重绘图表另需 Matplotlib。[软件测试](../../../tests/ours_vs_lasso/test_xor_adaln.py)使用 pytest。需要独立重跑时使用新的输出路径，保留原始结果。

~~~bash
python -m pytest -q tests/ours_vs_lasso/test_xor_adaln.py
python -m experiments.ours_vs_lasso.xor_adaln freeze --out .tmp/xor-adaln-run
python -m experiments.ours_vs_lasso.xor_adaln run --out .tmp/xor-adaln-run
python -m experiments.ours_vs_lasso.report_xor_adaln --run .tmp/xor-adaln-run --write .tmp/xor-adaln-review
~~~

固定训练配方不会消除不同硬件、CUDA 版本和算子带来的数值差异。该验证保持原有默认模型和论文表格不变。
