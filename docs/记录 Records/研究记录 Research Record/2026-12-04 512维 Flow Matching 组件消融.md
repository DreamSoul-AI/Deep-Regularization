# 512 维 Flow Matching 组件消融

## 要回答的问题

找出 512 维 XOR 和 Ring 的特征排名依赖哪些组件。当前参照是 32 通道 MLP，先做 1,500 步无标签 $X$ 去噪，再做 3,000 步联合 $Y$ 预热并用 50% 列 dropout，之后做 6,000 步 ADMM。旧实验已单独测过从最优配方去掉 $X$ 预训练和去掉 dropout。本轮补齐最简基线、配方之间缺失的对照，以及输入编码减宽。

## 可精简的输入编码

用同三个种子的 Fold 2–5 复核直接基线和两档减宽，合并后每项任务覆盖 18 个 Fold。每个新增 Fold 各配方共享训练划分，Fold 2–3 用 705 行训练，Fold 4–5 用 706 行。新增拟合 72 次，32 通道完整配方复用已有同 Fold 结果。相同数据种子的 Fold 会共享样本，18 个结果覆盖三个独立数据种子。

| 配方 | XOR 两列都进前二 | Ring 两列都进前二 | 可训练参数 |
| --- | ---: | ---: | ---: |
| 完整配方，32 通道 | 18/18 | 18/18 | 2,149,633 |
| 完整配方，8 通道 | 18/18 | 18/18 | 576,769 |
| 完整配方，1 通道 | 18/18 | 0/18 | 118,017 |
| 直接 Flow Matching，32 通道，无 gate、无 ADMM | 0/18 | 17/18 | 2,149,121 |

**两个任务采用同一套训练时，可以先把每列 32 通道减到 8。** 每列保留原值和 7 个高斯基，时间继续单独输入。两项排名都保持满分，参数减少约 73%。Ring 的非零 $Z$ 列数中位数由 46 增至 78，XOR 两者均为 11。本轮支持缩减通道用于排名，稀疏支持集大小仍需单独比较。

**Ring 的简化空间主要在训练流程，XOR 的简化空间主要在输入编码。** Ring 的直接基线只漏一组，种子 8 的 Fold 2 把真值排在第 1、3。XOR 采用完整训练时，单通道也能全中；直接训练的 0/18 表明仍需保留有效训练配方。原数据定义提供了一个解释线索。Ring 的单列绝对偏离中心时会改变标签概率，理想基准 XOR 中单独给出任一真值列时，标签概率仍为一半。这个区别与两项对训练和输入编码的依赖一致。 [数据生成源码](<../../../src/deep_regularization/feature_selection_data.py>)

![18 个 Fold 复核。各单元格给出两列真值在前二的命中数。](<20261204-flow-component-ablation/compact-confirmation.png>)

[复核逐 Fold 分数](<20261204-flow-component-ablation/compact-confirmation.json>) · [可编辑 SVG](<20261204-flow-component-ablation/compact-confirmation.svg>)

## 12 组排名结果

表中计数表示两列真值同时进入前二，分母是每个任务的 6 个配对 Fold。

| 配方 | XOR | Ring |
| --- | ---: | ---: |
| 直接 Flow Matching，无 gate、无 ADMM | 0/6 | 6/6 |
| 直接 Flow Matching + gate | 0/6 | 6/6 |
| 直接 Flow Matching + gate + ADMM | 0/6 | 6/6 |
| 直接组加 $Y$ 预热，0% dropout | 0/6 | 6/6 |
| 直接组加 $X$ 预训练，无 $Y$ 预热 | 0/6 | 6/6 |
| 完整配方去掉 $X$ 预训练 | 4/6 | 6/6 |
| 完整配方去掉 feature dropout | 3/6 | 6/6 |
| 完整配方去掉 ADMM | 2/6 | 6/6 |
| 完整配方去掉 gate 和 ADMM | 0/6 | 6/6 |
| 完整配方，32 通道 | 6/6 | 6/6 |
| 完整配方，8 个空间通道 | 6/6 | 6/6 |
| 完整配方，1 个原始输入通道 | 6/6 | 0/6 |

![每个 Fold 排进前二的真值数。0、1、2 分别表示命中零列、一列、两列。](<20261204-flow-component-ablation/top-two-by-fold.png>)

**XOR 最依赖带列 dropout 的联合 $Y$ 预热，以及预热后的 ADMM。** 在完整配方中去掉 dropout，命中从 6/6 降到 3/6。去掉 ADMM 降到 2/6。两项都各自有配对对照。无 ADMM 条件下，再去掉 gate 从 2/6 降到 0/6。ADMM 直接从头训练是 0/6，但六个 Fold 的前二总计仍命中一列。无 dropout、已有 $X$ 预训练时，加 $Y$ 预热把命中从 0/6 提到 3/6；无 $X$ 预训练时，单加 $Y$ 预热仍为 0/6。每个任务只检查排名，本表无生成质量或下游预测指标。

**历史较大的配对中，dropout 的影响在 ADMM 之前就出现。** 固定 32 通道、$X$ 预训练和联合 $Y$ 预热，XOR 在预热结束时，50% dropout 已有 9/18 个 Fold 把两列都排进前二，0% 是 0/18。两组最终分别为 18/18 和 11/18。关掉 $X$ 预训练而保留 50% dropout，最终是 15/18。此前只更新 gate 的预热有 2/18，表明应把联合预热与只动 gate 分开理解。可能的解释是随机屏蔽整列让骨干较难依赖固定的噪声列组合。这轮只测了 dropout 的影响，尚未定位这种影响的具体机制。 [骨干、预热冻结和 $X$ 预训练配对](<2026-12-03 512维 Flow Matching 骨干配对实验.md>)

**前二命中和稀疏支持集是两个读出。** 8 和 32 通道在筛查中都将两列真值保留在非零 $Z$ 内。Ring 的 $Z$ 非零列数中位数，8 通道为 74，32 通道为 48。删去每列的时间基乘积保住了当前排名，训练中的稀疏程度也随之变化。1 通道的 Ring 共 12 个前二位置中没有真值。

[逐 Fold 排名](<20261204-flow-component-ablation/folds.csv>) · [指标表](<20261204-flow-component-ablation/metrics.csv>) · [完整分数和配置](<20261204-flow-component-ablation/summary.json>) · [可编辑 SVG](<20261204-flow-component-ablation/top-two-by-fold.svg>)

## 配对协议

固定数据种子 7、8、9，各使用 Fold 0、1。每个数据集共 1,000 行，筛查中每个 Fold 使用 705 行训练、128 行开发、167 行测试，与存档基线逐组核对数据与划分哈希。两任务都以干净的 $X$ 为条件，预测干净的 $Y$，$Y$ 的学习率固定 0.001，合计 9,000 个更新步。关闭 $Y$ 预热的配方从第一步开始优化目标，启用 ADMM 时同样从第一步起使用一致性项，对应 9,000 个 ADMM 步。开启预热时，前 3,000 步不加 ADMM，后 6,000 步按配置启用。两任务各自复用原配方的校准 $C$，固定 $\rho=0.03$，每 32 个 AdamW 步更新 $Z$ 和对偶变量。减宽后也用同一个 $C$，首层权重块范数和由其计算的实际阈值随模型变化。真值只用于评估。

| 配方 | $X$ 预训练 | $Y$ 预热 | 预热列 dropout | ADMM | 可训练 gate | 每列通道 |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 完整配方 | 1,500 | 3,000 | 50% | 有 | 有 | 32 |
| 去掉 $X$ 预训练 | 0 | 3,000 | 50% | 有 | 有 | 32 |
| 去掉 dropout | 1,500 | 3,000 | 0% | 有 | 有 | 32 |
| 直接 Flow Matching | 0 | 0 | 0% | 无 | 无 | 32 |
| 直接 Flow Matching + gate | 0 | 0 | 0% | 无 | 有 | 32 |
| 直接 Flow Matching + gate + ADMM | 0 | 0 | 0% | 有 | 有 | 32 |
| 只保留 $Y$ 预热 | 0 | 3,000 | 0% | 有 | 有 | 32 |
| 有 $X$ 预训练，直接进入 $Y$ + ADMM | 1,500 | 0 | 0% | 有 | 有 | 32 |
| 完整配方去掉 ADMM | 1,500 | 3,000 | 50% | 无 | 有 | 32 |
| 完整配方去掉 gate 和 ADMM | 1,500 | 3,000 | 50% | 无 | 无 | 32 |
| 8 个空间通道 | 1,500 | 3,000 | 50% | 有 | 有 | 8 |
| 1 个原始输入通道 | 1,500 | 3,000 | 50% | 有 | 有 | 1 |

前三行复用已有的同 Fold 结果。共复核 36 个存档结果和 108 个新训练结果。直接基线保留 32 通道输入编码，使前三级比较只依次加入 gate、ADMM。没有可训练 gate 的组固定 $g=1$，排名直接按首层输入权重块范数 $A$。其余组统一排 $A|g|$。没有 ADMM 时不存在稀疏辅助变量，不计算 $Z$。主指标是两列真值同时进前二的 Fold 数，另看终点 Recall@2 与 $Z$。

对比有无 $Y$ 预热时，两组都关闭 dropout，分别在有、无 $X$ 预训练的条件下比较。对比 $X$ 和 dropout 时，固定 $Y$ 预热和 ADMM，组成 2×2 配对。8 通道保留原始值和 7 个高斯基函数，取消每列空间基与 4 个时间基的乘积，公共 Fourier 时间输入继续提供给 MLP。1 通道只保留原始值。两种减宽都保留宽度 128 的后端，第一层参数量随每列通道数缩减。用固定输入和整列掩码核过三种前向形状、8 通道的空间特征和首层权重块范数。

## 复跑

从仓库根目录运行。本机使用 RTX 5090 D v2、PyTorch 2.11.0+cu130、Python 3.13.9。每次只运行一个 CUDA 训练进程，CPU 计算限制为单线程。初次启动时 8 通道组在捕获 CUDA Graph 期间创建了时间结点张量，捕获失败。改成模型缓冲区提前加载后，由空输出目录重跑；报告采用重跑结果。

~~~powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$python = '.tmp/all-baselines-20261128/env/Scripts/python.exe'
$e = 'docs/研究记录 Research Record'
& $python -u -m studies.feature_ranking.ablate_conditional_flow --matched "$e/20261203-flow-backbone-matched/summary.json" --x-pretraining "$e/20261203-flow-x-pretraining-ablation/summary.json" --out '.tmp/flow-component-ablation-20261204-v2' --folds 0 1
& $python -u -m studies.feature_ranking.ablate_conditional_flow --matched "$e/20261203-flow-backbone-matched/summary.json" --x-pretraining "$e/20261203-flow-x-pretraining-ablation/summary.json" --out '.tmp/flow-component-check-20261204' --folds 2 3 4 5 --arm plain spatial8 raw1
~~~
