# 固定 C 的 LayerScale 与双层 FFN

**单层残差加 128 维 LayerScale 的 G 与原 AdaLN 一样，四种条件全部命中。** G 在 1024 维 Ring 更早持续找回两列真值。双层 FFN 加 LayerScale 的 I 在同一条件漏选两次。建议保留 A 为基线，把 G 作为下一轮独立 seed 验证的候选。暂不更改默认模型。

| 结构 | 512 Ring | 512 XOR | 1024 Ring | 1024 XOR | 总计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 原 AdaLN | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |
| B 单层残差 | 6/6 | 6/6 | 6/6 | 3/6 | 21/24 |
| G 单层残差加 LayerScale | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |
| H 双层 FFN 残差 | 6/6 | 6/6 | 6/6 | 5/6 | 23/24 |
| I 双层 FFN 加 LayerScale | 6/6 | 6/6 | 4/6 | 6/6 | 22/24 |

每格为 6 次配对实验中两列真值同时排进前二的次数。新增 G、H、I 共 72 次训练，复用 A、B 共 48 份同条件结果，全部核对了预热末和终点的逐列分数。总计为多条件下的描述性汇总，独立数据 seed 只有三个。

![各次排名与命中](<20261213-flow-layerscale/comparison.png>)

## 1024 维的三个判断

1. **单层残差用上 LayerScale，补回了原来漏掉的三次 XOR。** seed 8 的 Fold 0、1 和 seed 9 的 Fold 1 原来均未在观测点同时命中两列，G 在三次终点都排到了前二。Ring 维持 6/6。B 与 G 是同一个单层分支，只增加三组逐通道缩放。
2. **双层 FFN 的收益依赖任务。** H 换成 I 后，XOR 挽回 seed 8、Fold 1 的一次失败，但 Ring 在 seed 9 的两个 Fold 分别变为 (183, 240) 和 (13, 15)。这里不能从单层 G 的改善推断所有 FFN 都适合加入相同的缩放。
3. **G 和 A 的最终排名相同，Ring 训练过程不同。** 在 1024 维，G 两个任务的预热末都是 0/6，之后才全部找回。Ring 上，G 第 1280 步开始在余下各记录点均为 6/6，A 要到第 5888 步。XOR 上两者都是第 3328 步。这里是事后核对记录点，不能据此按真值早停。

| 1024 维结构 | Ring 验证 MSE | XOR 验证 MSE | Ring 持续全中起点 | XOR 持续全中起点 |
| --- | ---: | ---: | ---: | ---: |
| A 原 AdaLN | 0.828 | 0.060 | 5888 | 3328 |
| B 单层残差 | 0.175 | 0.629 | 2304 | 未达成 |
| G 单层残差加缩放 | 0.243 | 0.047 | 1280 | 3328 |
| H 双层 FFN 残差 | 0.415 | 0.228 | 5888 | 未达成 |
| I 双层 FFN 加缩放 | 0.934 | 0.080 | 未达成 | 1504 |

表中 MSE 取六次验证去噪误差的均值，数值越小越好。持续全中起点指从该步开始六次实验在所有剩余观测点都命中两列。每次仅有 31 个观测点，中间可能存在未记录的波动。

## 缩放向量学到了什么

![1024 维缩放分布](<20261213-flow-layerscale/scales.png>)

G 在 1024 维 Ring 上的三层缩放均值分别是 0.137、0.143、0.166，XOR 上是 0.134、0.164、0.170。初始均为 0.1，最终每层内部都有差异。例如 G 在 XOR 第一层的 768 个通道观测中有 58 个为负值。缩放允许反向修正，未限制在 0 到 1 之间。

这说明模型学到了逐通道差异，尚不能确定改善来自较小的初始残差、可学习性还是逐通道自由度。下一轮可以在 B、G 之间增加固定 0.1 和每层单个可学习标量两组，配合新 seed 验证。

[逐 Fold 名次](<20261213-flow-layerscale/paired.csv>) · [分组汇总](<20261213-flow-layerscale/summary.csv>) · [各层缩放统计](<20261213-flow-layerscale/scales.csv>)

## 模型结构

[上一轮的 A、B](<2026-12-13 512与1024维固定 C 骨干消融.md>)使用完全相同的输入、时间编码和首层。X 与带噪的 Y 各自展开为原值和七个高斯响应，X 的每列乘一个 gate，每列独立投影为 4 维。Y 保留，不参与特征筛选。拼接后经线性层和 SiLU 得到 128 维表示，后面串联三个块。

```mermaid
flowchart LR
    X["X 和带噪 Y<br/>每列 8→4"] --> P["2052 或 4100 → 128<br/>SiLU"]
    P --> H["块输入 h"]
    H --> B["B / G<br/>Linear 128→128<br/>AdaLN → SiLU"]
    H --> F["H / I<br/>AdaLN → Linear 128→256<br/>SiLU → Linear 256→128"]
    T["时间 t<br/>16 维正余弦"] --> B
    T --> F
    B --> S["G / I 逐通道缩放<br/>B / H 直接通过"]
    F --> S
    S --> Add["与 h 相加"]
    H --> Add
    Add --> O["三个块后<br/>线性预测去噪修正量"]
```

图中两条分支为备选结构，每个模型只走一条。记 $N_t$ 为带时间调制的 LayerNorm，$\phi$ 为 SiLU。线性层省略偏置。

| 组 | 每个块的输出 | 作用 |
| --- | --- | --- |
| A | $\phi(N_t(W h))$ | 原 AdaLN，无残差 |
| B | $h+\phi(N_t(W h))$ | 单层残差 |
| G | $h+\alpha\odot\phi(N_t(W h))$ | 对 B 加 LayerScale |
| H | $h+W_2\phi(W_1 N_t(h))$ | 双层 FFN 残差 |
| I | $h+\alpha\odot W_2\phi(W_1 N_t(h))$ | 对 H 加 LayerScale |

每块有各自独立的 $\alpha\in\mathbb R^{128}$，每个分量从 0.1 开始训练。三个块共增加 384 个标量。它们控制隐藏通道的残差幅度，与时间调制、输入 gate 和 ADMM 的列阈值相互独立。首层对 X 的每列仍按 $A_j\lvert g_j\rvert$ 输出一个分数，$A_j$ 为首层权重块与列投影合成后的 Frobenius 范数。

- B 与 G、H 与 I 各自只改变是否用可学习的 LayerScale。运行前把缩放设为全 1，检查与未加缩放的对应结构逐项输出一致。设为全 0 时，检查三个块只传递原输入。另核对独立参数、梯度与首层列范数。测试用的模型不进入训练。
- B 与 H 的差别同时包括线性层数、FFN 宽度和 AdaLN 在块中的位置。G 与 I 同理。单独判断归一化位置需要另做对照。
- 训练只改变所列骨干结构。只对 Y 加噪的阶段，模型输出修正量 $f$，外层沿用 $s=\sqrt{t^2+(1-t)^2}$ 和 $\hat Y=tY_t/s^2+(1-t)f(X,Y_t/s,t)/s$。这是所有组共有的去噪公式，与隐藏层残差分开。

## 复跑与核验

固定 $C=0.021935347467660904$、$\rho=0.03$、AdamW 学习率 0.001。先用 X 去噪预训练 1,500 步，输入 gate 冻结为全 1。再联合预热 3,000 步，X 列 dropout 为 50%。正式训练 6,000 步，关闭 dropout，沿用原 ADMM 阈值和更新频率。只在最终一步评价排名，验证 MSE 不参与选档。

使用数据 seed 7、8、9，每个取 Six-Fold 的 Fold 0 和 1。每次 705 行训练，128 行验证。同一 seed 的两个 Fold 有样本重合，维度按同一份标签增加干扰列。共三个独立数据 seed。硬件为 RTX 5090 D v2，软件为 PyTorch 2.11.0+cu130 和 NumPy 2.3.5。单训练进程。PyTorch 提示过 CUDA 流与梯度累积的性能警告。

[训练与结构自检](<../../../studies/feature_ranking/compare_flow_layerscale.py>)复用[固定 C 训练函数](<../../../studies/feature_ranking/compare_flow_fixed_c_512.py>)。[离线复核](<../../../studies/feature_ranking/report_flow_layerscale.py>)校验数据和划分指纹，复算预热末、终点排名并核对 31 个记录点的分数和阈值。A、B 另按[上轮记录](<20261213-flow-fixed-backbones/paired.csv>)检查原始 JSON 的 SHA-256。需保留上轮本地原始结果，按[运行配置](<../../../.tmp/flow-layerscale-20261213/results/manifest.json>)及[训练日志](<../../../.tmp/flow-layerscale-20261213/run.log>)追溯。使用相同目录时跳过已完成的同配置结果，独立复跑需使用新的输出目录。

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$python='.tmp/all-baselines-20261128/env/Scripts/python.exe'
$root='.tmp/flow-layerscale-20261213/results'
& $python -B -m studies.feature_ranking.compare_flow_layerscale --check
& $python -B -u -X faulthandler -m studies.feature_ranking.compare_flow_layerscale --out $root
& $python -B -X utf8 -m studies.feature_ranking.report_flow_layerscale --root $root --out 'docs/研究记录 Research Record/20261213-flow-layerscale'
```
