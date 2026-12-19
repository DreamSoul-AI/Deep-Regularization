# 前置 Q 的 AdaLN 与 AdaRMSNorm 消融

**前置 Q 采用 AdaRMSNorm 时排名更好。** 换成 AdaLN 后，2048 维 XOR 的 3 次命中全部丢失，1024 维 Ring 少了两次命中。前置位置、时间残差门、输入编码和训练设定一致。

## 终点排名

每格表示六个配对中两列真值同时进入前二的次数。

| 条件 | 前置 Q + AdaRMSNorm | 前置 Q + AdaLN | 新增 / 丢失 |
| --- | ---: | ---: | ---: |
| 1024 Ring | 6/6 | 4/6 | 0 / 2 |
| 1024 XOR | 6/6 | 6/6 | 0 / 0 |
| 2048 Ring | 5/6 | 5/6 | 1 / 1 |
| 2048 XOR | 3/6 | 0/6 | 0 / 3 |

2048 维 Ring 的总数持平，前置 AdaLN 在 seed 9 的 Fold 0 排到第 1、3，Fold 1 排到第 2、1，两个 Fold 的命中互换。2048 维 XOR 的三次原命中分别变成第 10、8，第 1670、694，及第 309、415。1024 维 Ring 漏选均在 seed 9，两个 Fold 分别排到第 1、309 和第 375、1。

![前置 Q 的归一化对照](<20261214-flow-q-pre-adaln/rank-pairs.png>)

[逐 Fold 名次与原始结果](<20261214-flow-q-pre-adaln/paired.csv>) · [汇总表](<20261214-flow-q-pre-adaln/summary.csv>)

## 可继续验证的结构差异

前置 AdaLN 与静态 LayerScale 在 G 上的 2048 维 XOR 为 4/6，前置 AdaLN 与 Q 的直接时间残差门组合为 0/6。CPU 核对两组合并参数的初值和样本前向输出均完全一致，两者的参数差异仅在残差乘数。前置 AdaRMSNorm 与 Q 时间残差门已经是 3/6。只缺前置 AdaRMSNorm 与静态 LayerScale 这一格，可补齐归一化与残差缩放的两因素配对。现有结果覆盖三个数据 seed。

输入侧仍可在选定的前置骨干上对照 8 路直连与 8→4。将基线的逐列投影与首层权重块预先合并，可对齐初始预测和 $A$，随后比较解除秩限制的影响。另一个独立对照是固定前置 Q 结构，把 16 维 Fourier 时间编码换成同输出宽度的时间 MLP，沿用注入位置与固定训练配方。这些候选均待测。

## 实验条件

两组都在 Q 残差分支上先做自适应归一化，再经过 128→128 Linear、SiLU、时间残差门和残差相加。对照只是把其中的无仿射 RMSNorm 换成无仿射 LayerNorm，两个版本使用同一个 epsilon，保留相同的时间缩放、平移以及时间残差门。前向自检核对了初始化参数逐项一致、逐列 8→4 输入一致、初始列范数 $A$ 一致，并检查了换归一化后的梯度。LayerNorm 先减均值，再按标准差缩放。RMSNorm 按均方根缩放。

- 使用 1024、2048 维的 Ring 与 XOR，同一批 seed 7、8、9，每个 seed 用 Fold 0、1。每次 705 行训练、128 行验证。每格 6 个配对、3 个独立数据 seed。
- X 预训练 1500 步，gate 固定为 1。Y 联合预热 3000 步，X 列 dropout 为 50%。进入 ADMM 后关闭 dropout，训 6000 步。学习率 0.001，固定 $C=0.021935347467660904$、$\rho=0.03$。按终点 $A_j|g_j|$ 排名，真值只用于评估。
- 复用 24 份前置 AdaRMSNorm 结果，新增 24 次前置 AdaLN 训练。在 RTX 5090 D v2、PyTorch 2.11.0+cu130、NumPy 2.3.5 下单进程执行。核对全部结果的数据与划分身份，并用原始分数复算终点名次。[上一轮前置 Q 排名](<20261214-flow-q-pre-rms/paired.csv>) · [本机运行日志](<../../../.tmp/flow-q-pre-adaln-20261214/run.log>) · [运行配置](<../../../.tmp/flow-q-pre-adaln-20261214/results/manifest.json>)

## 复跑

在仓库根目录执行，需要上轮前置 Q 的本地存档。[训练与结构自检](<../../../studies/feature_ranking/compare_flow_q_pre_adaln.py>) · [核验与制图](<../../../studies/feature_ranking/report_flow_g_pre_adaln.py>)

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$python='.tmp/all-baselines-20261128/env/Scripts/python.exe'
$root='.tmp/flow-q-pre-adaln-20261214/results'
& $python -B -u -X utf8 -X faulthandler -m studies.feature_ranking.compare_flow_q_pre_adaln --check
& $python -B -u -X utf8 -X faulthandler -m studies.feature_ranking.compare_flow_q_pre_adaln --out $root
& $python -B -X utf8 -m studies.feature_ranking.report_flow_g_pre_adaln --baseline Q-pre-rms --root $root --out 'docs/研究记录 Research Record/20261214-flow-q-pre-adaln'
```
