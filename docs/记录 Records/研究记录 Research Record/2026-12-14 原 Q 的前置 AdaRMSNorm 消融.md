# 原 Q 的前置 AdaRMSNorm 消融

**只将 Q 的 AdaRMSNorm 移到 Linear 前面，2048 维 XOR 从 0/6 升至 3/6，Ring 从 4/6 升至 5/6。** 1024 维 Ring 和 XOR 均保持 6/6。三次新增 XOR 命中分布于三个数据 seed。

## 终点排名

命中指两列真值同时进入前二。各行使用同一批 seed 和 Fold。G 的两行引用已经完成的配对。各自切换前置归一化时只改归一化顺序，G 与 Q 之间同时存在归一化类型和残差缩放的差异。

| 模型 | 1024 Ring | 1024 XOR | 2048 Ring | 2048 XOR |
| --- | ---: | ---: | ---: | ---: |
| 原 Q | 6/6 | 6/6 | 4/6 | 0/6 |
| 前置 Q | 6/6 | 6/6 | 5/6 | 3/6 |
| 原 G | 6/6 | 6/6 | 6/6 | 0/6 |
| 前置 G | 4/6 | 6/6 | 6/6 | 4/6 |

前置 Q 在 2048 维 Ring 找回 seed 9、Fold 0。唯一漏选为 seed 9、Fold 1，终点名次 710、1。XOR 找回了 7/1、8/0、9/1，三个也是前置 G 找回的 Fold。7/0 只有前置 G 找回。前置 Q 保留了原 Q 已经命中的全部 Fold。

![原 Q 和前置 Q 的逐 Fold 排名](<20261214-flow-q-pre-rms/rank-pairs.png>)

[逐 Fold 分数间隔、名次及原始记录](<20261214-flow-q-pre-rms/paired.csv>) · [按任务和维度汇总](<20261214-flow-q-pre-rms/summary.csv>)

## 结构及配对条件

```mermaid
flowchart TD
    H["隐藏状态 h · 128 维"] --> N["RMSNorm + 时间调制"]
    T["全局时间 t · 16 维 Fourier 编码"] --> N
    N --> W["Linear 128 → 128"]
    W --> S["SiLU"]
    S --> M["乘以 Q 的时间残差门"]
    T --> M
    M --> A["加回 h"]
    H --> A
```

原 Q 的顺序为 Linear、AdaRMSNorm、SiLU、乘时间残差门、加回输入。前置版只交换头两项的位置。时间残差门仍是从 16 维时间向量直接投影到 128 维，初始输出仍为 0.1。两个模型的参数名、张量形状、初始值、输入投影及列范数 $A$ 逐项核对一致。初始预测随归一化位置改变。G 的前置对照使用 AdaLN 与固定形式的 LayerScale。本轮保持 Q 的 AdaRMSNorm 和时间门，所以 Q 内部的配对只检验归一化的位置。[G 的前置对照](<2026-12-14 原 G 的前置 AdaLN 消融.md>)

- 原版和前置版均为逐列 8→4 的联合输入。数据是 1024、2048 维 Ring 和 XOR，seed 7、8、9 各用 Fold 0、1，每次 705 行训练、128 行验证。每个条件 6 个配对，覆盖 3 个独立数据 seed。
- X 预训练 1500 步且 gate 固定为 1。Y 联合预热 3000 步、X 列 dropout 50%。ADMM 6000 步、dropout 关闭、学习率 0.001，固定 $C=0.021935347467660904$，$\rho=0.03$。以终点 $A_j|g_j|$ 的前二命中评估。
- 沿用 24 份原 Q 存档的逐列分数、数据和切分。记录 24 份新训练的终点排名，独立回算分数排名及日志覆盖。单进程运行，RTX 5090 D v2、PyTorch 2.11.0+cu130、NumPy 2.3.5。[旧基线配对结果](<20261214-flow-gq-depth-time/paired.csv>) · [本机配置](<../../../.tmp/flow-q-pre-rms-20261214/results/manifest.json>) · [本机日志](<../../../.tmp/flow-q-pre-rms-20261214/run.log>)

## 复跑

从仓库根目录执行，需要上轮本地存档。[训练与自检](<../../../studies/feature_ranking/compare_flow_q_pre_rms.py>) · [复核和制图](<../../../studies/feature_ranking/report_flow_g_pre_adaln.py>)

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$python='.tmp/all-baselines-20261128/env/Scripts/python.exe'
$root='.tmp/flow-q-pre-rms-20261214/results'
& $python -B -u -X utf8 -X faulthandler -m studies.feature_ranking.compare_flow_q_pre_rms --check
& $python -B -u -X utf8 -X faulthandler -m studies.feature_ranking.compare_flow_q_pre_rms --out $root
& $python -B -X utf8 -m studies.feature_ranking.report_flow_g_pre_adaln --baseline Q --root $root --out 'docs/研究记录 Research Record/20261214-flow-q-pre-rms'
```
