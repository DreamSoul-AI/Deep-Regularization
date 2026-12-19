# G 用时间残差门替换 LayerScale

**保留 G 和 Q，暂不增加 H3 结构变体**。两列真值同时进入前二的次数如下。每格有 6 次训练。

| 归一化 | 残差缩放 | 512 Ring | 512 XOR | 1024 Ring | 1024 XOR | 合计 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AdaLN | G · LayerScale | 6 | 6 | 6 | 6 | 24/24 |
| AdaLN | R · 直接时间门 | 6 | 6 | 5 | 5 | 22/24 |
| AdaRMSNorm | N · LayerScale | 6 | 6 | 5 | 5 | 22/24 |
| AdaRMSNorm | Q · 直接时间门 | 6 | 6 | 6 | 6 | 24/24 |

在 AdaLN 下把 LayerScale 换成时间门少中 2 次，在 AdaRMSNorm 下则多中 2 次。两种缩放的相对表现随归一化而变。当前三个 seed 支持保留两套组合，尚不足以确定哪套在新数据上更可靠。

[原始 AdaLN 和 H3 风格对照](<20261213-flow-fixed-backbones/summary.csv>)中，无残差 A 同样是 24/24，H3 风格 F 为 16/24。[双层 FFN](<20261213-flow-layerscale/summary.csv>)和 [SwiGLU 相关变体](<20261213-flow-swiglu-layerscale/summary.csv>)均未超过这两套残差组合。后续优先用未参与选型的新数据 seed 对比 A、G、Q，保留相同 C 与预算。

## 漏选发生在哪里

| R 的漏选 | 预热末名次 | 终点名次 | 较弱列最好名次 | 同一划分 G 终点 | Q 终点 |
| --- | --- | --- | --- | --- | --- |
| 1024 Ring，seed 9，Fold 0 | 49、826 | 1、840 | 第 214，步数 2048 | 2、1 | 1、2 |
| 1024 XOR，seed 8，Fold 0 | 137、385 | 124、618 | 第 66，步数 512 | 2、1 | 2、1 |

两次在预热末及 ADMM 的 31 个记录点中都没有同时命中。较弱列最好名次按每个记录点两列中较差的名次取最小值。记录点之间未观测。

![单层 G 的归一化和时间缩放对照](<20261213-flow-g-direct/comparison.png>)

双重缩放指 LayerScale 与时间门相乘。新增 R 的 24 次训练已完成。复核共 168 份结果，原六组的 144 条配对记录和统计值保持不变。[逐 Fold 结果](<20261213-flow-g-direct/paired.csv>) · [各组汇总](<20261213-flow-g-direct/summary.csv>) · [配对差异](<20261213-flow-g-direct/contrasts.csv>)

## 只换残差缩放

每个块仍是单层线性变换、AdaLN、SiLU、残差相加，隐藏宽度为 128。G 和 R 都通过 AdaLN 接收时间。区别在于，G 的每个通道有独立的可学习系数，训练完后对所有时间用同一数值。R 则由时间向量直接算出 128 个系数。变动发生在隐藏层，输入特征的 gate 和最终排序 $A_j|g_j|$ 保持不变。

```mermaid
flowchart LR
  X["隐藏状态 h · 128"] --> L["Linear 128 → 128"] --> N["AdaLN"] --> S["SiLU"] --> M["逐通道乘"] --> A["相加"] --> H["下一层"]
  X --> A
  T["时间编码 e(t) · 16"] --> N
  T --> R["R · Linear 16 → 128"]
  R --> M
  G["G · LayerScale 128"] -. "G 用此项替代 R" .-> M
```

[原始 G](<../../../studies/feature_ranking/compare_flow_layerscale.py>) 的 $s=\alpha$。旧 O 在此基础上叠加时间门，$s(t)=\alpha\odot(1+We(t)+b)$。[本轮 R](<../../../studies/feature_ranking/compare_flow_g_adaln_direct.py>) 直接采用 $s(t)=W'e(t)+b'$，三层合计比 G 多 6,144 个参数。时间投影权重从零开始，偏置从 0.1 开始。两个维度都核对了 G 与 R 的初始输出完全一致。R 与 [Q](<../../../studies/feature_ranking/compare_flow_g_time_only.py>) 共用直接时间门实现，Q 把 AdaLN 换为 AdaRMSNorm。

## 训练和核验

- 同一批数据 seed 7、8、9，每个取 Fold 0、1，训练 705 行，验证 128 行。每个条件有 6 个配对，只有 3 个独立数据 seed。
- 沿用[固定 C 的训练流程](<../../../studies/feature_ranking/compare_flow_fixed_c_512.py>)。X 预训练 1,500 步，输入 gate 固定为 1。Y 联合预热 3,000 步，X 使用 50% feature dropout。ADMM 6,000 步，关闭 dropout。学习率 0.001，$C=0.021935347467660904$，$\rho=0.03$。
- [复核程序](<../../../studies/feature_ranking/report_flow_g_norm.py>)按数据、划分、列置换和原始结果指纹配对。复算预热末和终点的名次，逐点复核分数与阈值，验证时间门在五个时刻的输出。主指标取最后一步两列真值同时排进前二，验证去噪 MSE 只作参考。
- 本地基于 `c81c8278` 工作区，RTX 5090 D v2 单进程。见[运行配置](<../../../.tmp/flow-g-adaln-direct-20261213/results/manifest.json>)、[日志](<../../../.tmp/flow-g-adaln-direct-20261213/run.log>)及[完整训练清单](<20261213-flow-g-direct/coverage.csv>)。日志中出现 PyTorch 梯度累积的 CUDA 流性能警告。

## 复跑

仓库保留逐 Fold 名次、配置摘要和对照图。文内指向 `.tmp/` 的配置、原始结果和日志仅在原实验机可用。

在仓库根目录运行，依赖[上一轮对照](<2026-12-13 G 单层残差的归一化与时间门.md#复跑>)的本地原始结果。相同输出目录会复用已匹配的记录，独立复跑可另设 `$r` 和 `$out`。

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$python='.tmp/all-baselines-20261128/env/Scripts/python.exe'
$r='.tmp/flow-g-adaln-direct-20261213/results'
$out='docs/研究记录 Research Record/20261213-flow-g-direct'
& $python -B -m studies.feature_ranking.compare_flow_g_adaln_direct --check
& $python -B -u -X faulthandler -m studies.feature_ranking.compare_flow_g_adaln_direct --out $r
& $python -B -X utf8 -m studies.feature_ranking.report_flow_g_norm --root .tmp/flow-g-norm-20261213/results --direct-root .tmp/flow-g-time-only-20261213/results --adaln-root $r --out $out
```
