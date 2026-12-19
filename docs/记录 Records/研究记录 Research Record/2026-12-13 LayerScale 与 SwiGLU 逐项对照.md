# LayerScale 与 SwiGLU 逐项对照

**保留 G 的单层 AdaLN 残差和 LayerScale。** 在 G 的基础上加 SwiGLU，XOR 维持全中，Ring 在两个维度各漏选一次。双层 FFN 加上 SwiGLU、时间残差门和 RMSNorm 后，合计与双层起点 I 相同，都是 22/24。在本次固定 C 下，新增结构都没有超过 G 或原始 AdaLN。

| 结构 | 512 Ring | 512 XOR | 1024 Ring | 1024 XOR | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 原 AdaLN | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |
| G 单层残差加 LayerScale | 6/6 | 6/6 | 6/6 | 6/6 | 24/24 |
| J 给 G 加 SwiGLU | 5/6 | 6/6 | 5/6 | 6/6 | 22/24 |
| I 双层 FFN 残差加 LayerScale | 6/6 | 6/6 | 4/6 | 6/6 | 22/24 |
| K 给 I 加 SwiGLU | 5/6 | 6/6 | 3/6 | 5/6 | 19/24 |
| L 给 K 加时间残差门 | 6/6 | 6/6 | 3/6 | 5/6 | 20/24 |
| M 将 L 改为 RMSNorm | 6/6 | 6/6 | 5/6 | 5/6 | 22/24 |
| F 旧 H3 风格 | 2/6 | 6/6 | 2/6 | 6/6 | 16/24 |

每格为两列真值同时排进前二的次数。J、K、L、M 新跑 96 次，A、G、I、F 复用同条件的 96 份结果。结构之间未单独调参。下图右侧为固定噪声的验证去噪误差，左侧排名为主要指标。

![两种维度上的排名和去噪误差](<20261213-flow-swiglu-layerscale/comparison.png>)

**512 维的两次新增漏选都在 Ring 的 seed 9、Fold 1。** 原 G 和 I 在 31 个观测点都命中，J 和 K 在终点分别排到 (386, 1)、(141, 1)。K 在预热末已经排对，进入正式训练后又掉出。L 和 M 最终都回到 (2, 1)。在 512 维 XOR 上所有结构都是 6/6。

这批数据只有三个独立 seed。两种维度的 J 都漏在 seed 9，对应的 Fold 不同。建议下一轮用未参与对照的 seed 检验 G、J 与 A，先确认 Ring 差距能否重现。暂不变更默认骨干。

## 1024 维的配对结果

| 对照 | Ring 找回 / 新增漏选 | XOR 找回 / 新增漏选 | 变化 |
| --- | ---: | ---: | --- |
| G → J | 0 / 1 | 0 / 0 | 单层引入值分支，Ring 少一次 |
| I → K | 0 / 1 | 0 / 1 | 双层引入值分支，两个任务各少一次 |
| K → L | 0 / 0 | 1 / 1 | 时间残差门改变了 XOR 漏选的 Fold |
| L → M | 2 / 0 | 0 / 0 | RMSNorm 挽回了 Ring 的两次失败 |

“找回”指前一组漏选、后一组两列同时进入前二。“新增漏选”指相反方向。同一组配对固定了数据、预热和训练随机数，比较对象包含新增参数及相应的优化过程。

**单层 J 的漏选集中在一次 Ring 训练。** seed 9、Fold 0 上，G 的两列最终排第 2 和第 1，J 排第 1 和第 568。J 的第二列在预热末排第 623，正式训练的所有记录点都未见两列同时命中。终点第二列的 gate 绝对值约 0.0071，列范数约 1.305，相乘得到 0.0092，明显低于最强干扰列的 0.3558。相同条件下 G 第二列的分数是 6.264，最强干扰列为 0.380。这里能定位到分数差距，无法单凭轨迹断定梯度消失。

![单层加 SwiGLU 前后六组 Ring 真值排名](<20261213-flow-swiglu-layerscale/ring1024.png>)

**双层时间门的结果需要分开看。** XOR 上 K 和 L 都是 5/6，L 挽回 seed 9 的 Fold 1，却丢掉了 Fold 0。Ring 上两个模型都只有 3/6。L 在六次训练中各自都曾命中，任一共同观测点最多只有 5/6。改用 RMSNorm 的 M 在终点找回 seed 8 的 Fold 1 和 seed 9 的 Fold 1。这个结果只适用于已有时间残差门的双层结构。

[逐 Fold 的原始列排名](<20261213-flow-swiglu-layerscale/paired.csv>) · [分组汇总](<20261213-flow-swiglu-layerscale/summary.csv>) · [1024 维 Ring 的 gate、列范数和名次](<20261213-flow-swiglu-layerscale/ring1024.csv>)

## 结构怎么改

[上一轮 G、I](<2026-12-13 固定 C 的 LayerScale 与双层 FFN.md#模型结构>)都有三个残差块。每块各有一个初始化为 0.1 的可学习向量 $\alpha\in\mathbb R^{128}$，逐通道缩放残差。J、K、L、M 都保留这一设置。下图的两条路线分别从 G 和 I 出发。

```mermaid
flowchart LR
    G["G 单层残差<br/>LayerScale"] -->|"增加 128 维值分支"| J["J 单层 SwiGLU"]
    I["I 双层 FFN 残差<br/>LayerScale"] -->|"增加 256 维值分支"| K["K 双层 SwiGLU"]
    K -->|"乘随 t 变化的 128 维残差门"| L["L 加时间门"]
    L -->|"LayerNorm 换成 RMSNorm"| M["M 自适应 RMSNorm"]
```

设 $N_t$ 为归一化后再按时间缩放和平移，$\phi$ 为 SiLU。下式省略线性层偏置。

- **G → J**。原 G 的残差是 $\phi(N_t(Wh))$。J 在旁边增加一个从 128 到 128 的线性分支，与原激活相乘。输出为 $h+\alpha\odot[(Vh)\odot\phi(N_t(Wh))]$。保留了原来的归一化位置。这是与上一轮 C 组一致的带条件调制的 SwiGLU 变体，增加 49,152 个参数。
- **I → K**。保留前置 AdaLN 和 128→256→128 的结构。令 $u=N_t(h)$，残差为 $f=W_2[(Vu)\odot\phi(W_1u)]$，输出为 $h+\alpha\odot f$。值分支从 128 到 256，增加 98,304 个参数。J 和 K 的变化都包含额外容量的影响。
- **K → L**。借用 H3 的时间残差门。在残差相加前再乘 $r(t)=1+W_r e(t)+b_r$，其中 $e(t)$ 沿用原有的 16 维正余弦编码。权重与偏置初始化为零，初始门恒为 1，让 K 与 L 从相同输出开始。每个块独立学习，三个块共增加 6,528 个参数。该门调制隐藏通道，输入特征 gate 仍按原方案训练。
- **L → M**。只把三个块中的 LayerNorm 换成 RMSNorm，保留时间产生的缩放与平移，均无额外仿射参数，$\epsilon$ 不变。
- **F** 为[原有 H3 风格组合](<../../../studies/feature_ranking/compare_flow_h3.py>)，使用两块、344 维前馈分支、标量时间 MLP、动态门和自适应输出头。M 仍为三块、256 维前馈分支和原输出头。F 仅作整体参照，无法单独归因某个组件。

## 固定条件与核验

只评价特征排名。每个任务和维度用三个数据 seed 7、8、9，各取 Six-Fold 的 Fold 0、1。每次 705 行训练、128 行验证，两个 Fold 有训练样本重叠。1024 维在相同的 512 维数据上增加独立干扰列，按任务、维度、seed、Fold、数据指纹和划分指纹配对。24 次是四种条件的合计，独立数据 seed 只有三个。

1. 逐列用原值和七个高斯响应，独立投影 8→4。X 去噪预训练 1,500 步，输入 gate 冻结为全 1。随后只对 Y 加噪，X 作条件，Y 始终保留。联合预热 3,000 步，同一批样本按列共享 50% feature dropout。正式训练关闭 dropout，沿用原 [ADMM 训练](<../../../studies/feature_ranking/compare_flow_fixed_c_512.py>) 6,000 步，AdamW 学习率 0.001，固定 $C=0.021935347467660904$，$\rho=0.03$。
2. 各组按第 6,000 步的 $A_j\lvert g_j\rvert$ 排名。每个原始 X 列只得到一个分数，验证去噪 MSE 只辅助解读。训练中的软阈值不参与最终读分。持续命中起点按预热末及正式训练共 31 个记录点事后统计，未用于选模型或早停。
3. [训练自检](<../../../studies/feature_ranking/compare_flow_swiglu_layerscale.py>)将值分支临时替换成全 1，确认 J 和 K 的块输出分别与 G 和 I 相等。K、L 初始输出逐项相等，K、L、M 新增值分支权重相同，检查输入 gate、LayerScale、值分支和时间门梯度。自检用模型不参加训练。
4. [离线核验](<../../../studies/feature_ranking/report_flow_swiglu_layerscale.py>)读取[旧 A、F](<20261213-flow-fixed-backbones/paired.csv>)和[旧 G、I](<20261213-flow-layerscale/paired.csv>)记录并验证 SHA-256。重新按列置换恢复预热末和终点名次，验证观测点得分与阈值，检查 LayerScale 参数形状和有限性。

## 复跑

在仓库根目录使用原本地环境，需留有上两轮的原始 JSON。RTX 5090 D v2、PyTorch 2.11.0+cu130、NumPy 2.3.5，单进程。训练使用本地工作区代码，基线提交 `c81c8278`，实际文件指纹见[运行配置](<../../../.tmp/flow-swiglu-layerscale-20261213/results/manifest.json>)及其引用的[上轮配置](<../../../.tmp/flow-layerscale-20261213/results/manifest.json>)。[训练日志](<../../../.tmp/flow-swiglu-layerscale-20261213/run.log>)记录了 PyTorch 梯度累积与 CUDA 流不一致的警告。相同目录会跳过已完成的同配置结果，独立重跑请换新的输出目录。

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$python='.tmp/all-baselines-20261128/env/Scripts/python.exe'
$root='.tmp/flow-swiglu-layerscale-20261213/results'
& $python -B -m studies.feature_ranking.compare_flow_swiglu_layerscale --check
& $python -B -u -X faulthandler -m studies.feature_ranking.compare_flow_swiglu_layerscale --out $root
& $python -B -X utf8 -m studies.feature_ranking.report_flow_swiglu_layerscale --root $root --out 'docs/研究记录 Research Record/20261213-flow-swiglu-layerscale'
```
