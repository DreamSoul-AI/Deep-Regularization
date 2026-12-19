# 前置 G 的第二层 LayerNorm 消融

**保留单个前置 AdaLN。** 在同一分支的 Linear 和 SiLU 之间加 LayerNorm 后，1024 维 Ring 多中一个 Fold，1024 维 XOR 少中一个。2048 维 Ring 和 XOR 分别少中两个和四个。

| 条件 | 前置 G | 加第二个 LayerNorm |
| --- | ---: | ---: |
| 1024 Ring | 4/6 | 5/6 |
| 1024 XOR | 6/6 | 5/6 |
| 2048 Ring | 6/6 | 4/6 |
| 2048 XOR | 4/6 | 0/6 |

1024 Ring 救回 seed 8、Fold 0，终点名次从 1、359 变为 1、2。1024 XOR 在 seed 7、Fold 0 从 1、2 变为 28、10。2048 Ring 的两个漏选都在 seed 9，终点均有一列排第 1，另一列排第 601 或第 472。2048 XOR 两组在预热末都是 0/6。进入 ADMM 后，原组四个 Fold 曾双命中，且终点都保住，双 norm 组六个 Fold 在 30 个 ADMM 观测点中均无双命中。两组从预热开始就用各自结构。这组对照衡量的是加第二次归一化的整体效果。

![第二层 LayerNorm 的配对排名](<20261214-flow-g-double-norm/rank-pairs.png>)

[逐 Fold 配对与原始文件校验值](<20261214-flow-g-double-norm/paired.csv>) · [汇总](<20261214-flow-g-double-norm/summary.csv>) · [本地运行日志](<../../../.tmp/flow-g-double-norm-20261214/run.log>)

## X、Y 和时间从哪里进

Y 预热和 ADMM 阶段，模型接收干净的 X 和沿噪声到目标路径构造的带噪标签 $Y_t=(1-t)\epsilon+tY$，预测干净的 Y。送入高斯基前，$Y_t$ 先除以 $\sqrt{t^2+(1-t)^2}$。每个 X 标量和归一化后的 Y 标量都使用同一组七个高斯响应，加原值成八路。每列有自己的 $8\to4$ 投影权重，$d$ 个 X 块与一个 Y 块并排拼接。Y 的块贯穿 Y 预热和 ADMM，只有 X 预训练阶段该块置零。输入 gate、列 dropout 和特征排名只作用于 X。

~~~mermaid
flowchart TD
    X["干净 X：d 列"] --> XE["每列：原值 + 7 路高斯响应"]
    XE --> XG["每列乘同一个 gate"]
    XG --> XP["每列独立投影 8→4"]
    Y["带噪 Yₜ：1 列，先归一化"] --> YE["原值 + 同样的 7 路高斯响应"]
    YE --> YP["Y 独立投影 8→4"]
    XP --> J["并排拼接：B × 4(d+1)"]
    YP --> J
    J --> H["Linear + SiLU：128 维"]
    T["标量 t"] --> F["固定 Fourier：16 维"]
    H --> R["前置 AdaLN 残差块 × 3"]
    F --> R
    R --> O["标量校正量，与 Yₜ、t 合成干净 Y 预测"]
~~~

d 为 1024 时首层接 4100 维，d 为 2048 时接 8196 维。时间编码从侧路进入三个块，分别产生该块的 AdaLN 缩放和平移。较早的逐列 32→4 版本曾给 X 乘四路局部时间基。前置 G 的八路空间编码与全局时间分开。[联合输入源码](<../../../studies/feature_ranking/compare_flow_adaln.py#L74>) · [残差骨干源码](<../../../studies/feature_ranking/compare_flow_layerscale.py#L34>)

前置 G 曾做过同位置、同 16 维输出的时间 MLP 消融。1024 的 Ring、XOR 分别保持 4/6、6/6，2048 的 Ring 从 6/6 降到 4/6，XOR 从 4/6 降到 2/6。四组是同数据和 Fold 的配对结果。这里固定 Fourier。[时间编码配对](<2026-12-14 前置 G 的输入压缩与时间编码消融.md#输入和时间消融>)

## 第二个归一化放在哪里

原前置 G 的每个残差分支为 AdaLN → Linear → SiLU → LayerScale，再加回输入。新增组在 Linear 和 SiLU 间插入一个宽度 128 的普通 LayerNorm，无 affine 参数。只有前置 AdaLN 接收时间调制。三块都做同样的单点变更。两组在 1024、2048 维分别有 687,457 和 1,311,073 个参数。权重初值、入口张量和初始列范数 A 逐项相同，第二次归一化会直接改变初始前向。

H3 和 DiT 的两个前置归一化分别用于注意力分支和 FFN 分支。这里是在同一个前馈残差分支中放两次归一化。[DiT 的 DiTBlock 实现](https://github.com/facebookresearch/DiT/blob/main/models.py) · [Diffusers 的 MiniMax H3 实现](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_minimax_h3.py)

## 复跑

固定三个数据 seed 7、8、9，各取 Fold 0 和 Fold 1。每个 Fold 用 705 个训练样本、128 个验证样本，按原数据及样本划分哈希配对。训练为 1500 步 X 预训练、3000 步 Y 联合预热和 6000 步 ADMM，恒定学习率 0.001，$C=0.021935347467660904$，$\rho=0.03$。Y 预热 X 列 dropout 为 50%，ADMM 阶段为 0。以终点连续分数 $A_j|g_j|$ 排序，统计两列真值同时进入前二的次数。

在 RTX 5090 D v2、PyTorch 2.11.0+cu130 上完成 24 次新增训练，复用 24 份前置 G 对照。逐列分数复算了预热末和终点的名次，也核对了观测点的阈值和 Z。PyTorch 报过一次 CUDA 梯度流同步警告，训练进程退出码为 0，24 次均达到第 6000 步。

~~~powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -B -X utf8 -X faulthandler -m studies.feature_ranking.compare_flow_g_pre_double_norm --check
python -B -u -X utf8 -X faulthandler -m studies.feature_ranking.compare_flow_g_pre_double_norm --out .tmp/flow-g-double-norm-20261214/results
python -B -X utf8 -m studies.feature_ranking.report_flow_g_pre_double_norm --root .tmp/flow-g-double-norm-20261214/results --out "docs/研究记录 Research Record/20261214-flow-g-double-norm"
~~~

[训练入口](<../../../studies/feature_ranking/compare_flow_g_pre_double_norm.py>) · [排名复算和绘图](<../../../studies/feature_ranking/report_flow_g_pre_double_norm.py>)
