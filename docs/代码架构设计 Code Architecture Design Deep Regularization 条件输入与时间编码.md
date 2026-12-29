# Deep Regularization 条件输入与时间编码

## 当前实验结构图

### 2048 维当前配对基线

12 月 15 日阈值对照采用前置 AdaLN 与静态 LayerScale 的条件 Flow Matching。当前共同对照的 Top‑2 为 Ring 6/6、XOR 4/6，每个任务用 seed 7、8、9 各两个 Fold。[2048 维配对结果](<记录 Records/研究记录 Research Record/2026-12-14 原 G 的前置 AdaLN 消融.md>)

~~~mermaid
flowchart TD
    X["干净 X · 2048 列"] --> X8["每列 7 个固定高斯响应 + 原值 · 8 路"]
    X8 --> G["每个原始 X 列一个 gate · 同乘这一列的 8 路"]
    G --> XP["逐列独立 Linear 8 → 4 · 展平为 8192 维"]
    Y["带噪 Y_t / s(t) · 1 列"] --> YP["同一高斯基底 · 独立 Linear 8 → 4"]
    XP --> C["拼接 · 8196 维"]
    YP --> C
    C --> H["Linear 8196 → 128 → SiLU"]
    T["时间 t"] --> E["固定 Fourier · 16 维"]
    E --> R["3 个独立残差块 · 前置 AdaLN → Linear 128 → 128 → SiLU → LayerScale → 相加"]
    H --> R
    R --> O["Linear 128 → 1 · 校正量 c"]
    O --> D["结合 Y_t 和 t 得到干净标签估计"]
~~~

带噪 Y 和时间均绕过 X gate。每个残差块从同一个 16 维时间表示生成自己独立的 128 维缩放和偏置。LayerScale 是每块独立的 128 维可学习向量，随训练更新，前向时各时间点共用。代码传给骨干的打包张量是 8212 维，骨干先拆出末尾 16 维时间向量，首层 Linear 实收 8196 维。实际实例化得到首层权重形状 \(128\times8196\)，三个残差块各只有一层 \(128\to128\) Linear。[输入投影与列范数](<../studies/feature_ranking/compare_flow_adaln.py#L59>) · [前置残差块](<../studies/feature_ranking/compare_flow_g_pre_adaln.py#L17>) · [首层和时间拆分](<../studies/feature_ranking/compare_flow_layerscale.py#L33>)

输出公式为
\[
s(t)=\sqrt{t^2+(1-t)^2},\qquad
\widehat Y=\frac{t}{s(t)^2}Y_t+\frac{1-t}{s(t)}c_\theta\!\left(X,\frac{Y_t}{s(t)},t\right).
\]

X 到首层的贡献为 \(h_X=\sum_j g_j B_j\phi(x_j)\)，其中 \(B_j=W_jP_j^\top\in\mathbb{R}^{128\times8}\)。因此原方案用 \(A_j=\|B_j\|_F\) 算训练阈值，评估按 \(A_j|g_j|\) 排名。逐列投影本身没有跨特征交互。拼接后的 Linear 将各列贡献相加，首层 SiLU 和后续块才有机会产生交互。[输出实现](<../studies/feature_ranking/compare_grouped_flow.py#L73>) · [ADMM 阈值和 gate 轨迹](<记录 Records/研究记录 Research Record/2026-12-15 2048维 XOR 阈值尺度与列间比例.md>)

### 二次残差与冻结投影对照

**优先验证低秩二次残差。** 把一条小分支接在现有 \(h_X\) 上，与原 stem 汇合后再过 SiLU。设 \(q=Vh_X\) 只有 8 路，在原线性输出上加 \(U(q\odot q)\)。将 \(U\) 初始化为零，起点预测、gate 和 \(A_j\) 完全对齐。\(V\) 随机初始化。若 \(a_{\ell j}=v_\ell^\top B_j\phi(x_j)\)，则每路平方含 \(2\sum_{i<j}g_ig_j a_{\ell i}a_{\ell j}\)，因此可以学习跨列乘积，同时避免枚举 2048 列的所有列对。对某列令 \(g_j=0\)，它从原 stem 和新增分支同时消失。新增分支复用原 \(B_j\)，\(A_j\) 仍是 stem 权重块尺度，并只用作原规则的阈值和排名。

**用冻结逐列投影排查入口漂移。** 从同一 Y 预热末状态出发，ADMM 阶段固定各 \(P_j\)，允许 \(W_j\) 和 gate 更新。此时 \(A_j=\|W_jP_j^\top\|_F\) 仍实时变化。该对照收紧 8→4 子空间的训练自由度，可以检查投影在 ADMM 阶段继续变化是否影响真值 gate 的恢复。

同样的 1024、2048 维 XOR 和 Ring Fold 已跑完两项独立消融。二次残差只在 ADMM 启动时接入，在 1024 Ring 从 4/6 到 5/6、1024 XOR 保持 6/6；2048 Ring 保持 6/6、2048 XOR 从 4/6 降到 2/6。ADMM 阶段冻结 X 的 \(P_j\) 在四项均下降。2048 维继续采用原前置 AdaLN 作优先对照，1024 维可保留二次支路作候选。[实际结果和机制诊断](<记录 Records/研究记录 Research Record/2026-12-15 1024与2048维入口二次残差和冻结投影.md>)

### G 和 Q 的深度与时间编码

2026 年 12 月 14 日。每个输入特征只用一个 gate。X 的每一列和带噪标签分别用七个高斯响应和原值组成八路表示，经过各列独立的 8→4 投影后拼接。带噪标签绕过 feature dropout 和输入 gate。首层在 512、1024、2048 维下分别接收 2052、4100、8196 个值。时间向量单独送到三个残差块。

```mermaid
flowchart LR
    X["X · d 列"] --> B["每列 8 路"] --> G["各列 gate"] --> P["每列投到 4 维"]
    Y["归一化的带噪 Y"] --> YP["8 路 → 4 维"]
    P --> J["拼接 4 × (d+1)"]
    YP --> J
    J --> H["Linear + SiLU → 128"]
    T["t"] --> E["原版用 Fourier<br/>Time 组用 1→128→16 MLP"]
    H --> L["Linear 128→128"]
    L --> N["G 用 AdaLN<br/>Q 用 AdaRMSNorm"]
    E --> N
    N --> S["SiLU"]
    S --> F["FFN 组再做 Linear 128→128<br/>其余直接通过"]
    F --> M["G 乘 LayerScale<br/>Q 乘时间门"]
    E -. "仅 Q" .-> M
    H --> A["相加"]
    M --> A
    A --> O["同结构共 3 块 → Y 预测头"]
```

图中展开第一个残差块，每块有独立的参数。原版与 FFN 组均用同一个固定的 16 维正余弦编码规则。Time 组从标量时间经过 Linear、SiLU 和 Linear，也输出 16 维。Q 的调制和时间门共用这份时间向量。FFN 组在激活后增加线性层，保持归一化位置和 128 维宽度。与早期使用前置归一化、扩张至 256 维的 I 组分开比较。

X 预训练期间将标签的四个位置固定为零，输入 gate 固定为全 1，换上预测 X 的临时头。之后恢复 Y 预测头，联合预热时仅对 X 按列做 50% dropout。进入 ADMM 后关闭 dropout，最终按每列 $A_j|g_j|$ 排名。[实现](<../studies/feature_ranking/compare_flow_gq_depth_time.py>)沿用[固定 C 训练流程](<../studies/feature_ranking/compare_flow_fixed_c_512.py>)。

### H3 风格的前馈残差对照

[单层 G 的直接时间门 R](<记录 Records/研究记录 Research Record/2026-12-13 G 用时间残差门替换 LayerScale.md#只换残差缩放>)保留 AdaLN，将每个残差块独立的 128 维 LayerScale 换成时间编码的线性投影。R 与 Q 只差归一化方式，输入 gate 和排名读出一致。

[在 G 上单独改变归一化和时间残差门](<记录 Records/研究记录 Research Record/2026-12-13 G 单层残差的归一化与时间门.md#结构和对照>)保持单层 SiLU 残差和逐通道 LayerScale，交叉比较 AdaLN、AdaRMSNorm 和额外的时间门。四组均保留时间生成的平移、缩放。另用 Q 将 P 的 LayerScale 和时间门合为直接输出的 128 维时间门。P 与 H3 主干共有自适应 RMSNorm 和时间残差门，仍保留本项目 G 的主分支。

[LayerScale 与 SwiGLU 对照](<记录 Records/研究记录 Research Record/2026-12-13 LayerScale 与 SwiGLU 逐项对照.md#结构怎么改>)在单层和双层残差中分别增加线性值分支。双层结构再加入以 1 为初值的时间残差门，最后替换为 RMSNorm。输入 gate、静态 LayerScale 和时间残差门分别作用于输入列、隐藏通道和随时间变化的残差。

[逐通道 LayerScale 与 FFN](<记录 Records/研究记录 Research Record/2026-12-13 固定 C 的 LayerScale 与双层 FFN.md#模型结构>)保留原联合输入与时间编码。每个残差块在相加前可乘独立的 128 维缩放向量，初值 0.1。单层分支沿用线性层后接 AdaLN 和 SiLU，双层分支改为前置 AdaLN 与 128→256→128 的 FFN。缩放只作用于隐藏通道，不影响排名公式。

[固定 C 骨干消融](<记录 Records/研究记录 Research Record/2026-12-13 512与1024维固定 C 骨干消融.md#结构和训练>)以联合 AdaLN 为参照。512 和 1024 维用相同的逐列投影，分开检验恒等残差、SwiGLU、RMSNorm 和标量时间 MLP，再与完整的 H3 风格前馈骨干比较。这些是独立实验变体，未更换默认骨干。

在[正式训练列 dropout 对照](<记录 Records/研究记录 Research Record/2026-12-13 1024维 H3 正式训练列 dropout.md>)中，Y 联合预热始终随机遮掉约一半 X 列。进入 ADMM 后，原组用完整输入，新增组每步为每个 X 列独立抽一个掩码，同一批样本共享。前向用 0 或两倍的原 gate，使该列四个通道同步变化。带噪 Y 和时间始终可见。ADMM 更新及最终排名都用原 gate。

[两种时间输入的结果与复跑](<记录 Records/研究记录 Research Record/2026-12-13 1024维 H3 时间条件与门控残差.md>)。两组 XOR 均为 6/6，Ring 正余弦组 2/6、标量组 3/6，保留为实验对照。

在 4100 维联合输入上比较两种时间编码。沿用下文的逐列输入和评分，首层只做线性投影，时间由独立网络送到两个前馈残差块和输出头。这个对照只借用 H3 的条件调制与前馈残差设计，没有引入多模态注意力或预训练权重。

以下 H3 与 AdaLN 图示、维数核验保留 2026 年 12 月 13 日原始产物，按各自任务目录引用；它们说明当时的对照，当前实现继续从对应源码入口查阅。

![两种时间输入和 H3 风格门控残差](<研究记录 Research Record/20261213-flow-h3-1024/model.png>)

~~~mermaid
flowchart TD
    X["干净 X · 1024 列，各有独立 gate"] --> P["每列 8 → 4，按列展平为 4100 维"]
    Y["带噪标签 Y_t / s(t) · 1 列，始终保留"] --> P
    P --> H["首层 Linear · 128"]
    T["时间 t"] --> E["主组 32 维正余弦，或直接用 1 维 t"]
    E --> M["共享 MLP · 128 → 64"]
    M --> C["SiLU"]
    C --> A1["第一块偏移、缩放、残差门"]
    C --> A2["第二块偏移、缩放、残差门"]
    C --> A3["输出层偏移、缩放"]
    H --> B1["第一块 · 自适应 RMSNorm → SwiGLU → 乘残差门"]
    A1 --> B1
    H --> R1["相加"]
    B1 --> R1
    R1 --> B2["第二块 · 自适应 RMSNorm → SwiGLU → 乘残差门"]
    A2 --> B2
    R1 --> R2["相加"]
    B2 --> R2
    R2 --> OUT["自适应 RMSNorm → 线性校正量 h"]
    A3 --> OUT
    OUT --> YH["结合 Y_t 和 t 预测干净 Y"]
~~~

对每个样本，主组把 $t\in[0,1]$ 乘以 $10000^{-k/16}$，$k=0,\ldots,15$，依次取余弦和正弦共 32 维，不额外乘 $2\pi$ 或 1000。对照组直接使用 $t$。两组的共享时间网络均使用两层线性映射，中间为 SiLU。各块从共享时间表示生成独立的 $b_\ell,a_\ell,r_\ell$，每个向量长 128。前馈层的内部宽度为 344。

$$
u_\ell=(1+a_\ell)\odot\operatorname{RMSNorm}(h_\ell)+b_\ell,\qquad
h_{\ell+1}=h_\ell+r_\ell\odot\operatorname{SwiGLU\!-\!FFN}_\ell(u_\ell).
$$

$r_\ell$ 是随样本和时间变化的残差系数，不进入 ADMM。原始特征选择仍由 1024 个共享于所有样本的 $g_j$ 和首层组合范数决定。输出端单独做一次按时间缩放、平移的 RMSNorm，再接当前训练阶段的预测头。X 预训练与 Y 阶段都采用这个骨干。

[对照实现](<../studies/feature_ranking/compare_flow_h3.py>) · [前向维数核验](<研究记录 Research Record/20261213-flow-h3-1024/shape-check.json>) · [H3 残差块参考](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_minimax_h3.py#L302-L334) · [H3 时间网络参考](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_minimax_h3.py#L509-L513)

### 上一轮联合输入与 AdaLN

[五组配对结果与复跑](<记录 Records/研究记录 Research Record/2026-12-13 1024维中间层时间调制与联合输入.md>)。原 MLP 与普通 LayerNorm 在 Ring 和 XOR 均为 5/6，下图的联合输入对照分别为 5/6、4/6。

2026 年 12 月 13 日。下图展示 **4100 维联合输入对照**，不改变原模型默认值。1024 列 X 与带噪标签共 1025 列，每列有独立的投影矩阵，按顺序展平后才发生跨列混合。每个样本只有一个 $t$，对应的时间编码旁路送进隐藏层。

![联合输入和中间层时间条件](<研究记录 Research Record/20261213-flow-adaln-1024/model.png>)

~~~mermaid
flowchart TD
    X["干净 X · B × 1024"] --> J["按列拼接 · B × 1025"]
    Y["Y 和噪声"] --> N["带噪 Y_t"]
    T["每个样本的 t"] --> N
    N --> S["Y_t / s(t)"]
    S --> J
    J --> F["逐列 7 个高斯响应和原值 · B × 1025 × 8"]
    F --> G["只给 X 乘 gate · Y 预热时对 X 做整列 dropout"]
    G --> P["1025 组独立投影 8 → 4，展平为 B × 4100"]
    P --> H["首层 Linear → SiLU · 128"]
    H --> D["第 2 至 4 层各为 Linear → AdaLN → SiLU · 128"]
    T --> E["全局 Fourier · B × 16"]
    E --> A["每层各自生成缩放和偏移 · B × 256"]
    A --> D
    D --> O["线性输出校正量 h"]
    N --> R["输出头按 t 组合，预测干净 Y"]
    T --> R
    O --> R
~~~

| 配方 | X 展平 | 带噪标签 | 首层显式时间编码 | 首层输入 | 第 2 至 4 层 |
| --- | ---: | ---: | ---: | ---: | --- |
| 原 MLP | 4096 | 32 | 16 | 4144 | 无归一化 |
| 普通 LayerNorm | 4096 | 32 | 16 | 4144 | LayerNorm |
| 入口和中间层均用时间 | 4096 | 32 | 16 | 4144 | AdaLN |
| 只在中间层注入 | 4096 | 32 | 0 | 4128 | AdaLN |
| 联合输入，只在中间层注入 | 4096 | 4 | 0 | 4100 | AdaLN |

最后两组里，代码把 16 维时间编码放在传给骨干的张量尾部，骨干先拆出它，再将其余部分送入首层。所有组都保留加噪、缩放和输出头对时间的依赖。联合输入使用与 X 相同的空间基和独立的标签投影。X 预训练把标签对应的 **投影输出** 全部置零，避免零值上的高斯响应产生虚假标签输入。[实现](<../studies/feature_ranking/compare_flow_adaln.py>) · [首层实测维数](<研究记录 Research Record/20261213-flow-adaln-1024/shape-check.json>)

## 参照模型 · 4144 维入口

[时间后置配对结果](<记录 Records/研究记录 Research Record/2026-12-13 1024维逐列四路投影时间后置.md>) · [逐 Fold 选档复核](<记录 Records/研究记录 Research Record/20261213-flow-gaussian-project4-global-time-1024/selection-audit.md>)

**时间后置指把时间编码拼在 MLP 入口**。对同一列固定 $x_j$ 和 gate，改变 $t$ 不会改变该列的四个投影值。以前先把 8 个值乘 4 个时间系数得到 32 路再压到 4 路，现在直接从 8 路压到 4 路。带噪标签仍保留独立的 32 维输入。

~~~mermaid
flowchart TD
    X["干净 X · B × 1024"] --> F["每列 7 个高斯响应和原值 · B × 1024 × 8"]
    F --> G["每列共用一个 gate · Y 预热时另加 50% 整列 dropout"]
    G --> P["每列独立投影 8 → 4 · 展平为 B × 4096"]
    Y["Y 和噪声"] --> N["带噪标签 Y_t"]
    T["每个样本的 t"] --> N
    N --> YP["除以 s(t) 后线性投影 · B × 32"]
    T --> E["全局 Fourier · B × 16"]
    P --> C["拼接 · B × 4144"]
    YP --> C
    E --> C
    C --> H["首层 Linear → SiLU · 128"]
    H --> D["第 2 至 4 层各为 Linear → SiLU · 128"]
    D --> O["线性输出校正量 h"]
    N --> R["输出头按 t 组合，预测干净 Y"]
    T --> R
    O --> R
~~~

- **X 路径**　每列有独立矩阵 $P_j\in\mathbb R^{8\times4}$。输入是行向量 $g_j\phi(x_j)P_j$，所有列按原顺序拼成 4096 维。$t=0.5$ 只用于把先混时间版的初始权重转换成新投影的初值，训练时仍采样不同的 $t$。[空间基与 gate](<../studies/feature_ranking/compare_flow_local_time.py>) · [逐列投影与时间后置](<../studies/feature_ranking/compare_gaussian_flow_projected_time.py>)
- **时间与标签**　每个样本编码一次 $e(t)$，8 个频率各取一对正余弦。$Y_t=tY+(1-t)\epsilon$，$s(t)=\sqrt{t^2+(1-t)^2}$。MLP 接收 $Y_t/s(t)$ 的 32 维投影，输出头使用 $\widehat Y=tY_t/s(t)^2+(1-t)h/s(t)$。X 预训练改用带噪 X，Y 的 32 个位置置零，gate 固定为 1。[时间编码](<../studies/feature_ranking/admm_lr_flow_core.py>) · [MLP、输出头与预热](<../studies/feature_ranking/compare_grouped_flow.py>)
- **排名**　首层对应列的块为 $W_j\in\mathbb R^{128\times4}$，每列只取一个分数 $|g_j|\lVert W_jP_j^\top\rVert_F$。时间与 Y 不进排名。[组合范数实现](<../studies/feature_ranking/compare_gaussian_flow_column_projection.py>)

## 中间层时间调制

AdaLN 组在第 2、3、4 层各自用一组线性映射把 $e(t)$ 从 16 维变成 256 维，拆成两个 128 维向量。令 $z_\ell=W_\ell h_{\ell-1}+b_\ell$，沿每条样本的 128 个隐藏通道做 LayerNorm，不跨原始特征或样本归一化。

$$
h_\ell=\operatorname{SiLU}\left((1+\gamma_\ell(t))\odot\operatorname{LN}(z_\ell)+\beta_\ell(t)\right).
$$

用前三组区分归一化和时间调制的作用。AdaLN 使用无内置仿射的 LayerNorm，把调制层权重和偏置初始化为零，在相同输入路径下，初始前向与默认仿射初值的普通 LayerNorm 一致。各组保持相同的排名公式、训练预算和 Auto 规则，分别校准 C。主指标为 Top-2，验证去噪 MSE 用于选档。归一化和时间调制也用于 X 预训练，当前比较衡量整套训练的变化。

## 历史对照 · 逐列独立 Linear 1→32

**先把干净 $X$ 和带噪 $Y_t$ 沿列轴拼在一起，再用 1025 组独立的 Linear $1\to32$ 投影。** $t$ 只做一次全局 Fourier 时间编码，在线性投影之后拼接。拼接与求和两路由[特征排序实验入口](<../studies/feature_ranking/compare_grouped_flow.py>)实现。

```mermaid
flowchart TD
    X["干净 X（B × 1024）"] --> J["先按列拼接 X 和 Y_in（B × 1025）"]
    Y["干净 Y（B × 1）"] --> N["按 t 加噪得到 Y_t"]
    T["Flow 时间 t"] --> N
    N --> S["Y_in = Y_t / s(t)"]
    S --> J
    J --> P["1025 组独立 Linear 1 → 32（B × 1025 × 32）"]
    P --> G["只对 X 加 gate 和列 dropout，Y 块直通"]
    G --> F["拼接组投影（B × 32800）"]
    G --> U["逐通道求和（B × 32）"]
    T --> E["全局 Fourier 编码（B × 16）"]
    F --> I["拼接时间（B × 32816 或 B × 48）"]
    U --> I
    E --> I
    I --> M["MLP 输出校正量"]
    M --> H["条件去噪输出头"]
    N -->|"原输出头的标签跳连"| H
    H -->|"预测干净 Y"| L["Y 去噪 MSE"]
    Y -->|"干净 Y 作目标"| L
```

1. **先构造输入标签。** 在训练时采样 $t\in[0,1]$，得到 $Y_t=tY+(1-t)\epsilon$。本设计沿用已有的输入缩放 $Y_{\mathrm{in}}=Y_t/s(t)$，其中 $s(t)=\sqrt{t^2+(1-t)^2}$。$Y_{\mathrm{in}}$ 与干净 $X$ 在标量列空间拼接，干净的 $Y$ 用于计算 loss。
2. **按列做 grouped linear。** 整个批次的输入是 $B\times1025$。每组只读一列的标量 $v_{nj}$，输出 32 路 $h_{njk}=v_{nj}W_{jk}+b_{jk}$。每列的权重和偏置独立，$W,b$ 都是 $1025\times32$。第 1025 组专门编码带噪 $Y$，它也输出 32 个值。
3. **应用 gate 和时间条件。** 1024 个 $X$ 列各有一个 gate，广播到本列的 32 个通道。$Y$ 块的系数固定为 1，ADMM、列 dropout 和特征排名都只作用在 $X$ 的 1024 列上。时间用 8 个频率的 sin/cos 得到 16 个值，每个样本拼接一次。
4. **预测干净 $Y$。** 后续 MLP 保持原有非线性，输出头保留 $tY_t/s(t)^2+(1-t)h/s(t)$，其中 $h$ 是 MLP 输出的校正量。图中的 $Y_t$ 跳连接在输出头。Y 联合预热用 MSE 更新骨干和 $X$ 的 gate，ADMM 在预热后接入。

32 是每组的输出宽度。grouped linear 可以直接用广播乘加实现，也等价于对 $B\times1025\times1$ 使用 `Conv1d(1025, 32800, kernel_size=1, groups=1025)`，再恢复成 $B\times1025\times32$。

## 拼接与求和消融

- **拼接。** 保留各列投影的 32 个通道，展平后得到 32,800 维。加上时间编码后首层输入为 32,816 维。如果第 $j$ 组的投影斜率为 $w_j\in\mathbb R^{32}$，MLP 首层对应的权重块为 $W_j\in\mathbb R^{128\times32}$，则 $A_j=\lVert W_jw_j\rVert_2$。
- **求和。** 各列仍有独立投影，对已经乘 gate 的列块逐通道相加，整体除以 $\sqrt{1025}$，然后拼接时间编码，首层输入为 48 维。首层对所有列复用同一个 $128\times32$ 的池化权重 $W_*$，因此 $A_j=\lVert W_*w_j\rVert_2/\sqrt{1025}$。固定 gate 后，原始标量列到首层的线性映射秩至多为 32。

两组各自用预热结束后的 $A_j$ 与 $g_j$ 校准 Auto ADMM。ADMM 辅助更新用 $A_j$ 定义软阈值，最终对每个原始 $X$ 列按 $A_j|g_j|$ 排名。真实特征只用于核对 Top‑2。

[1024 维消融记录](<记录 Records/研究记录 Research Record/2026-12-12 1024维逐列投影拼接与求和.md>)给出数据、逐 Fold 名次与复跑命令。
[512 维新旧模型桥接消融](<记录 Records/研究记录 Research Record/2026-12-12 512维条件 Flow Matching 新旧桥接消融.md>)用同一批数据逐项比较 X 编码、局部时间、Y 的投影位置和评分幅度。
[512 维高斯输入局部时间消融](<记录 Records/研究记录 Research Record/2026-12-13 512维高斯输入局部时间消融.md>)固定带噪 Y 的 32 路投影与全局 Fourier 时间，比较高斯 X 的 8 路和乘局部时间后的 32 路。

### 与 Neural Additive Model 的关系

按列独立处理是这里与 Neural Additive Model 共有的思路。标准 NAM 把逐列函数加起来作为输出，形式为 $b+\sum_j f_j(x_j)$。本实验的求和发生在中间表示上，求和之后仍有非线性 MLP，可在 32 维汇总表示上学习跨列交互。

grouped linear 和后续首层都为仿射时，固定 gate 后可以在第一个非线性层前合成一层。当通道数从 1 增至 32，直接改变的是参数化以及对应权重块的形状。

## X 预训练时的 Y 槽位

X 预训练只用 $X$。为沿用相同的模型输入形状，预留的 $Y$ 槽位在投影后置为全 0。这样 $Y$ 组的偏置也不会向该槽位提供信号。X 阶段用临时输出头重建干净 $X$，$X$ 的 gate 固定为 1。

## 旧实现和已有证据

已运行的 32 通道基线来自冻结的条件标签去噪实现。旧模型对每个 $X$ 标量使用原值加 7 个高斯空间基，再与 4 个高斯时间基做外积，另外拼接全局 Fourier 时间编码和标量 $Y_t/s(t)$。这就是旧图里 $B\times4$ 和 $8\times4$ 的出处。更新后的方案只保留全局 Fourier 时间路径。[32 通道基线源码](https://github.com/DreamSoul-AI/Deep-Regularization/blob/4dd00c96310dd28203fdfb03450178fe3416c390/docs/ours-vs-lasso/flow-dimension-dag/source/numerical/conditional_flow.py#L21-L69)

既有 512 维的 8 通道对照先移除了逐列时间外积，保留 7 个高斯空间基和原值，Ring 和 XOR 都为 18/18 个 Fold 两列进入前二。更新后的设计还改了列编码和 $Y_t$ 的输入位置，已有成绩继续作为旧配方的证据。[512 维组件消融](<记录 Records/研究记录 Research Record/2026-12-04 512维 Flow Matching 组件消融.md>)
