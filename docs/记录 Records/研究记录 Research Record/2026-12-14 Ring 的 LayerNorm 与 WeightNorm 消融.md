# 1024 Ring 的 LayerNorm 与 WeightNorm 消融

**只做排名时，去掉激活归一化在这批 1024 Ring 上最好，补回了两个原来漏选的 Fold。** 三组保持时间调制、LayerScale、ADMM 和输入 gate。

| 残差块设置 | Top‑2 双命中 | seed 8 / Fold 0 | seed 9 / Fold 0 | 验证去噪 MSE 中位数 |
| --- | ---: | ---: | ---: | ---: |
| 前置 LayerNorm | 4/6 | 1、359 | 71、292 | 0.314 |
| 无激活归一化 | 6/6 | 1、2 | 1、2 | 1.214 |
| WeightNorm | 5/6 | 2、1 | 1、3 | 1.299 |

验证去噪 MSE 以各组实际训练好的前向计算。无激活归一化对排名有利，去噪误差的中位数升高。1024 Ring 给出三个独立 seed 的配对证据。

![三组排名及固定权重的 gate 响应](<20261214-flow-g-weight-norm/ranking-and-gate.png>)

[逐 Fold 排名](<20261214-flow-g-weight-norm/ranking.csv>) · [逐列 gate 响应](<20261214-flow-g-weight-norm/gate-probe.csv>) · [汇总](<20261214-flow-g-weight-norm/summary.csv>)

## LayerNorm 是否把 gate 的效果稀释了

同一权重上，开启 LayerNorm 后，真值 gate 从 1 降至 0 的预测变化在 **36/36 个真值列配对**上都更大。以使用 LayerNorm 训练的原模型为例，开启和关闭时的预测变化 RMS 分别为 **0.925 和 0.146**，两列真值跨六个 Fold 取中位数。改成 gate 从 1 到 0.5，或从训练值置零，方向相同。原模型最强噪声列在三套权重下共 18 次配对，开启 LayerNorm 时的预测变化也都更大。

因此，单列 gate 的影响在当前干预里整体放大，真值和强噪声都有这个趋势。此处的同权重开关比较说明预测响应的方向，结构重训说明最终排名的差异。后者涉及整个训练过程，单列开关本身没有隔离出排名改善的机制。

## 对照结构

三组使用同一输入和首层。每个原始 X 特征乘一个 gate，随后和带噪 Y 的块一起投到 128 维。干净 Y 的预测头及按 \(A_j|g_j|\) 排名的公式相同。比较只发生在三个残差块内部。

- **前置 LayerNorm**。先对隐藏状态做 LayerNorm，再施加时间调制，最后做 Linear、SiLU、LayerScale 和残差相加。
- **无激活归一化**。直接对隐藏状态施加时间调制，然后走相同的残差分支。
- **WeightNorm**。沿用无激活归一化的结构，只将残差分支的 Linear 权重逐输出行参数化为 \(w_i=s_i v_i/\|v_i\|_2\)，幅度 \(s_i\) 可学习。WeightNorm 不参与输入 stem。有效初始权重与无激活归一化组对齐，增加 384 个幅度参数。

1024 Ring 使用 seed 7、8、9，各取 Fold 0 和 Fold 1，每次 705 行训练和 128 行验证。固定 1500 步 X 预训练、3000 步 Y 联合预热、6000 步 ADMM、学习率 0.001、\(C=0.021935347467660904\)、\(\rho=0.03\)。50% 的 X 列 dropout 只出现在 Y 预热。原 LayerNorm 配方重新训练六次，以便读取训练后的预测响应，并与归档排名重放核对。[原前置 G 的固定 C 配方](<2026-12-14 原 G 的前置 AdaLN 消融.md>)

18 次训练全部完成，六份 LayerNorm 重放在预热末和终点的完整逐列分数与旧存档逐项相同。核验脚本对所有新结果按原列置换复算排名，并检查每列的同权重干预配对。[本机最终运行日志](<../../../.tmp/flow-g-weight-norm-20261214/final/run.log>)

## 怎样量 gate 是否被抵消

六个 Fold 都测两列真值、固定噪声 X3 和原 LayerNorm 归档终点的最强噪声列，重合时只测一次。分别把选定列的 gate 设为 1、0.5 和 0，其余 gate 保持训练值。对同样的 128 行和四套带噪 Y、t，计算相对 gate 为 1 时预测变化的 RMS。补充记录从实际训练值置零时的预测变化。

在每套训练结束的权重上，分别开和关残差块的 LayerNorm，重复上述计算。这个对照固定同一权重、时间调制、首层、门控和样本。已训练配方在关掉或临时加上 LayerNorm 后会离开原前向，因而该结果是同权重的局部干预。分别重训三种结构后的终点 Top‑2 用于判断实际筛选效果。真值只用于预先指定测量列和评价排名。

## 复跑

~~~powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$root='.tmp/flow-g-weight-norm-20261214/final/results'
python -B -X utf8 -X faulthandler -m studies.feature_ranking.compare_flow_g_weight_norm --check
python -B -u -X utf8 -X faulthandler -m studies.feature_ranking.compare_flow_g_weight_norm --out $root
python -B -X utf8 -m studies.feature_ranking.report_flow_g_weight_norm --root $root --out "docs/研究记录 Research Record/20261214-flow-g-weight-norm"
~~~

[训练入口](<../../../studies/feature_ranking/compare_flow_g_weight_norm.py>) · [配对核验和绘图](<../../../studies/feature_ranking/report_flow_g_weight_norm.py>)
