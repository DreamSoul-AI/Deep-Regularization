# XOR512：有效 gate 恢复旧版训练设置

用户在 warm-up 对照后要求恢复旧版 Mish、dropout 和 weight decay，并保留有效 gate。本协议在正式训练前固定；结果另写日期报告，不回改训练前设定。

- 问题：恢复这组设置，是否能改善当前有效 gate 的 XOR Top-2 排名？本轮只评价整组变化，不区分三个因素各自的贡献。
- 对照：直接复用 [warm-up 对照](../warmup-20261130/PROTOCOL.md) 的十二个已保存结果。两种训练日程分别为全程 240 轮 ADMM、120 轮 BCE warm-up 加 120 轮 ADMM；各六折。只新增恢复旧版设置的十二次拟合，不重跑已有基线。
- 数据：原封复用本机上一轮的六份 XOR512 输入文件，1000 样本、数据种子 0、普通六折、模型种子 0。开始前核验输入文件、十二个对照检查点、源码和环境。文件与历史茂哥归档的身份未确认；本次与上一轮本机对照是精确配对，不据此称为重现历史数据。
- 改动：两层 Mish；整批共享的特征 dropout 0.6；输入及第一隐藏层的 dropout 0.04308691548552568；Adam weight decay 0.001，包含 gate、平方权重及偏置等全部参数。数值来自 [旧版模型和配置](../../../src/feature_selection.py)。这不是 AdamW。
- 保持：32×32、线性与中心化平方支路、有效坐标 `g=s*sqrt(||U||²+||V||²)`、canonical prox、C=0.003172、ρ=0.18857、lr=0.002084、batch64、总 240 轮、训练折内标准化。warm-up 不含 ADMM 一致性项和 z/u 更新；切换时 z=g、u=0，Adam 连续。
- dropout 适配：先计算中心化平方，再让同一个父特征的两条输入支路共享掩码。独立 CPU 随机流固定 seed=1000003，并随模型检查点保存；这样 dropout 不消耗控制批次顺序的随机流。旧版没有平方支路，本次是向有效 gate 模型的明确适配，非旧版逐位复现。
- 预算和判读：最终第 240 轮按 |g| 的非零 Top-2 恢复率为主，记录逐折真特征名次、边界并列、非零数和 ADMM 诊断。预定第 120 轮仅作诊断，不据真特征选 epoch、参数或随机种子。十二次新拟合各 3360 次神经更新；两种日程合计 2160 次 prox 更新。无 Ring、多数据种子、单因素扫描或下游重训。
- 软件验证：小型无关随机输入上验证中性设置与原训练循环逐参数相同、dropout 的两支路遮蔽及随机状态恢复、Adam 参数覆盖和阶段连续性、异常后构造器恢复。训练循环复用冻结的 [warm-up 实现](../../../experiments/ours_vs_lasso/effective_gate_warmup.py)，新适配器仅在单进程单次拟合中临时替换模型和 Adam 构造器。
- 执行：CPU 单线程、确定性模式，Python3.10.7、Torch2.5.1+cu121、NumPy2.2.6，与上一轮一致。单进程顺序运行，第一次失败停止并保留状态，不自动重试或扩展；代码与协议哈希冻结。
- 产物：本机 `.tmp/xor-legacy-recipe-20261130-v1/` 保存输入、120轮及最终模型和轨迹；`.tmp/xor-legacy-recipe-20261130-preflight/` 保存检查与作业日志。仅将轻量结果、身份信息、核验回执和报告发布本目录。结果核验只重读模型、重算权重评分，不重复训练或模型前向。

复跑入口（将输出目录改为尚不存在的目录）：

```powershell
python -B -m experiments.ours_vs_lasso.effective_gate_legacy_recipe --control .tmp/xor-warmup-20261130-v1 --output .tmp/xor-legacy-recipe-20261130-v1
python -B -m experiments.ours_vs_lasso.verify_effective_legacy_recipe .tmp/xor-legacy-recipe-20261130-v1 --control .tmp/xor-warmup-20261130-v1 --output .tmp/xor-legacy-recipe-20261130-v1/verification.json
```

复跑需要本机上一轮完整检查点与输入；GitHub 轻量证据包不含这些大文件。
