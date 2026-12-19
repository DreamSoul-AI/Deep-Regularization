# Deep Regularization 阶段回顾

截至 2026 年 12 月 14 日，北京时间。近期工作的主线是用 Ring、XOR 的真值支持做 feature ranking，厘清模型结构、ADMM 训练阈值和训练后读出分别改变了什么。这里的命中表示两列真值同时进入前二。当前 2048 维配对用三个数据 seed，各取两个 Fold。

## 现在用哪套配置

**2048 维当前最好的共同对照是前置 AdaLN + 静态 LayerScale，Ring 6/6，XOR 4/6。** X 每个原始列用七个高斯响应加原值，每列一个 gate，单列 \(8\to4\) 后拼接。带噪 Y 并排进联合首层，16 维 Fourier 时间旁路调制三个残差块。保留原自适应 ADMM 阈值，训练后按 \(|g|\) 或 \(A|g|\) 在这批 Fold 中命中相同的两列。[模型结构与原 G 的配对结果](<2026-12-14 原 G 的前置 AdaLN 消融.md>) · [A 在训练和读出中的分工](<2026-12-14 2048维 ADMM 去掉 A 的配对.md>)

## 提交和实验怎么推进的

| 时间 | 已核对的工作 |
| --- | --- |
| 11 月 28–29 日 | 先把原 128、512 维 ranking、基线和统一看板跑通。区分 gate、列范数、Taylor/Fisher 排名与训练阈值，随后把多项式和多种 ADMM 坐标方案接进同一实验入口。[512 维固定扫参](https://github.com/DreamSoul-AI/Deep-Regularization/commit/229046fd) · [多项式](https://github.com/DreamSoul-AI/Deep-Regularization/commit/5392e5e4) · [三类 ADMM 实现](https://github.com/DreamSoul-AI/Deep-Regularization/commit/6d43204a) |
| 12 月 2–3 日 | 接上基于 X 条件去噪 Y 的 Flow Matching。排查学习率、X 预训练、联合 Y 预热、骨干和 feature dropout。同一模型接入 ADMM 后用连续 gate 分数读排名。[学习率核验](https://github.com/DreamSoul-AI/Deep-Regularization/commit/e46998fc) · [预热与 ADMM 对照](https://github.com/DreamSoul-AI/Deep-Regularization/commit/c81c8278) |
| 12 月 13 日 | 固定 \(C\)，把输入编码、时间条件、普通归一化、AdaLN、残差、LayerScale 和时间残差门拉通。512、1024 的部分骨干已经双任务全中，后续把问题集中到 2048 XOR。[固定 C 的残差与归一化提交](https://github.com/DreamSoul-AI/Deep-Regularization/commit/434a2786) |
| 12 月 14 日 | 在同一批数据和 Fold 上拆分 2048 维的输入结构、归一化和 ADMM。前置 Q 的 AdaRMSNorm + 时间门在 1024 两项都是 6/6，2048 为 5/6、3/6。2048 上前置 G 稍强。[归一化与残差乘数四组对照](<2026-12-14 前置归一化与残差缩放完整消融.md>) |

## 这轮确认了什么

- **输入编码。** 2048 的原始 X 直投影扫了 \(0,0.25,0.5,0.75,1\) 倍 \(C\)，Ring 最好 0/6，XOR 最好 1/6。每列增加到 15 个高斯响应加原值为 3/6、2/6，减少到 3 个加原值且固定原 \(C\) 时两项均为 0/6。不做逐列投影的 8 路直拼为 2/6、0/6。[直投影扫 C 和 15 路](<2026-12-14 原始投影扫 C 与高斯基增宽.md>) · [少路与直拼](<2026-12-14 2048维少量高斯响应与直拼.md>)
- **归一化。** 1024 Ring 去掉 LayerNorm 后从 4/6 到 6/6，但验证去噪误差变高。2048 上去掉 LayerNorm 或 RMSNorm 后，静态 LayerScale 和时间门两条路径的 XOR 都变成 0/6。原版能命中的 Fold 在 ADMM 中段恢复两列真值的 gate 和 \(A\)，无归一化版未恢复到相同程度。[1024 的 WeightNorm 对照](<2026-12-14 Ring 的 LayerNorm 与 WeightNorm 消融.md>) · [2048 的去归一化与逐步轨迹](<2026-12-14 2048维去除前置归一化.md>)
- **训练和读出的 \(A\)。** 训练沿用自适应阈值后，终点用 \(|g|\) 或 \(A|g|\) 排，2048 两项结果相同。直接把训练阈值改为 \(C/\rho\)，同时改变了阈值大小和列间相对差异，两项都掉点。最后在同一批重放模型上，用训练样本的实际首层响应 RMS 替代终点评分中的 \(A\)，得到 Ring 5/6、XOR 4/6。[训练阈值与读出](<2026-12-14 2048维 ADMM 去掉 A 的配对.md>) · [Frobenius 与响应 RMS](<2026-12-14 2048维权重范数与实际响应排名.md>)

本轮保留原自适应训练，终点继续保留 \(|g|\) 和 \(A|g|\) 两种读出。响应 RMS 只在读出阶段验证。下一轮先区分骨干能否学到真值交互，以及动态 \(A\) 阈值是否放大了早期差异。可以从同一 Y 预热状态对照实时 \(A\) 和固定预热末 \(A\)，同时记录 task gradient 与 ADMM gradient，观察哪一步改变了真值 gate 的恢复。

仓库保留日期报告、逐 Fold 汇总、关键图和实验入口。报告里写明为本机的 `.tmp/` 路径对应完整原始记录与训练运行目录，复跑依赖这些既有参照。结果按各自训练配方和 seed / Fold 记录核对。
