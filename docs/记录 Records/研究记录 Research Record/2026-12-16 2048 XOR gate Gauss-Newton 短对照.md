# 2048 XOR gate Gauss–Newton 短对照

两个 Fold、每组 1536 步的先导中，**每轮更新一次 gate 的阻尼 Gauss–Newton 没让真值信号提前出现。** 已知较早命中的 seed 12 / Fold 2 在原 AdamW 下第 1024 步过置换判据，两个每轮只更新一次 gate 的分支直到第 1536 步都未过线。历史一直漏选的 seed 9 / Fold 0，三组都未过线。

| seed / Fold | gate 更新 | 首次观察到明显信号的步数 | 1536 步真值名次 |
| --- | --- | ---: | --- |
| 9 / 0 | 原 AdamW | 未见 | 561、412 |
| 9 / 0 | 每轮一次 AdamW | 未见 | 686、1395 |
| 9 / 0 | 每轮一次 Gauss–Newton | 未见 | 729、595 |
| 12 / 2 | 原 AdamW | 1024 | 1、2 |
| 12 / 2 | 每轮一次 AdamW | 未见 | 172、440 |
| 12 / 2 | 每轮一次 Gauss–Newton | 未见 | 91、1837 |

Gauss–Newton 的 96 次 gate 更新全被接受，当批子问题目标下降中位数在两折分别是 2.579、2.583。同频 AdamW 每折 48 次中均有 47 次下降，中位数分别是 0.582、0.585。Gate 子问题的局部下降没有转化为更早的留出集交互信号。两种低频 gate 更新都丢掉原组在 seed 12 / Fold 2 的早期命中，故此先导的结论限于当前低频调度。

## 计算预算与配对

2048 维 XOR、705 个训练样本。每折从同一个 X／Y 预热末模型分支。骨干每 32 步仍用从预热继承状态的原 AdamW，\(C_0\)、\(\rho\)、随机训练批及每 32 步更新 \(Z,u\) 的公式照原组。原 AdamW 的 gate 每步更新，另外两组的 gate 仅在每次 \(Z,u\) 之前更新一次。匹配频率的 AdamW 及 Gauss–Newton 都取该窗口最后一个批次的同一 64 条样本。

Gauss–Newton 在固定骨干、\(Z,u\) 后，用共轭梯度求
\[
\left(2J^\top J/B + (\rho+0.03)I\right)\Delta g
=-\nabla_g\left(\mathrm{MSE}+\tfrac{\rho}{2}\|g-Z+u\|_2^2\right).
\]
每次共轭梯度最多三轮，依靠 Jacobian 方向积，gate 位移 RMS 上限 0.025。最多检查三个候选步长，只接受当批目标下降的更新。每臂 48 次 \(Z,u\) 更新，留出集在 0、512、1024、1536 步执行同样的置换探针，分差大于 0.1 才记为过线。固定 \(Z,u\) 处的更新目标与留出探针分开判断。

单 GPU 实测的 1536 步续训不含共享预热，原组每折 1.59–1.71 秒、同频 AdamW 1.79–1.82 秒、二阶组 2.81–2.89 秒。原组的 0 和 1024 步置换读出逐项复现 6000 步归档。首次试跑在核对置换记录时发现缺少检查点步数字段，修正后另存输出，完成全部六臂。按当批结果保留原 AdamW，不扩大这套低频二阶配置。

[六臂汇总](<20261216-flow-gate-gauss-newton/summary.csv>) · [逐检查点排名和置换](<20261216-flow-gate-gauss-newton/checkpoints.csv>) · [gate 子问题下降](<20261216-flow-gate-gauss-newton/gate-updates.csv>) · [实验入口](<../../../studies/feature_ranking/pilot_flow_gate_gauss_newton.py>)

~~~powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$python='.tmp/all-baselines-20261128/env/Scripts/python.exe'
$out='.tmp/flow-gate-gauss-newton-20261216/results-verified'
& $python -B -X faulthandler -m studies.feature_ranking.pilot_flow_gate_gauss_newton --out $out --check
& $python -B -X faulthandler -u -m studies.feature_ranking.pilot_flow_gate_gauss_newton --out $out
& $python -B -X faulthandler -m studies.feature_ranking.pilot_flow_gate_gauss_newton --out $out --report 'docs/研究记录 Research Record/20261216-flow-gate-gauss-newton'
~~~
