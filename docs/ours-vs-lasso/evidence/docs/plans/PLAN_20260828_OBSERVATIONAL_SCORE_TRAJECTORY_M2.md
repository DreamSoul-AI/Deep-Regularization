# 2026-08-28 M2：训练中动态 score 的只观察轨迹

状态：**frozen v1 observational contract；正式运行与结果审计于 2026-08-28 完成。** 正式前缀为 `observational_score_trajectory_m2_20260828_084904_742125`：24/24 arms、2400/2400 epoch rows、0 failures，24/24 final states 精确复现冻结 v2。Ring 没有任何稳定 score 窗口，M2 隐藏动态信号假设关闭，M4 继续关闭。结果与边界见 `../analysis/OBSERVATIONAL_SCORE_TRAJECTORY_M2_RESULT_AUDIT_20260828.md`。

## 1. 为什么 M2 必须与 v4 分开

v4 在已经训练完成的固定 checkpoint 上比较当前 gate、Taylor、曲率和 actual deletion。它回答的是“当前网络上哪个 score 接近当前 fixed deletion loss”。它没有保存每个训练 epoch 的监督梯度、EMA 或 optimizer state，因此不能回答正确信号是否曾经较早出现、后来消失，或者 optimizer 历史是否比单点梯度稳定。

此前路线图用 v4 的 endpoint decision gate 同时关闭 M2 和 M4，范围过宽。更正后的边界是：v4 足以继续关闭“让 score 参与删列”的 M4，但不覆盖“只记录既有训练历史”的 M2。本实验不修改 v4 的冻结数据或结果，也不把 M2 写成对 v4 的重跑。

## 2. 唯一研究问题

本实验只问：在冻结 A/D v2 的训练路径上，真实特征的 ranking 信号是在训练中从未出现，还是曾由瞬时监督 Taylor、监督 Taylor 的 epoch-level EMA 或 Adam 的 optimizer moment 稳定表达，之后才丢失？

它不问哪一个新 score 应该进入算法，也不允许 score 改变训练。

## 3. 复用的训练路径

正式 M2 完全复用冻结 A/D v2 正式前缀 `scheme_ad_direct_column_bridge_v2_20260819_204541_472237` 的：

- XOR 与 Ring 的 realized dataset；
- 每个任务 6 个 outer folds；
- train-fold-only 标准化；
- 每折已经由 v2 inner validation 选出的单一标量 $C$；
- A 与 D 的 matched functional initialization；
- 20 个 warm-up epochs、100 个 ADMM outer epochs、$\rho=50$、batch size 64、learning rate 0.005 和 Adam；
- 相同的每折 final-training seed。

M2 不重新搜索 $C$。正式 runner 必须验证 v2 summary、JSONL 和 config 的冻结 SHA-256，重新生成相同数组和 split hash，并在记录器打开时逐 arm 得到与 v2 完全相同的最终 model-state hash。任一项不一致都属于 implementation failure。

## 4. 每个 score 的数学定义

对任意 raw feature $j$，令 $q_j$ 是真正进入第一层前向的整列有效权重。A 中 $q_j=s_jW_j=g_jv_j$，D 中 $q_j=Q_j$。为观察删除方向，引入只用于求导的乘子 $\alpha_j$：

$$
q_j(\alpha)=\alpha_jq_j,
\qquad \alpha_j=1.
$$

第 $t$ 个 ADMM epoch 结束后，在整个 outer-training fold 上计算监督 BCE $L_t$。瞬时 signed deletion Taylor 为

$$
T_{t,j}=-\left.\frac{\partial L_t}{\partial \alpha_j}\right|_{\alpha=\mathbf 1},
$$

absolute Taylor 为 $|T_{t,j}|$。signed 值近似“删除该路径后监督损失增加多少”；absolute 值只表达一阶敏感度大小，不保留删除方向。

监督历史使用独立的 epoch-level EMA，$\beta=0.9$：

$$
E^{\mathrm{sgn}}_{t,j}=\beta E^{\mathrm{sgn}}_{t-1,j}+(1-\beta)T_{t,j},
$$

$$
E^{\mathrm{abs}}_{t,j}=\beta E^{\mathrm{abs}}_{t-1,j}+(1-\beta)|T_{t,j}|.
$$

输出保存 bias-corrected 值；同一 epoch 的 bias correction 是所有坐标共享的正标量，因此不改变 ranking。

Adam moment 是 optimizer 在最后一个 neural-block minibatch 更新后已有的 `exp_avg`，不额外更新。A 分开记录

$$
M^W_{t,j}=-\langle W_{t,j},m^W_{t,j}\rangle,
\qquad
M^s_{t,j}=-s_{t,j}m^s_{t,j},
$$

D 记录

$$
M^Q_{t,j}=-\langle Q_{t,j},m^Q_{t,j}\rangle.
$$

这些 optimizer moment 累积的是 minibatch 中实际用于 Adam 更新的监督项与 ADMM augmented term，不是纯监督梯度，也不是固定静态目标的无偏梯度。A 的 $M^W$ 与 $M^s$ 还依赖 factorization path，所以二者分别报告，不强行合并成一个所谓“functional momentum”。

基准 magnitude 为 A 的 $|g_j|=\|q_j\|_2$ 和 D 的 $\|Q_j\|_2$。A 每个 epoch 都检查这两个写法的数值恒等；同时检查当前监督 Taylor 的精确一阶恒等式

$$
-\left\langle q_j,\nabla_{q_j}L\right\rangle
=-\left\langle W_j,\nabla_{W_j}L\right\rangle
=-s_j\frac{\partial L}{\partial s_j}.
$$

optimizer moment 不要求满足这个瞬时恒等式，因为它包含历史和 augmented gradients。

## 5. 观察时间与 actual deletion

记录从第一个 ADMM outer epoch 完成后开始，共 100 个 epoch；warm-up 期间不建立一个随后会被重置的 Adam moment 序列。每个 epoch 记录所有廉价一阶 score、Top-2、真实特征 rank、最大 noise score、真实特征最小 score、二者 margin、Top-2 cutoff margin 和 ADMM residual。

actual fixed deletion 在预先冻结的 epoch $\{0,4,9,19,39,59,79,99\}$ 计算。对每个特征 $j$，在保持网络所有其他参数固定时将 $\alpha_j$ 从 1 改为 0，并记录

$$
A_{t,j}=L_t(\alpha_j=0)-L_t(\alpha_j=1).
$$

actual deletion 只用于离线解释 score 与当前 fixed-network deletion 的关系，不用于训练、停止、选择 checkpoint 或改变 readout。outer-test arrays 和 labels 从不进入 M2 probe。

## 6. 预注册汇总与稳定窗口

每个 dataset、variant、score、epoch 先在 6 folds 上报告 macro recall@2、exact-recovery fold count 和平均 true-noise margin。每折还报告相邻 epoch 的 Top-2 support switch 次数。actual-deletion milestones 报告 oracle recall@2、各 score 与 actual deletion 的 Spearman 相关和 Top-2 Jaccard。

“存在稳定动态信号”的唯一冻结窗口规则是：连续至少 10 个 ADMM epochs 中，每个 epoch 都同时满足

$$
\text{macro recall@2}\ge 0.75
$$

以及至少 4/6 folds exact Top-2 recovery。窗口搜索覆盖完整 100 epochs，并报告全部符合窗口及最早窗口，不按结果选择区间。

Ring 上若 signed/absolute Taylor、其 EMA 或 optimizer-weight moment 至少一个满足该规则，只能得出“冻结 v2 路径中存在可复现的历史信号”。这不会自动重开 M4；任何 intervention 仍需新的目标、变量、更新顺序、删除时点、预算和独立授权。

若 Ring 上没有候选满足规则，则关闭“v2 路径中存在稳定但被 endpoint 遗漏的动态 score”这一假设。该结论不代替 M3 的 $C$ 路径问题，也不代替 v5 的 representation 问题。

## 7. 非干预合同

记录器不得：

- 修改 $C$、$\rho$、RatioNorm、$z$、$u$ 或 optimizer state；
- 将任一 score 写回 gate、第一层权重或 feature mask；
- threshold 或删除任何训练中的 feature；
- 根据 ground truth、outer-test label、actual deletion 或中间结果 early-stop；
- 把 supervised EMA 与 optimizer `exp_avg` 混写成同一个量；
- 把 optimizer moment 称为 ADMM coordinate 或 OBD/OBS score。

针对 A 和 D 的 on/off observer 测试必须在相同 seed 下得到逐 tensor 完全相同的最终 state dict。正式运行还必须与冻结 v2 final state hash 完全一致。

## 8. 产物、失败与证据边界

正式输出应包含 config JSON、逐 epoch JSONL、summary JSON、log 和 24 个 final checkpoints。每个 checkpoint 保存 final model、ADMM state 和完整观察轨迹。任何 NaN/Inf、source hash 不一致、fold/data hash 不一致、identity check 失败、缺失 epoch、缺失 optimizer moment、observer reproduction 失败或产物数量错误都使整个 run fail closed，不丢弃失败 fold 后继续汇总。

smoke 必须写在仓库外并标记 `non_evidence_smoke`。用户于 2026-08-28 单独批准并完成一次正式运行；该授权已经消耗，禁止在没有新合同和新授权时重跑或调参。正式结果仍然只是一项机制诊断，不能证明新算法、gate 优势、OBD/OBS 等价或外部 baseline 优势。

## 9. 预定命令

配置与冻结 source 校验：

```powershell
python experiments/ablation/run_observational_score_trajectory_m2.py --validate-only
```

非证据 smoke：

```powershell
python experiments/ablation/run_observational_score_trajectory_m2.py --smoke --output-dir <repo-outside-temp-dir>
```

下列正式命令已于 2026-08-28 在 source commit `d7afb1ee` 上执行一次：

```powershell
python experiments/ablation/run_observational_score_trajectory_m2.py --formal-run
```
