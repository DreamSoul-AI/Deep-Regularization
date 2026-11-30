# 匹配多任务高维基准 B v1 预注册合同

日期：2026-08-28

状态：`draft-v2`；研究问题与评估骨架已确定，single-reference candidate catalog 已记录；来源冲突、运行环境、资源与 timeout 尚未关闭；不授权正式运行

上游：M 已完成或关闭。下游：只有 B 完成并审计后才进入 Ring 表示链 R。B 内禁止 feature expansion。

## 研究问题

在同一 realized data、split、train-only preprocessing、原始特征预算、Top-$k$ 和 common refit 下，raw-feature GRN-FS 能否比预注册的 neural feature-selection baselines 更稳定地恢复真实原始支持？

GRN-FS 保持唯一有效门定义

\[
g=a\odot s,
\]

predictor、RatioNorm、scalar ADMM coordinate 与 primary readout 都使用同一个 $g$。primary readout 是非零 deterministic $\operatorname{TopK}(|g|)$。本实验不加入 expansion，不改变 M 的 score 结论，也不检验 causal recovery。

## Primary hypothesis

primary endpoint 是 synthetic high-dimensional macro recall，high-dimensional 预定义为 $p\in\{512,1024,2048\}$。先在每个 task-dimension cell 内平均配对 observations，再对四个 tasks 与三个维度的 12 个 cells 等权平均。

只有 GRN-FS 的 point estimate 高于每个 mandatory baseline、每个配对 95% interval 下界都大于 0、没有 mandatory method 被排除并且所有预注册 cells/failures 都进入汇总，才允许写“在本协议 high-dimensional macro 中最优”。否则结论必须是数值最高但不确定、mixed 或不支持。

## 方法集合

Mandatory rows：GRN-FS raw、LassoNet、CancelOut sigmoid、unsupervised CAE、FSNet、DeepPINK fixed-$k$ adapter、E2E-FS、Sequential Attention。Random Forest 与 Mutual Information 是推荐 anchors，不能替代 mandatory methods。

每个方法必须冻结唯一 `method_id`、source/version、adapter hash、selector budget、score 定义与方向、seed、validation、candidate configurations、timeout 和 failure policy。

配置规则已经统一改成每个方法一个预先声明的 reference configuration。正式 B 不为任何方法搜索候选配置，也不根据真实支持、recovery、outer-test arrays/labels、test AUROC 或正式 B 的中间结果改变配置。来源有官方默认时使用官方默认；只有论文设置时使用论文设置；只有算法模块而没有通用 tabular 默认时，必须预先记录 B 专用适配及其声明边界。唯一机器可读 catalog 是 `experiments/main/configs/matched_benchmark_b1_single_reference_candidate_v1.json`；当前 status 仍是 candidate，不是 frozen。

A 的 B 专用规则固定为先前 v3 的 P-final：20 epochs 的 $C=0$ warm-up，随后五个各 20 epochs 的阶段，$C$ 依次为 $12.8/256$、$12.8/64$、$12.8/16$、$12.8/4$、$12.8$；$ho=50$；最终只读 $lvert gvert$。B 内不再进行五点 endpoint 搜索，也不使用 v3 的 F/P 共同选择器。这个 $12.8$ 来自 B 之前完成的 $p=128$ XOR/Ring v3 inner-validation 选择，因此 B 是“在既有校准下的确认性比较”，不是未接触相同任务族的纯外部验证。primary high-dimensional macro 仍只使用 $p\ge512$，但报告时必须披露这条校准边界。

## 数据与重复

Synthetic 固定 $n=1000$：XOR $k=2$、Ring $k=2$、Ring+XOR $k=4$、Ring+XOR+Sum $k=6$；每个任务运行 $p\in\{128,256,512,1024,2048\}$。

正式 dataset seeds 暂定 `2026082801`、`2026082802`、`2026082803`。每个 task、$p$、seed 只生成一次 payload，保存 arrays、labels、真实支持和 SHA256；所有方法读取同一个 payload。每个 payload 使用三折 shuffled `StratifiedKFold`，得到每个 cell 九个配对 outer observations。

DAG 只使用 SHA256 `AC259BC3F0941D4C490BA420E31FF7AB443D9A3D5EF983D6D5F541DA19858427` 的固定 $1000\times2000$ payload，使用六折 stratified outer splits。direct-chain recall@$7$ 与 chain+fork recall@$81$ 分开报告，不进入 synthetic macro。

seeds 和 folds 在 formal freeze 前可因资源证据升版；任何 formal selector 看到 payload 后不得更改。

## Preprocessing、permutation 与 knockoff

每个 realized dataset 在 split 前生成一次 deterministic feature permutation，所有方法共享。artifact 同时保存 permuted 与 generator-original indices。每个 outer fold 的 scaler 只在 outer-train 拟合；inner tuning 时 scaler 只在 inner-fit 拟合。

DeepPINK 的 $X$ 与 $\widetilde X$ 使用同一 permutation 和 split，并保存 knockoff seed/hash；其他方法不能读取 $\widetilde X$。

## Selector 和读出合同

selector adapter 不接收 outer-test arrays。它只返回长度为 $p$ 的 finite raw-feature scores 或明确 support，以及配置、seed、runtime、环境和失败元数据。

共同 tie rule 是 importance 降序，再按 permuted column index 升序。所有方法披露零 score 和 selected count。实际少于 $k$ 个非零不同列时不补位，recall 分母仍为 $k$，common refit 使用实际 support，并标记 `insufficient_nonzero_support`。

## Common refit

Recovery 是 primary endpoint。所有方法选完 support 后使用同一个无 gate、无 RatioNorm、无 ADMM 的 MLP：选中特征按索引升序；两个宽度 32 的 Mish hidden layers；Adam，学习率 0.005，batch size 64，weight decay 0，120 epochs，CPU deterministic，无 early stopping。相同 support 和 seed 必须得到相同 state hash、AUROC 与 AUPRC。

common-refit AUROC/AUPRC 是 secondary，不参与调参、纳入方法、失败重跑或 primary claim。

## 指标与 uncertainty

每 fold 保存 recall@$k$、exact recovery、selected count、两个索引空间中的 support、truth/noise rank diagnostics、score margin、common-refit metrics、runtime、峰值内存、失败状态，以及 data/split/scaler/permutation/config/source/state hashes。

除 primary high-dimensional macro 外，必须报告全维 macro、每 task recovery-vs-dimension 曲线、Ring、DAG、失败率和资源。GRN-FS 与每个 baseline 在完全相同 cells 上配对。暂定使用 dataset-seed clustered bootstrap 10,000 次；bootstrap seed 在 freeze 时固定。三个独立 dataset seeds 的区间只表示本协议 uncertainty。

## 失败和禁止事项

正式开始前冻结单 candidate timeout、fold timeout、内存和 retry。只允许一次完全相同命令的 infrastructure retry；NaN、OOM 或不收敛不允许换 seed。

正式后禁止按结果修改 score 方向、$C$、epochs、学习率、candidate grid、timeout；禁止删除 Ring、DAG、高维 cell 或失败 fold；禁止用历史 TXT 补结果；禁止在 B 加 degree-2 expansion 或 parent block；禁止把 DeepPINK fixed-$k$ 当成 FDR guarantee；禁止把 common-refit prediction success 当成 support recovery。

## Artifact 合同

正式运行必须输出 immutable dataset payloads、split/permutation/scaler artifacts、normalized configs、append-only JSONL、逐 fold scores/support/metrics、summary JSON、environment lockfiles、source hashes、git/dirty-state、completion matrix 和 manifest row。resume 不能覆盖旧 attempt；配置或源码不匹配时 formal mode fail closed。

## 从 draft 到 frozen-v1

必须完成：

1. 八个 mandatory methods 的 primary source、score、paper identity 与协议适配已完成 B2 candidate audit；CancelOut、DeepPINK、CAE replacement 已通过 semantic smoke 与 source-mapping audit；
2. CAE discovery environment 已锁定并跑通；E2E-FS、Sequential Attention 环境仍待锁定；
3. 每方法 single reference configuration 已填入机器可读 candidate catalog；冻结前不能修改而不升版并重新审计；
4. A 的 B 专用 $C$/path rule 已明确为 prior-calibrated P-final、固定 $E=12.8$；尚需 formal adapter wiring；
5. $p=16$ schema/tie/zero/refit/NaN/resume smoke；
6. $p=128,512,2048$ resource probes 与 timeout；
7. DAG hash gate；
8. seeds、folds、bootstrap 和 seed derivation 冻结；
9. readiness 与 source-mapped semantic smoke 已登记 manifest；formal resource/run row 仍待建立；
10. 用户另行批准 formal run。

当前只授权 B readiness implementation、source/config audit 和 non-evidence resource probes，任何正式 recovery number 都必须等待下一次明确批准。
