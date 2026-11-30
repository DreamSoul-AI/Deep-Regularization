# 2026-08-24 至 2026-08-28 五天推进计划：GRN-FS 主线与量化论文阅读

状态：**理论、审计与阅读已完成；数学规范与 v3 协议已冻结；正式实验已单独获批、完成并通过结果审计。**

下次会议按当前信息预计在 2026-08-29。本计划只安排会议前五个完整工作日。医学影像 Agent、旧严格双副本分支和论文重写不在本轮范围内。

## 1. 本轮要回答的两个问题

主线问题是：当前有效 gate 方法的数学定义能否先被稳定下来，然后把 2026-08-21 会议提出的联合有效权重 score、逐步增加的单一全局 $C$ 和路径读出，转化为彼此可区分、可证伪的候选机制。

量化任务是：读懂 SliceGPT、QuaRot、SpinQuant 和 FlatQuant 的共同数学骨架、差异和实验角色，并核对老师提供的两份综述。本轮只做论文阅读和问题整理，不复现模型，不写量化代码，也不把量化重参数化并入 GRN-FS。

## 2. 五天交付顺序

### 第一天：冻结可讨论的数学底座

1. 逐项复核当前候选定义：原始特征路径、有效 gate $g=a\odot s$、RatioNorm、一个全局 $C$、ADMM 坐标以及确定性 Top-$k$ 读出。
2. 把会议中的“联合有效权重”写成 $Q_{:j}=s_jw_j$，推导 gate 梯度、列梯度和删去整条输入路径的一阶方向导数。
3. 明确 Taylor、动量、OBD、OBS 和 Wanda 分别使用什么量，哪些关系是恒等式，哪些只是近似或启发。
4. 交付 `docs/analysis/JOINT_EFFECTIVE_WEIGHT_SCORE_BRIDGE_20260824.md`。

### 第二天：完成量化论文阅读

1. 按 SliceGPT → QuaRot → SpinQuant → FlatQuant 的顺序阅读原论文和官方材料。
2. 对每篇论文记录：变换对象、是否函数等价、是否学习变换、量化或压缩发生在哪里、校准目标、实验成本、局限和代码状态。
3. 核对两份本地综述，只把能回溯到原论文的内容提升为论文事实。
4. 交付 `docs/analysis/QUANTIZATION_ROTATION_READING_NOTES_20260824.md`。

### 第三天：把会议候选变成可比较的实验问题

1. 固定常数 $C$ 与逐阶段增加 $C$ 只改变训练路径，不混入逐坐标 score 调 $C$。
2. 区分“最后一个 checkpoint 的 $|g|$ 读出”和“多个固定 checkpoint 的归一化路径读出”。
3. 保持训练预算、最终 $C$、数据、模型、随机种子规则和 Top-$k$ 完全匹配。
4. 交付 `docs/plans/PLAN_20260824_EFFECTIVE_GATE_C_PATH_PREREGISTRATION_V3.md` 草案。

### 第四天：审阅门，而不是自动开跑

1. [已完成] 用户审阅当前正式数学定义并批准 frozen v1。
2. [已完成] 用户批准新预注册中的 $C$ 路径、两个独立轨迹的共同 endpoint 选择与统一 post-selection refit。
3. [进行中] 在隔离的干净工作树实现新 runner、测试与 manifest 待运行记录。
4. 本日不修改或重跑已经冻结的 A/B/C v1 与 A/D v2 结果。

### 第五天：形成会议包

如果实现审批尚未通过，则会议包只包含理论、论文阅读和预注册草案；不为了赶进度制造实验结果。

如果实现审批已经通过，则先完成 runner 和测试审计，再单独请求正式运行批准。只有正式运行也被批准，才执行完整 12-fold diagnostic，并登记原始结果、命令、配置、环境和失败状态。

## 3. 本轮保留的基线事实

当前候选方法使用原始输入特征，且稀疏变量是有效 gate：

$$
g=a\odot s.
$$

预测、RatioNorm、ADMM 约束和主读出均使用 $g$，而不是只使用原始因子 $s$。正则化只有一个全局系数 $C$：

$$
J_C(\theta,g)=L(\theta,g)+C\,\overline R(g),
\qquad
\overline R(g)=\frac{\lVert g\rVert_1}{\lVert g\rVert_2}
\quad (g\ne 0).
$$

本轮不把 score 变成逐坐标 $C_j$。如果研究动态 score，它必须被明确标成一阶诊断、路径读出或新的状态化算法，而不能被描述成当前固定目标的当然延伸。

## 4. 已有实验只提供什么证据

已冻结的 raw XOR/Ring diagnostic 使用 $p=128$、$n=1000$、$k=2$ 和每任务 6 folds。有效 gate 与无 gate 直接列对照的宏平均 recall@2 分别为 $0.5417$ 和 $0.5000$，结论是混合且不确定；两者在 Ring 上均为 $0.0833$。因此，现有结果不能支持“gate 明显优于直接 pruning”。精确来源是 `../EXPERIMENT_MANIFEST.md` 中的 `SCHEME-AD-DIRECT-COLUMN-BRIDGE-V2-20260819`，正式 payload 为 `../../results/ablation/scheme_ad_direct_column_bridge_v2_20260819_204541_472237.json`。

仓库也已经做过多种旧版动态 $C$ 实验。它们说明阶段内频繁更新 $C$ 可能导致支持塌缩，自动 phase-fixed 规则也存在明显 fold sensitivity；但这些实验使用旧坐标或旧协议，不能直接回答当前有效 gate 坐标中的 warm-up、单调路径和路径读出问题。精确审计和 payload 映射见 `../analysis/RUN_RESULT_AUDIT_20260521.md` 与 `../analysis/C_SCHEDULE_METHODS.md`。

## 5. 执行门

以下工作已经获准：阅读原论文、核对本地综述、完成数学推导、写候选预注册、做只读代码和结果审计。

以下工作已于 2026-08-24 获准：给当前数学规范加 frozen v1 标签、冻结 v3、在隔离工作树实现 v3 runner 与测试、登记 pending manifest row。

正式 12-fold 训练已于 2026-08-24 单独获准并启动。修改旧结果、把量化方法接进本项目仍未获准。

进入新实验前必须依次满足：

1. [已完成] 用户审阅并冻结当前数学规范；
2. [已完成] 用户批准 v3 的确切预注册合同；
3. [已完成] 在隔离工作树实现 runner，并通过 30 项相关测试、非证据 smoke 和配置 fail-closed 审计；
4. [已完成] 在 `docs/EXPERIMENT_MANIFEST.md` 登记 pending diagnostic family；
5. [已完成] 用户单独批准正式运行；source commit 为 `b1ea909408361377164a80a650b4ff462697cd02`，正式前缀 `effective_gate_c_path_v3_20260824_162300_648919` 已成功完成并审计。
6. [已完成] 从正式 JSONL 做五阶段只读轨迹审计；11/12 folds 的
   Top-2 全程不变，唯一 Ring 变化为 wrong-to-wrong：
   `../analysis/EFFECTIVE_GATE_C_PATH_V3_TRAJECTORY_AUDIT_20260825.md`。
7. [候选，未冻结] 写出 fixed-other deletion score v4 合同；必须再次
   review/freeze 才能实现或登记，动态 EMA/no-gate 算法仍关闭：
   `PLAN_20260825_FIXED_DELETION_SCORE_AUDIT_V4.md`。
8. [候选，未冻结] 将 Ring feature expansion 拆成独立 v5：每个原始
   特征使用一个 linear/square block 和一个有效 gate，并加入
   Duplicate-linear parameterization control；不与 v4 同时改变：
   `PLAN_20260825_PARENT_BLOCK_QUADRATIC_EXPANSION_V5.md`。

## 6. 下次会议的最小交付

1. 一页主线结论：联合有效权重的一阶恒等式、与 OBD/OBS/Wanda 的边界，以及为什么 momentum 只能先做路径诊断。
2. 一页实验设计：固定 $C$、递增 $C$ + 最终读出、递增 $C$ + 路径读出的唯一差异和公平性约束。
3. 一页量化谱系：SliceGPT、QuaRot、SpinQuant、FlatQuant 的统一变换式和关键差异。
4. 一页未决问题：老师如何评价 v3 的路径假设，以及量化阅读下一轮继续偏理论还是偏实验系统。

## 7. 完成标准

- 每个方法主张能追溯到推导、原论文或精确结果文件。
- 会议建议、我们的假设和已验证结论使用不同标签。
- 不把 Wanda 写成梯度方法，不把 Taylor score 写成 OBD，不把 momentum 写成固定目标的梯度。
- 不把任意输入旋转并入 raw-feature Top-$k$；它会改变原始特征身份。
- 不运行未获单独批准的实验，不重写或隐藏已有的弱 Ring 结果。
