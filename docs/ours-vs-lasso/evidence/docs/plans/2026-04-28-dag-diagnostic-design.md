# DAG 诊断实验 Design Doc (2026-04-28)

## 背景

SADMM-FS 在 DAG benchmark 上表现差（best_k=0.143, best_k2=0.051），但 AUC=0.775
说明模型**能学到分类信号**。30+ baseline 大多也表现差（0.05–0.29），唯一异常
是 `nn` 显示 0.967（极可能是 benchmark 评估的 bug 或特殊 code path）。

用户决策（D）：**先诊断为什么 DAG 这么难，再决定走 (A) 改方法 还是 (C) 接受现状**。

## 关键事实

1. SADMM-FS 在 DAG 上的现有 setup（`Feature-Selection-Benchmark/src/core.py:40-113`）：
   - **不做 polynomial expansion**（degree=1 raw X）
   - n_features=2000, n_samples=1000
   - GT chain：前 k=6 个 features（benchmark 内部 shuffle 后的位置）
   - GT chain+fork：前 k2=20 个 features
   - feat_drop=0.0（和 synthetic 不同：synthetic 用 0.6）
   - epochs_per_phase=50, warmup_epochs=20
   - score = `|gate · col_norm|`（effective importance, 2000-dim）
2. 因此 reeval 里 sum_g/max_g 的"聚合"洞察不直接适用 — 没有 polynomial 维度可聚合。
3. 真正的疑问：**gate 没指向 chain ancestors，但 model AUC 仍 0.775**。要么 gate
   有信号但选不出来，要么 model 用的根本不是 chain features。

---

## 实验 A：Gate Inspection on DAG（重点）

### 假说
A1. Gate 高的 features 不是 chain ancestors，而是 **fork/non-ancestor 但和 target 相关的 sibling**。
A2. Gate 信号被 col_norm 干扰 — `g·col_norm` top-k 和 raw `|g|` top-k 排序不同。
A3. Model 学到的 path 经过某些 features，但每个 feature 的 gate 都被 ADMM 摊薄。

### 实验设计

**单脚本** `experiments/ablation/run_dag_gate_inspection.py`：

1. 用和 `_run_sadmm_fs` 完全一致的训练 setup（degree=1, feat_drop=0.0,
   epochs=50, warmup=20, multi-phase auto C_schedule）。复用 `Feature-Selection-Benchmark`
   的 DAG 加载函数 `load_dag_dataset`，按 main-benchmark.py 的 split 协议（5 splits）
   跑训练。
2. 对每个 split 训练一个 SADMM-FS 模型，**保存完整 gate (2000-d) 和 col_norm**。
3. 不要 benchmark 内部的 feature shuffle（绕过它，直接用原始位置），这样 chain GT 就是
   `set(range(k))` 在原始空间，便于诊断。
4. **诊断指标**（per split）：

   - `n_alive`: count(`|g|≥0.01`)
   - `gate_max`, `gate_top10_idx`, `gate_top10_values`
   - 多种 selection（不只是默认的 `g·col_norm`）：
     - **S1**: top-k_chain on `|g|` (raw gate)
     - **S2**: top-k_chain on `|g · col_norm|` (effective, 现行默认)
     - **S3**: top-k_chain on `col_norm` only (忽略 gate)
     - **S4**: top-k_fork+chain (k2=20) — 看 best_k2
     - **S5**: gate 排名前20的 features 中，有多少属于 chain (k)/有多少属于 chain+fork (k2)/有多少属于其他？
   - `auc_train`, `auc_test`
   - 与 chain GT 的交集大小、与 chain+fork GT 的交集大小、其他位置的 gate 值分布
5. 把所有诊断字段保存到 JSON：`results/ablation/dag_gate_inspection_<timestamp>.json`。
6. 终端打印 summary table。

### 期望产出

| 现象 | 解读 |
|------|------|
| S1 best_k 显著 > S2 → | col_norm 把好信号搅乱 → 论文里改用 raw gate selection |
| S3 alone 已经 ≥ S2 → | gate 完全没贡献，col_norm 自己就能选 → gate 设计在 DAG 上失败 |
| Top-20 gate 多在 chain+fork 区 → | 模型确实找到了相关祖先，benchmark 用窄 GT (chain only) 不公平 |
| Top-20 gate 散在非 chain/fork → | 模型找到了能预测 target 但不在 GT 里的代理 features |

### 文件
- `experiments/ablation/run_dag_gate_inspection.py`（新建）
- 输出：`results/ablation/dag_gate_inspection_<timestamp>.json`

### 预估时间
约 1.5h（5 splits × ~10min 每个 + 评估）

---

## 实验 C：DAG Benchmark Sanity Check（轻量）

### 假说
C1. Chain GT (k=6) 本身**不是最强的预测信号子集**。Fork features (k2=20 含 chain)
    可能更predictive。
C2. 用全部 2000 features 训出来的 RF/LR 上限 AUC，可能远高于只用 chain。如果是这样，
    说明 chain GT 之外有大量"等价信号" — 这种情况下 best_k 永远难高。

### 实验设计

**单脚本** `experiments/ablation/run_dag_sanity_check.py`：

1. 加载 DAG（不 shuffle，原始位置）。
2. 5-fold CV，对每个 fold 训练以下分类器：
   - **M1**: Logistic Regression on chain only (features 0..k-1)
   - **M2**: Logistic Regression on chain+fork (features 0..k2-1)
   - **M3**: Logistic Regression on all 2000 features
   - **M4**: Random Forest (n_estimators=500) on chain only
   - **M5**: Random Forest on chain+fork
   - **M6**: Random Forest on all 2000 features
3. 报告每个的 AUC mean ± std。
4. 额外检查：
   - 用 RF feature importance 看：chain features 的 importance rank，平均落在第几位？
   - chain+fork 各自的 RF importance 排名分布
5. 输出：`results/ablation/dag_sanity_<timestamp>.json` + 终端 table

### 期望产出

| 假想结果 | 解读 |
|---------|------|
| AUC chain ≪ AUC chain+fork ≈ AUC all → | chain features 不是充分集；fork 是关键。 chain-based best_k 是错的 |
| AUC chain ≈ AUC chain+fork ≈ AUC all → | chain features 是充分的，benchmark GT 合理；我们方法本身需要改进 |
| AUC chain ≪ AUC all (大量 fork+其他都强)→ | DAG 信号高度冗余，"找出 chain"是不可识别问题 |

### 文件
- `experiments/ablation/run_dag_sanity_check.py`（新建）
- 输出：`results/ablation/dag_sanity_<timestamp>.json`

### 预估时间
约 0.5h（不训练神经网络，只是 sklearn）

---

## 执行顺序

1. **C 先行**（30分钟）— 揭示 benchmark 本身是否合理
2. **A 紧接**（1.5小时，可与 C 并行启动如有 GPU）— 诊断我们的方法
3. **结合两个结果**做出 (A) 改方法 还是 (C) 接受现状 的决策

## 输出整合

实验完成后，**两份结果合并写入 PAPER_CONTENT_SUMMARY.md** 的"Part I.7：DAG 诊断"
小节（新增），表格化呈现：

- 实验 C 的 AUC ceiling 表（说明 benchmark 是否合理）
- 实验 A 的 5 种 selection 在 chain/chain+fork GT 下的 best_k 表
- 综合解读 + frame 决策建议

---

## 实施约束（给 Codex 的关键提示）

1. **复用 `Feature-Selection-Benchmark/src/dag.py` 的 `load_dag_dataset`**，不重新实现 DAG 生成。
2. **复用 `src/admm_input_group_wrapper.GatedWeightNormMLP` + `gradual_admm_with_pruning`**。
3. 所有打印用 `print(..., flush=True)` 或 `python -u` — 之前遇到过缓冲问题（参考前面 reeval 实验）。
4. 用 `cuda` 如果可用，否则 `cpu`。
5. 实验 A 可以**绕过** main-benchmark.py 的 feature shuffle，直接用原始 chain 位置作为 GT，
   这让诊断更直接（避免 shuffle 一层间接性）。
6. 跨 5 splits 用 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`。
7. 所有 best_k / AUC 数字保留 4 位小数。
