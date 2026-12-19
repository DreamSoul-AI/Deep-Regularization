# XOR 跨维 ADMM Lasso 对照

在固定 705 个训练样本的 XOR 上，512 和 1024 维的三种惩罚都能在五档内选到 18/18。原 L1/L2 的排名优势出现在本次测试的 2048 维。

| 特征维数 | 原 L1/L2 | 自适应 Lasso | 标准 Lasso |
| ---: | ---: | ---: | ---: |
| 512 | 18/18 | 18/18 | 18/18 |
| 1024 | 18/18 | 18/18 | 18/18 |
| 2048 | 7/18 | 4/18 | 2/18 |

表中每格取各方法五档 \(C\) 的最佳 Top-2 双命中。512 维三种方法的所有档都为 18/18。1024 维的结果更依赖 \(C\)，完整五档如下。

| 1024 维各方法相对搜索中心的倍率 | 原 L1/L2 | 自适应 Lasso | 标准 Lasso |
| ---: | ---: | ---: | ---: |
| 0.5000 | 16/18 | 16/18 | 16/18 |
| 0.7071 | 17/18 | 17/18 | **18/18** |
| 1.0000 | **18/18** | **18/18** | 15/18 |
| 1.4142 | 17/18 | **18/18** | 11/18 |
| 2.0000 | 17/18 | 15/18 | 7/18 |

1024 维三个方法的代表满命中档 \(C\) 分别为 0.02193535、0.03102127 和 0.03390329。其平均留出去噪 MSE 分别为 0.05387、0.04967 和 0.13877。自适应 Lasso 在与原法相同的 \(C_0\) 上也达到 18/18。标准 Lasso 用自己的中心档时为 15/18，往下调一档才到 18/18。

[512 维五档汇总](<20261216-flow-admm-lasso-dimension/512/summary.csv>) · [512 维逐 Fold](<20261216-flow-admm-lasso-dimension/512/folds.csv>) · [1024 维五档汇总](<20261216-flow-admm-lasso-dimension/1024/summary.csv>) · [1024 维逐 Fold](<20261216-flow-admm-lasso-dimension/1024/folds.csv>)

## 配对协议

在 512、1024 维复用 2048 维对照的 705 个训练样本、6 个 seed 和每 seed 3 个 Fold。低维输入使用同一合成数据的列子集，保留两列 XOR 真值。沿用相同的 Flow Matching 骨干、预热、AdamW 状态、每 32 步更新 \(Z,u\) 和终点 \(A_j|g_j|\) 排名。

三种 \(Z\) 更新分别是原 L1/L2、自适应 L1（保留 \(C/(\rho A_j)\) 的逐列软阈值）和标准 L1（使用 \(C/\rho\) 的统一软阈值）。三种方法各扫五档 \(C\)，为各自中心的 \(0.5,1/\sqrt{2},1,\sqrt{2},2\) 倍。原 L1/L2 与自适应 L1 在两个维度的中心均为 \(C_0=0.02193535\)。标准 L1 按各维预热 \(A_j\) 的中位数定标，512、1024 维的中心分别为 0.02600256、0.04794649。使用两列真值同时进入前二的 Fold 数比较；最佳档平局时按留出集 MSE 升序展示代表档。

每个新分支核对同 Fold 同维度的原 L1/L2 预热读出。各档自适应 L1 的第一次 \(Z\) 更新还核对非零数量和阈值中位数。2048 维原报告由扩展后的脚本逐字节复现。跨方法的主要结果均在同一批开发 Fold 上比较。

[2048 维原对照](<2026-12-15 2048 XOR ADMM Lasso 对照.md>) · [配对运行和复算入口](<../../../studies/feature_ranking/compare_flow_admm_lasso.py>)

## 运行与核验

单 GPU 约 29 分钟完成 360 条新 Lasso 配置。复算核对了三种维数的 810 条结果哈希、45 个档位汇总和跨维度一致的 18 个 Fold 划分。排序用同一批开发 Fold 选档。

~~~powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$python='.tmp/all-baselines-20261128/env/Scripts/python.exe'
$run='.tmp/flow-admm-lasso-dimension-20261216'
$report='docs/研究记录 Research Record/20261216-flow-admm-lasso-dimension'
foreach($dim in 512,1024){
  & $python -B -X faulthandler -m studies.feature_ranking.compare_flow_admm_lasso --dim $dim --out "$run/results-$dim" --check
  & $python -B -X faulthandler -u -m studies.feature_ranking.compare_flow_admm_lasso --dim $dim --out "$run/results-$dim"
  & $python -B -X faulthandler -m studies.feature_ranking.compare_flow_admm_lasso --dim $dim --out "$run/results-$dim" --report "$report/$dim"
}
~~~

[512 维运行日志](<../../../.tmp/flow-admm-lasso-dimension-20261216/run-512.log>) · [1024 维运行日志](<../../../.tmp/flow-admm-lasso-dimension-20261216/run-1024.log>)
