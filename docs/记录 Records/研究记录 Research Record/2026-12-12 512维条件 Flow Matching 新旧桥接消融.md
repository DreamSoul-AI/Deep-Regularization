# 512 维条件 Flow Matching 新旧桥接消融

**512 维 Ring 的第一次掉点发生在把 X 的逐列非线性编码换成 Linear 时。** 旧 32 通道在两个种子上都命中。固定住四个局部时间基、继续使用全局 Fourier 时间后，仍然全部命中。换 Linear 后，Y 沿用标量入口，A 沿用旧的权重块范数，两列真值在两个种子的 Y 预热结束时都已落出前二。

## 排名结果

表内每组有 Seed 7、8 的 Fold 0 各一例。Ring 名次按原始真值列 $X_1,X_2$ 顺序填写，使用验证 MSE 选出的 ADMM 终点。

| 配方 | Ring Seed 7 | Ring Seed 8 | XOR 双真值 Top‑2 |
| --- | --- | --- | ---: |
| 旧 32 通道 | **2、1** | **1、2** | 2/2 |
| 局部时间固定 | **1、2** | **1、2** | 2/2 |
| X 改为 Linear，Y 仍是标量 | 233、73 | 7、3 | 2/2 |
| Y 也做 Linear | 148、23 | 5、2 | 2/2 |
| 换有效 A | 499、402 | 1、37 | 2/2 |
| 求和 | 279、115 | 274、460 | 2/2 |
| 交叉对照，高斯 X 和 Linear Y | **2、1** | **1、2** | 2/2 |

Ring 的旧版与固定时间版在 12 个 ADMM 候选终点全部双命中。换线性 X 后，主消融的四种线性 X 配方共 24 个候选，双命中为零。保留高斯 X、单独把 Y 改成 32 通道的交叉对照，Ring 两个 seed 在预热末及各档 C 终点都找齐。XOR 的主消融 36 个候选终点均能找齐真值，求和保留了这个结果。

对于同一个标量 $x_j$，Linear 的 32 路输出是 $w_jx_j+b_j$，各通道在样本间的变化沿同一条方向。旧版在跨列混合之前提供了不同的非线性响应。Ring 的标签取决于两列到中心的距离，线性编码下这部分关系要由后端自己学。本轮在 X 预训练和 Y 训练都使用同一种 X 编码，因此两阶段的贡献尚未分别估计。这个解释与既有消融结果一致。[旧版 Ring 的逐列基函数消融](<2026-12-02 512维延迟软阈值与排名稳定性.md#ring-逐列基函数消融>)

![六组主消融在预热和终点的真值名次，纵轴取两列中较差的名次。](<20261212-flow-bridge-512/rank-trajectory.png>)

[预热及各 C 的逐 Fold 复算结果](<20261212-flow-bridge-512/ranking.csv>) · [配置和源码指纹](<20261212-flow-bridge-512/manifest.json>) · [可编辑图](<20261212-flow-bridge-512/rank-trajectory.svg>)

## 对照设计

在标准 512 维 Ring 和 XOR 上复跑旧版和逐列线性投影版。每个任务使用 Seed 7、8 的 Fold 0，逐配对共用 705 行训练、128 行验证、模型后端、时间及噪声流、Y 预热的 50% 列 dropout。先做 1,500 步 X 预训练、3,000 步 Y 联合预热。每组用自己的预热终点估计三个 $C$，每档训练 6,000 步，按验证集带噪标签去噪 MSE 选定终点。AdamW 学习率始终为 0.001，评估只看真值排名。历史 32 通道存档使用固定 $C$，这里的旧版复跑使用本轮共同训练协议。

| 顺序 | 配方 | 相对上一组的改动 |
| ---: | --- | --- |
| 1 | 旧 32 通道 | 7 个高斯空间基和原值乘 4 个局部时间基，另输入 Fourier 时间和带噪 Y 标量 |
| 2 | 局部时间固定 | 只把空间基所乘的时间基固定在 $t=0.5$，保留 32 通道和真实的全局时间条件 |
| 3 | X 改为逐列 Linear | 将 32 维固定空间编码换成每列独立学习的 $1\to32$ 仿射映射，带噪 Y 继续作为独立标量 |
| 4 | Y 也做 Linear | 带噪 Y 使用自己的 $1\to32$ 组，X 的编码和评分幅度的定义沿用上一组 |
| 5 | 换有效 $A$ | 把 $A_j=\lVert W_j\rVert_F$ 改成 $A_j=\lVert W_jw_j\rVert_2$，同时用于 ADMM 阈值和排序 |
| 6 | 求和 | 将所有列投影归一化相加，接同样宽度的 MLP，使用共享首层下的有效 $A$ |

模型初始化对齐了公共 MLP、全局时间通道以及所有拼接组的 X 首层权重。第 3 和第 4 组的标量 Y 响应在初始化时相同。第 4 和第 5 组在启用 ADMM 前前向等价。第 5 和第 6 组的有效 $A$ 都表示原始输入对首层的响应，区别来自拼接和求和的映射。

另做一组交叉对照。在第 2 组保留高斯 X 编码，只把 Y 标量换成独立的 32 通道 Linear 组。这组用于检查移动 Y 是否会在 Ring 原本能找到两列真值的条件下单独造成下降。

## 复跑

在仓库根目录使用现有 PyTorch CUDA 环境。实际运行使用单个 GPU 进程。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$python = '.tmp/all-baselines-20261128/env/Scripts/python.exe'
& $python -u -X faulthandler -m studies.feature_ranking.bridge_grouped_flow --check
& $python -u -X faulthandler -m studies.feature_ranking.bridge_grouped_flow --out '.tmp/flow-bridge-512-20261212/results'
$env:PYTHONPATH = (Get-Location).Path
& $python -u -X faulthandler '.tmp/flow-bridge-512-20261212/gaussian_projected_y.py' --arms gaussian_projected_y --out '.tmp/flow-bridge-512-20261212/cross-results'
$env:MPLBACKEND = 'Agg'
& $python '.tmp/flow-bridge-512-20261212/report.py'
```

旧版前向与仓库原实现已核对一致。短程 CUDA 冒烟测试的第一次运行遇到时空基结点在 CUDA 图捕获期间从 CPU 拷贝的问题。修复采用预建模型缓冲区保存同一套结点。

正式训练覆盖 28 个配方实例、84 个 ADMM 终点。复算脚本重算全部 512 列排名，核对验证选参、两列真值与前二清单，并核验四个配对分组的数据和切分与历史 512 维消融一致。
