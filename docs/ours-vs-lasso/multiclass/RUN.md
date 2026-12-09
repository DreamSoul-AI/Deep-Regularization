# 多分类 Flow 的实现与运行记录

2026 年 12 月 9 日 · [结果汇总](README.md) · [原始划分的随机森林评估](table2.md) · [扩列后的 MLP 评估](table3.md)

本页记录首轮固定配置。后续[配对与选参记录](paired/RUN.md)补充了全列 MLP、双方各 5 个配置的验证搜索和三项随机森林复评。表 2 的附加参考名次从[原始划分核查](paired/split_audit.json)读取。

## 改动范围

原始数值实现来自 `2c376cbf3d009ca5c660ea90db4f50028864bde6` 的[条件去噪网络](../flow-dimension-dag/source/numerical/conditional_flow.py)。工作区从 `f4759507a` 和此前的本地诊断代码继续。新增的[多分类入口](../../../experiments/ours_vs_lasso/multiclass_flow.py)复用原有的基函数、特征分组、条件端点预测和 ADMM 近端更新。原二分类训练入口和三个历史结果表中的分数均保留。

对于 K 类，将按训练集标签从小到大排序的类别映射到规则单纯形的 K 个顶点。第 j 个坐标（从 1 到 K−1）在前 j 行取 −1，在第 j+1 行取 j，其余行取 0，再乘以 `sqrt(K / (j(j+1)))`。得到的矩阵 V 满足 `V Vᵀ = K I − 11ᵀ`。任意两类等距，每行各坐标的平方均值为 1，二分类时恰好为 −1 和 +1。类别编号不代表大小关系。

每个样本共享一个时间 t，各标签坐标使用独立标准高斯噪声。模型从干净 X、时间 t 和含噪向量 `(1−t)ε + tV[y]` 预测干净的标签向量。均方误差对样本和坐标同时取均值。首层输入宽度变为 `32d + 16 + K−1`，标签头输出 K−1 维。预训练时把这 K−1 个输入位置全部置零，结束后一起恢复对应初始权重。每个原始特征仍只有一个 gate 和一个全局分数 `|g_j| × A_j`，A 为该列 32 个通道对应的首层权重组范数。

```python
from experiments.ours_vs_lasso.multiclass_flow import fit_multiclass

fit = fit_multiclass(X_train, y_train, seed=0, device="cuda")
scores = fit["scores"]  # one score per input feature
```

输入是按基准预处理后的训练行和每行一个整数类别。所有任务共用选择器种子 0、批量 256，X 预训练 1,500 步，带 50% 特征 dropout 的 Y 预热 3,000 步，关闭 dropout 后 ADMM 训练 6,000 步。X 阶段沿用原余弦调度，后两个阶段沿用 AdamW 和固定学习率 0.001。C 固定为 0.021935347467660904，ρ 为 0.03，每 32 步更新一次近端变量，最后不足 32 步也更新。每组一次完整训练，不按结果更换种子或调整配置。本轮未做组件消融。

## 数据和评估

### Feature-Selection-Benchmark

使用[原评估脚本](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/real-data-benchmark.py)和[原制表脚本](https://github.com/AntoinePassemiers/Feature-Selection-Benchmark/blob/8bebfde4cf51554393cda904e088e3f64ad3e350/make-real-benchmark-table.py)。HAR 检查通过后才启动其余五项。在训练行拟合标准化器，按 `np.argsort(scores)[-round(0.5*d):]` 顺序取列，500 棵树，种子 51966。评分为宏平均一对其余 AUROC 和逐类 AP 均值的几何平均。排名前两项分量采用原表 float32 精度。四个固定划分与原档案比对留出标签，并从原始预测复算 79 份基线。原档案缺失的格子保持缺失。

Mice Protein 与 COIL-20 在不同原始方法之间没有统一留出标签序列。本轮用种子 51966 固定一次 70/30 非分层留出，保存原行号，单列成绩。Mice Protein 只用训练列的中位数填补缺失值，COIL-20 按图像文件名排序再划分。这两项不计算相对原档案的名次，也不参与四项排名汇总。

### NeurIPS 2023 多分类

使用[公开代码](https://github.com/vcherepanova/tabular-feature-selection/tree/a02a7ee6989549738ec5924ec006839007342771)，沿用[数据加载与扩列](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/deep_tabular/utils/data_tools.py)、[输入和选列预算](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/deep_tabular/utils/tools.py)与[多分类准确率](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/deep_tabular/utils/testing.py)。数据来自 [RTDL 2021](https://github.com/yandex-research/rtdl-revisiting-models#33-data) 和 [RTDL 2022](https://github.com/yandex-research/rtdl-num-embeddings#data)。[输入清单](inputs.json)逐项保存数组、元数据、拼接数据及各条件训练输入的 SHA-256。

| 数据集 | 数据来源 | 训练 / 验证 / 测试 | 类别 | 原始列 | 预处理 |
|---|---|---:|---:|---:|---|
| ALOI | 2021 | 70,200 / 16,200 / 21,600 | 1,000 | 128 | 标准化 |
| Covertype | 2022 | 377,657 / 87,152 / 116,203 | 7 | 54 | 标准化 |
| Eye Movements | 2022 | 7,107 / 1,641 / 2,188 | 3 | 26 | 标准化 |
| Gesture | 2022 | 6,417 / 1,481 / 1,975 | 5 | 32 | 分位数正态化 |
| Helena | 2021 | 42,376 / 9,780 / 13,040 | 100 | 27 | 标准化 |
| Jannis | 2021 | 54,426 / 12,560 / 16,747 | 4 | 54 | 分位数正态化 |
| Otto | 2022 | 40,220 / 9,282 / 12,376 | 9 | 93 | 分位数正态化 |

按 train、val、test 拼接后生成额外特征，再用种子 0 按类别分层划分 65% / 15% / 20%。三种额外特征为独立高斯、加噪副本和逐列二阶乘积，各占最终输入的 50% 或 75%。沿用原生成器，其中加噪副本的噪声尺度来自划分前的原列标准差。每种条件均按原维度选列，使用 `torch.topk`。只用训练行拟合缺失值和标准化或分位数变换，选列后再在所选列上执行原 MLP 预处理。选择器只接收训练行，下游 MLP 用验证集选择轮次，测试集仅用于最终计分。

下游采用原[默认 MLP](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/config/model_downstream/mlp.yaml)和[训练配置](https://github.com/vcherepanova/tabular-feature-selection/blob/a02a7ee6989549738ec5924ec006839007342771/config/hyp_downstream/hyp_for_neural_network.yaml)，种子 1，两层各 100 单元，dropout 0.1，交叉熵，AdamW，批量 512。学习率 0.001，前 5 轮线性预热，在第 40 和 80 轮结束后分别乘 0.1。上限 200 轮，按验证准确率保存首次达到最高值的模型，超过 20 轮没有提高则结束，最终在测试集计分。这是下游分类器的原有选模程序，Flow 选择器仍跑满固定步数。

每组使用单个固定配置。为减少运行时间，训练时将数据留在 GPU 并重放 CUDA 计算图，沿用本地 Higgs 的批次生成方式。未复刻原论文 100 次搜索及多初始化平均。原文 MLP 行只作参照，无法据此分离超参数、初始化和选列的各自贡献。LassoFlexNet 原文表 7 的高斯结果另列，[表 8 扩列定义不明确](../neurips23-higgs/CLAIMS.md)，不放入名次。

## 运行和复核方法

运行环境为 Windows、Python 3.10、RTX 3060 Ti 8 GB、64 GB 主机内存。选择器和 MLP 使用 PyTorch 2.5.1+cu121、NumPy 2.2.6、scikit-learn 1.7.2。原划分随机森林独立运行，使用 NumPy 1.24.4、SciPy 1.10.1、scikit-learn 1.3.2。

- [多分类自检](../../../experiments/ours_vs_lasso/check_multiclass.py)在缩短的确定性训练上对照冻结二分类实现。CPU 和 CUDA 各自的门控、首层组范数、连续分数、Z 和对偶变量逐项一致。验证 2、6、10、26、1,000 类编码的内积矩阵，比较 6、26 类的普通执行与 CUDA 图执行，并校验无效标签的错误处理。
- [输入复算](../../../experiments/ours_vs_lasso/check_multiclass_inputs.py)不调用基准生成器，按原数组、随机数次序与已存训练行号独立重建各条件输入摘要。[结果复核](../../../experiments/ours_vs_lasso/check_multiclass_results.py)重建分层行号，核对入选列、分数、验证最佳轮次和分割后的预测。可仅用归档复算模型结果，也可传入原基准根目录重放已有 RF 预测。
- [FSB](fsb/) 每项的 `-selector.npz` 保存所有列的分数、门控、组范数和 ADMM 状态。相同名称的 `.npz` 保存所选列、留出标签和 RF 概率。[MLP](neurips23/) 每个数据集独立保存划分索引及编码标签，每项扩列保存选择器状态、验证和测试预测类别、验证曲线及配置。运行不保留大模型权重。
- 本轮初次在旧 RF 依赖环境内直接启动 GPU 训练，进程异常退出，随后将训练和评估拆到各自环境。CUDA 图初版在默认流上捕获失败，改用同一非默认流预热与捕获，重新通过数值自检。下游入口起初间接依赖未安装的 Optuna，固定配置直接使用原调度公式后正常运行。上述失败不计作成绩。

### 复算已归档结果

从工作区根目录运行。变量 `$py` 指向训练环境解释器，`$base` 指向包含 `data`、`Feature-Selection-Benchmark` 和原 RF 环境的本地数据工作区。表格和图形从[汇总文件](summary.json)生成。没有原始基线预测时，省略结果复核命令的 `--base $base`，此时只使用原表已有分数复核排名。

```powershell
$src = 'experiments/ours_vs_lasso'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py "$src/check_multiclass.py"
$old = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $base '.tmp/fsb-real-20261205/rf-replay-env'
    & $py "$src/check_multiclass_results.py" --base $base
} finally {
    $env:PYTHONPATH = $old
}
& $py "$src/report_multiclass.py"
```

### 从原数据重新训练

在独立副本执行并保留原始结果，已完成的项目会跳过。使用 [FSB 入口](../../../experiments/ours_vs_lasso/multiclass_fsb.py)和[队列](../../../experiments/ours_vs_lasso/multiclass_queue.py)先训练 HAR，验证后再启动其他数据集。ISOLET 文件带 Unix compress 头时需要 unlzw3，Mice Protein 需要 xlrd，图像读取需要 Pillow。RF 环境路径和既有数据源见[首轮运行记录](../binary-main/RUN.md)。

```powershell
& $py "$src/multiclass_fsb.py" --base $base --stage fit har
try {
    $env:PYTHONPATH = Join-Path $base '.tmp/fsb-real-20261205/rf-replay-env'
    & $py "$src/multiclass_fsb.py" --base $base --stage score har
} finally {
    $env:PYTHONPATH = $old
}
& $py "$src/multiclass_queue.py" --base $base
```

[扩列训练程序](../../../experiments/ours_vs_lasso/multiclass_neurips.py)从 `.tmp/neurips23-upstream` 读取固定版本的 Git 对象。将上表指定 RTDL 版本中每个任务的六份数组及元数据放入 `.tmp/neurips23-data/<数据集名>/`。2021 数据包完整 SHA-256 为 `1340e63285c9ae83667ada676deae831e6a0d40893b6adddb08999f89004b7df`，2022 数据包只按需读取目标任务成员。以 [49 个来源文件的摘要](inputs.json)核对版本。Covertype 使用 2022 版。先生成划分并核对输入，随后运行六种条件。

```powershell
& $py "$src/multiclass_neurips.py" gesture eye otto covtype helena jannis aloi --prepare-only --cases 0
& $py "$src/check_multiclass_inputs.py"
& $py "$src/multiclass_neurips.py" gesture eye
& $py "$src/multiclass_neurips.py" helena jannis otto
& $py "$src/multiclass_neurips.py" covtype aloi
```

本地总日志保存在 `.tmp/multiclass/`，包含 `har-fit.log`、`har-score.log`、`fsqueue.log`、`ne-small.log`、`ne-mid.log`、`ne-large.log` 及验证日志。其余五项 RF 任务的分阶段日志在 `.tmp/binary-main/mc-*.log`。本轮只运行完整方法，未重训 LassoFlexNet 或其他外部基线。
