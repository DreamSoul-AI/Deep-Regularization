# 真实 MNIST 上的 TorchCFM 复跑

在真实手写数字 MNIST 上，TorchCFM 作者的无标签示例可以从纯高斯噪声生成可辨认的数字。正式复跑了 3 个 epoch，固定 128 张测试图片的速度预测均方误差从 1.8593 降到 0.1457。24 张连续采样中仍有变形和断笔。

![上半部分是真实测试图片，下半部分是从纯噪声生成的图片](<20261130-torchcfm-mnist/mnist-comparison.png>)

## 训练和采样

- 上游固定在 `df912a8417e345a1aa2a141644963919e37c9a3a`。沿用作者的 U-Net、Exact OT-CFM（`sigma=0`）、Adam（学习率 0.001）和均方速度损失。读取公开 MNIST 的 60,000 张 28×28 灰度训练图片，只用像素，缩放至 [−1, 1]。[作者的 MNIST Notebook](https://github.com/atong01/conditional-flow-matching/blob/df912a8417e345a1aa2a141644963919e37c9a3a/examples/images/mnist_example.ipynb)
- 本地脚本直接调用克隆的上游模型与匹配器。采样用 `torchdiffeq` 封装同类 `dopri5` 求解器，绝对与相对容差均为 1e−4。固定采样噪声种子为 91，图中使用全部 24 张生成图。
- Windows、RTX 5090 D v2、PyTorch 2.11.0+cu130、POT 0.9.7.post1、torchdiffeq 0.2.5。使用高精度档的浮点矩阵乘设置，训练数据和模型初始化种子为 0，数据加载无工作进程。

| 运行 | 更新次数 | 训练速度 MSE，首 100 步 → 末 100 步 | 固定测试速度 MSE | 总耗时 |
| --- | ---: | ---: | ---: | ---: |
| 短跑，batch 64 | 1,000 | 0.4274 → 0.1560 | 0.1623 | 52.1 秒 |
| 示例训练预算，batch 128 × 3 epoch | 1,404 | 0.4171 → 0.1366 | 0.1457 | 65.5 秒 |

两次训练使用相同的测试图片、噪声、时间和匹配配对。正式复跑峰值张量分配约 2.9 GiB。测试 MSE 衡量速度预测，生成质量另由上图观察，本轮未做特征排序。

## 对此前 MLP 的判断

此前全行 MLP 把一个时间标量拼在输入上，随机独立配对起点与终点。TorchCFM 在 U-Net 残差块中使用时间嵌入，并在 batch 内用最优传输配对噪声与图片。数据、骨干、时间注入和配对同时变化，本次能建立真实数据上可复跑的参照，单个因素的影响仍待配对验证。[此前全行 MLP](<../../../studies/feature_ranking/check_flow_backbone.py>) · [此前训练循环](<../../../studies/feature_ranking/check_flow_gpu_duration.py>)

## 本地回执

本地运行在仓库 `.tmp/torchcfm-mnist-20261130/`。保留 `upstream/`、`run_mnist.py`、日志和 `notebook-schedule/` 下的指标、权重与原始样本数组。复跑在现有 CUDA Python 中执行，`PYTHONPATH` 指向该目录下的 `upstream` 和 `runtime`。

```powershell
& '.tmp/all-baselines-20261128/env/Scripts/python.exe' -u '.tmp/torchcfm-mnist-20261130/run_mnist.py' --batch-size 128 --steps 1404 --output '.tmp/torchcfm-mnist-20261130/notebook-schedule'
```
