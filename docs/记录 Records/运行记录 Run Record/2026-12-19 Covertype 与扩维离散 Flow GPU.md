# Covertype 与扩维离散 Flow GPU运行

## 实际范围与环境

本人要求用GPU比较真实多分类三目标，并扩大Ring/XOR维数。沿项目既有Python环境与共享单GPU台账执行；CPU线程1，没有CPU训练回退、依赖安装、云端论文修改或提交发布。

- 解释器：`.tmp/all-baselines-20261128/env/Scripts/python.exe`，Torch 2.11.0+cu130，NVIDIA RTX 5090 D v2；本轮单worker。
- 共享登记：`deep-discrete-label-extended-20261219`，真实PID 73920；开跑前台账与现场无计算占用，启动后登记实际作业身份。结束时核退出及原件数量，释放登记并回查为空。
- Covertype：四个原扩列条件，12个选择器、36次原初始化的共用下游MLP重训。源CSV与旧划分指纹核对一致，三目标数据数组指纹一致，全部下游初值/batch/dropout流与原全列参考一致。全列成绩复用已核原件，没有重复训练。
- 扩维：原512维数据、Y、训练/验证/测试行保持，增加嵌套噪声到1024/2048，每任务各六个Fold，72个选择器；512维36个旧结果只读复用。
- 新增84个选择器、252档C全部完成。退出码0、实际用时2033.80秒（33.90分钟），作业退出且GPU登记释放。七份运行源码哈希与开始记录一致，副本保存在本轮`sources/`。

[冻结协议](<../../../.tmp/discrete-label-extended-20261219/protocol.json>) · [源码快照索引](<../../../.tmp/discrete-label-extended-20261219/source-snapshots.json>) · [CUDA二分类](<../../../.tmp/discrete-label-extended-20261219/cuda-contracts-k2.json>) · [CUDA七分类](<../../../.tmp/discrete-label-extended-20261219/cuda-contracts-k7.json>) · [退出码](<../../../.tmp/discrete-label-extended-20261219/exit.json>) · [GPU释放](<../../../.tmp/discrete-label-extended-20261219/gpu-release.json>)

## 实际入口与复核

运行由[已保存launcher](<../../../.tmp/discrete-label-extended-20261219/launch.ps1>)完成共享资源登记、隐藏worker启动、退出码核对和登记释放。等效训练命令如下；复跑先按同一台账核查并登记GPU，再使用独立输出目录。

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
& '.tmp/all-baselines-20261128/env/Scripts/python.exe' -B -m studies.feature_ranking.compare_discrete_label_extended --output '.tmp/新的独立目录'
```

完成后实际执行下列单线程离线复算，退出码0。复核每档训练步数、最小内层验证选C、A|g|排序、原始X1/X2身份、嵌套扩列数据与行指纹、共用下游的初值及随机流、按验证选择终点，回读两张PNG及SVG。没有以真值重新选择C。

```powershell
& '.tmp/all-baselines-20261128/env/Scripts/python.exe' -B -m studies.feature_ranking.report_discrete_label_extended --input '.tmp/discrete-label-extended-20261219' --output 'docs/研究记录 Research Record/20261219-discrete-label-extended'
```

[复算回执](<../../../.tmp/discrete-label-extended-20261219/report-receipt.json>) · [全部真实条件配对核查](<../../../.tmp/discrete-label-extended-20261219/partial-verification.json>) · [完整报告、图和CSV](<../研究记录 Research Record/20261219-discrete-label-extended/report.md>)

stderr仍保留既有PyTorch AccumulateGrad流不一致警告，未屏蔽；二/七分类的三目标eager与Graph参数差均为0，完整训练和复算通过。没有将该警告记为已修复。原始模型和大输出保留在忽略的`.tmp`目录，不纳入论文或Git结果表。

## 结论与限制

Covertype离散相对连续在3/4条件小幅较高；2048维Ring终点为CE 2/6、连续3/6、离散5/6，但三组预热末已均6/6。2048维XOR三组均0/6，三个C候选也均未双命中。不能把本轮解释为正则化总有效，也没有证明更广C网格或其他数据预算无效。

当前只含一个真实数据划分及一个synthetic数据seed，三次下游初始化不等于三个独立选择器seed。等预算无ADMM续训、独立选择器seed、更多真实benchmark及其他骨干尚未执行。[研究判读](<../研究记录 Research Record/2026-12-19 Covertype 与扩维离散 Flow.md>)
