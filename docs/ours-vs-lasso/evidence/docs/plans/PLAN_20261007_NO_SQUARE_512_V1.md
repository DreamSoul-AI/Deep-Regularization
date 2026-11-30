# 512维固定参数去平方对照

ID：NO-SQUARE-512-20261007-v1。用户提出“那如果把平方项去掉呢？”，在当前Ring/XOR分别调参结果之后，执行新的固定参数配对诊断。此前所有范围继续关闭，不改写已有实验或默认版本。

## 删除的具体内容

对x=2*Xraw-1，表示从[x,x*x]变为x。使用已审计的原输入BasicMLP工厂：first_raw_weight由32×512×2变为32×512，平方权重真正不存在；不是只把平方输入清零后仍保留该权重。移除16384个平方通道权重。

仍每个原特征一个signed gate：平方版g=s*||W[:,j,:]||F；原输入版g=s*||W[:,j]||2。RatioNorm/canonical ADMM算法形式、z=g、状态策略、32–32 ReLU、batch64、120连续epoch、warm/WD/dropout0、普通线性初始化不改。只评价最终非零|g| Top2，按原坐标破同分；不增加exact/AUC成功要求。

这项删除改变模型表示、参数量和gate块几何，不能只称为训练技巧；本轮不将这些影响单独分离成平方信息的纯因果贡献。

## 固定两套参数与配对

每任务保留两套已确定配方，不再搜索：

| task/recipe | C | rho | lr |
|---|---:|---:|---:|
| Ring/current | .003171730342473674 | .18857002282120344 | .0020843627765860726 |
| Ring/selected | .0028363520326378567 | .17588423803322667 | .00021448321075448246 |
| XOR/current | .003171730342473674 | .18857002282120344 | .0020843627765860726 |
| XOR/selected | 1 | 1 | .005 |

Square参照来自`results/ablation/per_task_512_tuning_20261006_v1/{task}/final/{incumbent,selected}/`，48个已训练结果，只读复用。新训练48个raw selector：2task×2recipe×2instance×6fold。没有新trial/HPO、混合任务或其他方法训练。

数据、划分、置换、模型seed逐文件复制该父实验的final manifest：Ring[2026100631,2026100641]、XOR[2026100632,2026100642]，n1000,p512，ordinary6fold，每次只拟合5/6行。这些数据已观察过，**只能称配对诊断，不能称新独立确认**；没有使用结果回选C/rho/lr或epoch。

每个raw初始checkpoint与对应square参照核对：线性权重、gate、bias、下游参数和CPU/CUDA RNG精确匹配；square权重初始为0。初始函数和g采用原既定float32容差（forward rtol1e-5/atol1e-6，gate rtol1e-6/atol1e-7），因为块范数/矩阵核可能有舍入差异。训练轨迹不要求相同；差异就是该干预要观察的对象。

## 预检、审计与保留

输出`results/ablation/no_square_512_20261007_v1/`；runner`experiments/ablation/no_square_512_20261007/run.py`。源、依赖、固定配置、协议、输入、Square参照结果及其hash在新训练前冻结。

训练/Raw和Square模型工厂/求解器源从父实验逐字复制。原输入审计函数仅按输入/W维度调整（二维输入、列范数），容限和状态/参数校验保留；完整变更在源快照中核对。CPU预检再生成数据、核对参数和全部48个Square参照文件/状态。随后三个无任务随机p512、40行、3epoch GPU fixture（对应3个独立triplet，合计9epoch）验证初态/RNG/函数配对、direct raw forward、共享gate删除、column-Q/非有限值/证书/状态。Fixture不算任务结果。Negative audit/metadata checks不得通过错误数据/参数。

正式raw保存initial/final/Adam/RNG、120个g/z/u/prox/证书、实际kwargs、数据/配对身份及Top2。独立CPU审计重建Q=sW和Top2；校验完整epoch状态、Adam步数/设置、初态RNG与父Square相等，并重新核对48个参照。完成时复核此前七个相关历史输出的全部非缓存文件不变。历史数值/审计失败均保留有效。

一控制器、一CPU报告finalizer；内部GPU串行，外部共享仍要求>=2048MiB空闲。任何正式训练/实现/审计/基础设施失败停止整轮，保留部分完成与错误，不自动重跑、换seed、放宽容限或扩预算。没有因失败而改配方的fallback。

报告每task/recipe的Square→raw Recall@2、实例值、逐折增益/持平/损失及排名形成/保持的被动诊断。结果回答“在这两套既定参数下，直接删平方会怎样”，不是raw各自重新调参后的最优表现，也不是ADMM必要性或广泛泛化证据。完成或阻塞失败后报告并暂停heartbeat；正常进展保持安静。无默认提升、论文改写、历史工作簿或远程发布。
