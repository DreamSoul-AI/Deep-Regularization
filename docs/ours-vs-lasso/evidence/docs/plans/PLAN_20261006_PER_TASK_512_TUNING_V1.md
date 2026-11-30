# Ring与XOR各自调参：512维、Top2-only

ID：PER-TASK-512-TUNING-20261006-v1。用户明确提出“如果单独改善RING和XOR呢？我就是想看看单独靠调参能不能解决问题”。作为新范围执行，两任务各自选择C/rho/lr，不重开或改写已关闭的联合调参。

## 要回答的问题

当前同一平方模型在512维上，Ring和XOR分别以自己的开发Top2找回率引导搜索，能否仅通过C、rho、学习率改善最终Top2找回率？“两特征全找齐”仅是Recall@2=1的描述，不增加exact、AUC或预测性能成功门槛。

旧24组联合候选的只读核查：Ring单任务最高为1，最早trial3；XOR最高为1/12（trial7，Ring为0）。它被联合平均规则淘汰。这个旧候选池描述不能代替真正以XOR分数自适应搜索的新study。

## 固定模型和任务独立搜索

沿用已审计的当前平方模型、算法和训练源，后置审计沿用已验证的float64 Q重建。x=2*Xraw-1后float32[x,x*x]；每个原特征共享一个gate；g=s*block_Frobenius(W)，最终非零|g| Top2，tie按原坐标。普通线性初态、平方通道0、s=1，32–32 ReLU，batch64，120连续epochs，warm/WD/dropout0；Adam/canonical signed RatioNorm/连续状态等均固定。主读数和训练精度不改，不使用早停/真值挑epoch，不做全数据拟合。

Ring和XOR各一个独立Optuna4.5.0 study，各24trial（总48trial）。各study都沿用C[.001,100]、rho[.1,100]、lr[.0001,.01]的log搜索；multivariate TPE、seed20261001、startup8、NopPruner；trial0入队C=rho=1,lr=.005。前8组参数应与原startup一致；后续提案只收到本任务的开发分数，不接收另一任务分数。各task最终Recall@2均值最大者获选，精确同分选最早trial。无自动范围、预算或seed扩张。

开发每任务使用两个预先指定的新n1000,p512实例、每实例普通六折，共12selector/trial。旧Ring开发分数已饱和，新的两实例开发集合用于重新检验参数的适用性，绝不把看过的最终失败折转成开发数据。两套选择均完成独立开发审计并锁定之后才生成新最终数据。

## 数据与种子

开发：Ring[2026100611,2026100621]；XOR[2026100612,2026100622]。
最终：Ring[2026100631,2026100641]；XOR[2026100632,2026100642]。

沿用upstream已核验生成公式；全部n1000,p512，K2。ordinary KFold(6,shuffle=False)，每折只训练5/6行。task_index Ring=0/XOR=1；phase_index开发0/最终1；instance/fold从0开始。
offset=phase*1000000+task*10000+instance*1000+fold；permutation_seed=405000000+offset；model_seed=305000000+offset。初态种子规则固定，两最终臂匹配；新的独立性来自新数据实例。

新开发4000行与之前512维的18000行（10月3日8000、上一开发2000、上一最终8000）及各新实例之间无重叠。最终4000行须与旧18000和全部新开发4000行无重叠；开发/最终均独立再生成核查。

## 最终配对与预算

每任务获选参数与当前平方trial8参数C=.003171730342473674,rho=.18857002282120344,lr=.0020843627765860726配对，在相同新数据、划分、置换、初态/RNG上评估。每task两新实例六折=12fold，两臂最多24selector；参数完全相同则显式复用一臂。

最大576开发（2task*24trial*12fold）+48最终=624新selector。总trial是48，不是624。旧任务checkpoint不复用为本轮任务结果，因为数据不同；不训练混合任务和外部方法。只报告本task最终epoch120的Recall@2及逐折配对差异，exact和排名曲线仅补充诊断。

## 冻结、检查和失败处理

输出`results/ablation/per_task_512_tuning_20261006_v1/`；两个任务子目录ring/xor；runner`experiments/ablation/per_task_512_tuning_20261006/run.py`。

训练/模型/求解器的源和后置精度审计从已完成范围逐字复制，依赖/source/config/protocol/inputs及runner/auditor/report源在新训练前hash冻结。CPU预检核查前8组proposal、评分仅含指定task、数据/划分/初态种子和冻结源身份。新runner不改变GPU模型/训练实现，不增加无任务训练fixture。原完整预检和384正式结果的审计是复用实现证据，不冒充本轮结果。

独立审计重放每task的全部24个提案和选择规则、重建Q-Top2、数据、checkpoint、每轮证书/center/dual/Adam设置，以及最终初态/RNG配对。此前六个相关输出（10月1/2/3、10月5停止目录、10月6续接完成目录）的非缓存文件保留不变；每个历史失败保持有效。本文和新入口仅授权当前新范围，不授权默认提升或论文改写。

内部worker串行；外部GPU可共享，启动前需>=2048MiB空闲。一个控制器和一个CPU finalizer，启动标记禁止重复/自动重启。开发真实数值失败消耗该task的一个trial并停止剩余fold、不补预算或重跑；任何实现/基础设施失败或最终失败停止整轮，保存错误。不把失败的task换成另一获选参数作为fallback。

按本轮有限搜索解释结果；即使未恢复，也不能证明所有超参调整或模型类别均无效。仅固定模型下的C/rho/lr适配，不是单参数因果或ADMM优越性。两实例中的六折训练集重叠，不当12个独立实例做显著性推断。完成或阻塞失败后报告并暂停原heartbeat；正常进展保持安静。
