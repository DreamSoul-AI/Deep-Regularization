# 平方版联合调参：事前协议

ID: SQUARE-JOINT-TUNING-20261002-v1。用户明确同意给平方版联合调参。
保留已完成 raw 调参和固定参数平方诊断，不重选旧最终实例上的结果。

## 唯一新增搜索与不变部分

仅联合搜索全程恒定 C∈[.001,100]、rho∈[.1,100]、lr∈[.0001,.01]，均为 log。
Optuna4.5.0，multivariate TPE，seed20261001，n_startup_trials8，NopPruner；
24 trial，trial0仍为 C=rho=1、lr=.005，与raw搜索规则一致。随机起始建议
使用同一种子，因此原选中配置自然是第3号候选；不另加候选或扩张预算。
以12个开发折的最终Recall@2均值选参，精确同分取最早trial，不用其他指标破同分。
完整执行24次；不得看到满分就提前结束或者追加搜索。

平方表示逐项沿用TUNED-SQUARE-20261002-v1：固定x=2*Xraw-1后取[x,x*x]，
float32，无中心化/标准化/交叉项，原特征共用gate；g=s*block Frobenius norm，
Top2仅在128个原特征上取非零|g|，同分按原坐标。32–32 ReLU，普通同seed线性
初态、平方通道0、s=1。batch64，warm/WD/dropout0，120连续epoch，Adam，
原canonical signed prox、RatioNorm及z=g不变。无ES、调度、重启、gate写回。
不计算RF、原网络AUC或Top4。batch及epoch数不搜索，不按真值选择checkpoint。

## 开发数据与新的最终数据

开发直接复制10月1日的Ring20261011、XOR20261012两个实例及12份npz：
数组、普通KFold(6,shuffle=False)、置换、模型seed全部不变。
开发真值仅供训练结束后选参评分，不进入模型、梯度或callback。
这是已知支持的合成开发调参，不是未知支持真实数据的通用调参法。

最终为预定的新实例：Ring [2026100211,2026100221]；XOR [2026100212,2026100222]。
每个1000×128，2个实例/任务，普通6折/实例，每次只拟合5/6行。
最终数据在24trial完成、开发审计通过且selection.json及其SHA写定后才生成。
检查与原始开发及所有已看过的10月1日最终原始行完全不重叠。
新的final phase_index=2；开发phase_index=0。
permutation_seed=91261001+phase_index*10000+instance*100+task*1000+fold；
model_seed=51966+phase_index*100000+instance*10000+task*5000+1009*(fold+1)。
task Ring0/XOR1；instance/fold从0开始。每个配置共享相同的初态与随机流边界。

最终只比较两个平方臂：

- incumbent：C=.0030059688285705654、rho=.29101509506398、lr=.0010856976935865845；
  即上一轮平方直接沿用的raw开发选择。
- selected：本轮24trial的预定开发规则选出者。

两臂在相同24个新最终折上配对；若完全同参数则只执行一次并显式复用。
不额外跑第三个raw臂，不把旧raw在另一批数据的结果当新配对比较。
最大288条开发+48条最终=336条新selector，单GPU串行，不补数值失败trial预算。
最终不重选、不换seed、不回看旧失败折做定向修复。

## 实现、来源与停止条件

源从已冻结raw调参和平方诊断复制到独立输出，保留依赖版本/源码哈希。
训练器不改，仅绑定已验证的平方ReLU模型和字面平方变换。
随机数据预检覆盖单位值和搜索8角点，每配置3epoch；另用旧参数3epoch精确
复现已完成平方fixture的最终状态，合计30epoch，不作为任务性能证据。
预检检查共享gate/平方权重可学习；正式训练保存完整初态、终态、优化器、
每epoch g/z/u、prox中心和证书、resolved kwargs、输入hash及seed。
块Q重建Top2、120证书、center/dual恒等式、Adam步数、各trial初态/RNG配对均审计。
独立重放Optuna建议、重生成输入、重算trial分数和选择、复核所有保存终态。

开发canonical认证失败或非有限值：标FAIL、保留输入/失败状态和已完成折，计入24次，
停止该trial其余折，不改变容差/seed/范围；实现/来源/基础设施失败停止整个实验。
最终任何失败停止，不改选第二名。无完整开发trial则不打开最终数据。
GPU工作串行，启动前检查外部Python GPU占用；占用时等待，不停止其他项目进程。
两份旧实验所有非缓存payload事前hash并在closeout核对不变。

输出results/ablation/square_joint_tuning_20261002_v1/；
runner experiments/ablation/square_joint_tuning_20261002/run.py。
本轮是有限预算的平方参数选择与新实例验证；不证明全局最优、ADMM必要性、
某个单独超参因果作用或外部方法优势，不更改历史失败决策、默认、论文、主xlsx。
