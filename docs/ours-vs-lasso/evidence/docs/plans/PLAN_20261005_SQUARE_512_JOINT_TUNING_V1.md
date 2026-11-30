# 512维平方版联合调参及新数据配对验证

ID: SQUARE-512-JOINT-TUNING-20261005-v1。
用户在讨论新512维调参方案后明确同意执行。此为新实验身份，不重开或覆盖
10月1/2/3日已关闭实验。问题：相同模型经512维开发调参后，能否改善512维
Ring/XOR，并迁移到512维混合任务？不将联合调参归因于某个单独超参。

## 固定模型与搜索规则

完整沿用当前平方版：x=2*Xraw-1后float32字面[x,x*x]；共享原特征gate，
g=s*block_Frobenius(W)，非零|g| TopK，同分按原坐标。普通线性初态、平方
通道零、s=1；32–32 ReLU，batch64，120连续epochs，warm/WD/dropout0。
Adam默认、canonical signed RatioNorm prox、isolated_numeric_candidate_v1、
连续Adam/z/u、joint_minibatch不变；无ES、调度、rho自适应、z写回或拟合缩放。
不算RF/native AUC/Top2K，不做全数据拟合，不用真值回选epoch。

仅搜索C[.001,100]、rho[.1,100]、lr[.0001,.01]，均log。
Optuna4.5.0 multivariate TPE，seed20261001，n_startup_trials8，NopPruner；
总预算24trial；与原规则一致，trial0先入队C=rho=1,lr=.005，前8组提案应与
10月2日搜索一致，其后根据新的512维开发分数顺序适应。无预算/范围/seed扩张。
当前平方trial8参数作为最终配对的incumbent；不额外强制塞入搜索或加预算。

以Ring/XOR两个独立开发任务的最终Recall@2均值选参，6折/任务，共12selector/trial。
精确同分取最早trial；不以Ring、XOR单独结果或残差等另破同分。逐任务结果同时
报告，避免宏平均掩盖退步。本规则不承诺某一任务绝不退步。开发真值只在最终
epoch训练结束后用于评分，不进入模型/初始化/梯度/callback。

## 预先指定的新数据

全部n1000,p512，使用已核验upstream生成公式；普通KFold(6,shuffle=False)，
每次只训练5/6行。原始特征按折置换。

开发data_seed：Ring2026100511，XOR2026100512，一实例/任务。
最终data_seed：Ring[2026100521,2026100531]，XOR[2026100522,2026100532]，
Ring+XOR[2026100523,2026100533]，Ring+XOR+Sum[2026100524,2026100534]。
最终两实例/任务，共48fold；K=2,2,4,6。混合任务不参与选参。

phase_index：开发0、最终1；task_index按Ring/XOR/Ring+XOR/Ring+XOR+Sum为0/1/2/3；
instance/fold从0开始。offset=phase*1000000+task*10000+instance*1000+fold；
permutation_seed=405000000+offset；model_seed=305000000+offset。
开发输入在训练前冻结；最终输入只在24trial闭合、开发独立审计通过且selection
及其SHA锁定后生成。验证所有新p512原始行与10月3日全部p512数据及新开发数据
没有重叠；旧已看过的失败数据不用于挑参或重新评估。

## 最终配对

incumbent固定C=.003171730342473674,rho=.18857002282120344,
lr=.0020843627765860726，即当前128维开发选择的平方trial8。
selected为新512维24trial的开发规则胜者。两臂共用同48个最终fold及完全相同
初态/RNG种子；参数完全相同则只跑一次并显式复用，不伪称独立两次。
最大288开发+96最终=384selector；开发数值失败trial不补预算，已完成部分单列。
报告四任务分别的Recall@K、每个实例、exact、逐折配对变化，以及混合组件恢复率。
仅最终epoch用于性能；事后分析ever/final/lost/never排名和prox相对尺度，不选checkpoint。

## 预检、保留和失败处理

复制已冻结训练/模型/数值源，记录源、配置、协议、依赖哈希。独立CPU审计器和
报告脚本也事前冻结。准备只做无任务信息随机数据预检：p512、40行、3epoch，
单位值+搜索8角点+incumbent，共10组。检查直接前向/共享gate删除、平方梯度与
学习、规范prox证书、状态和Adam设置；incumbent预检精确重现10月3日p512随机
fixture模型/optimizer/RNG/prox输入。该预检不计任务性能。

每次worker前至少2048MiB空闲即可共享外部GPU，内部worker串行；不停止其他进程。
开发canonical认证失败或非有限值：保留失败输入/状态，当前trial记FAIL计入24预算，
停止该trial剩余fold；不重跑或放宽容差。实现/来源/基础设施失败停止整轮。
最终任何失败停止，不退而选择第二名。失败记录不删。无完整开发trial则不开最终数据。

独立审计重新生成输入、重放24个Optuna提案和选参规则、重建所有完成checkpoint
的Q分数、核查每epoch证书/center/dual、Adam步数、实际kwargs、初态/RNG配对。
10月1/2/3日四个相关输出全部非缓存payload事前hash、closeout核查不变。
不修改主默认、论文、历史工作簿；不新增外部baseline训练或HPO。已有发表结果仅
作为历史参考，不能当同数据同预算的配对证据。新配对结果才能回答本轮调参增益。

输出results/ablation/square_512_joint_tuning_20261005_v1/。
runner experiments/ablation/square_512_joint_tuning_20261005/run.py。
本轮完成后关闭；无自动扩展、失败种子替换或无限后续研究。
