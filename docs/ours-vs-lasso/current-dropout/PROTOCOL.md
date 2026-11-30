# 当前方法与跨任务验证协议

本分支当前排名方法采用有效 gate、ReLU、240 轮全程 canonical ADMM。训练时启用特征 dropout 0.6 和输入及第一隐藏层 dropout 0.04308691548552568，weight decay 为 0。线性与中心化平方支路共享同一特征掩码。结构为 32×32，C=0.003172、ρ=0.18857、Adam lr=0.002084、batch64。按最终有效幅度绝对值排名。配置选择依据为[上一轮三因素消融](../recipe-ablation-20261130/summary.json)，适用的训练入口为 [fit_current](../../../experiments/ours_vs_lasso/current_method.py)。

1. 在 128 维、512 维分别评价 XOR、Ring、Ring+XOR、Ring+XOR+Sum。N=1000，每个维度和任务独立按原维度生成，NumPy 种子 0、普通连续六折、每折按连续随机流置换列。命中预算依次为 2、2、4、6。与[原生成流程](../../../experiments/reproduce_ranking.py)相同。本轮对照使用同一份数据、初始化和批次顺序。
2. DAG 使用[历史验证](../../research/20260920-xor-ring-thread/sources/a4fa4fc9f6a7b5ef6371.md)的原始文件及列置换（default_rng(208609610+709)）、普通连续六折。用文件中的两套标注和实际大小计分，每个模型同时读出 chain Top-7 与 chain+fork Top-81。训练折标准化；两臂都保留当前平方支路。DAG 单独报告。
3. 每折比较当前配方及仅关闭 dropout 的配对对照。模型种子 0，CPU 单线程确定性训练，以第 240 轮非零 Top-K 恢复率为主。记录真列、选中列、并列范围及配对数据身份。四任务宏平均等权。512 维 XOR 复用已核验的两组六折作为配方选择数据，另外七组与 DAG 做迁移验证。合计新增 96 次、复用 12 次。每个任务/维度只有一个数据实例。
4. 原始数据与模型留在本机。运行入口 `python -B -m experiments.ours_vs_lasso.validate_current_dropout --dag <dag.npz>` 从仓库根目录启动。程序校验已保存的检查点后可续跑。上一轮本机 XOR 数据和检查点是精确复用所需输入。
