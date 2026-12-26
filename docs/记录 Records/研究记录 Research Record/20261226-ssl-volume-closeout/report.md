# 2048维单轮合成扩样：排名结果

状态：partial；完成 460/864 候选、153/288 条件。三数据seed各六Fold，seed与模型初始化耦合。

其中 46 候选经数学合同、数据身份及逐文件哈希核对后复用；仅显存缓存回收实现变化，训练方法与预算不变。成本CSV是各候选搜索耗时，不含共同预热、生成及失败/核验开销。

C只按终点真实内层原生损失选择；不按真值挑C或挑早期最佳。Flow置信适配为冻结教师，CE参考为动态伪标签表格适配；不是原版图像FixMatch复现。

| 方法 | Ring 双真值Top-2 | XOR 双真值Top-2 |
| --- | ---: | ---: |
| Flow original | 6/12 | 0/8 |
| Flow real replay | 5/12 | 0/7 |
| Flow raw 4n | 2/12 | 0/7 |
| Flow raw 16n | 1/12 | 1/7 |
| Flow confidence 4n | 10/12 | 0/7 |
| Flow confidence 16n | 9/12 | 0/7 |
| CE original | 4/12 | 0/7 |
| CE FixMatch 16n | 5/12 | 0/7 |

分母不足18表示缺格，不作为完整阶段结论。每Fold名次与所选C在[rankings.csv](rankings.csv)，访问/接受量在[costs-and-effective-volume.csv](costs-and-effective-volume.csv)。

仅X预测与去噪验证损失分列；外层仅评价，不参与训练、教师或C选择。生成池标签一致性用已知真值公式事后诊断，未反馈训练。最终模型/Z/u保留，未保留各候选终点优化器；中间点保存完整逐列评分，未保存全部中间权重。

以下图仅使用八条件均已完成的共同Fold；未跑任务留空，不按零分绘制。

![训练中的真值排名](rank-trajectories.png)

![扩样量与排名](volume-effects.png)

![实际访问与接受的合成行](effective-volume.png)
