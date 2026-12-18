# R58：固定含WD家族的分层选择结果与关闭审计

日期：2026-09-13。状态：**实验与审计完成；12个候选全部未通过选择门槛，未找到合格最小方案。独立确认B未启动，本周期关闭。**

用户在2026-09-12批准了[分层选择与条件确认计划](../../../../../research/20260920-xor-ring-thread/plans/PLAN_20260912_LEGACY_WD_MINIMALITY_AND_CONFIRMATION.md)。
原12项经验门槛保持不变；本轮没有重试训练、追加候选、替换seed、放宽判据或修改默认方法。

## 完成范围与主要结论

共享原方法Base和固定含WD的全部12个配方各完成48条，合计**624条selector、74880个训练epochs**，
零benchmark训练失败。13臂各自的基本生命周期审计与独立数据/模型重建审计均验证48个checkpoint；
[最终总账审计](../../../../../research/results/ablation/legacy_wd_family_r58_20260912/closeout_audit.json)通过，原研究线累计验收2832条。

全部一至五项改动层均无人通过。四项M23与五项M31均通过11/12条件，唯一失败是XOR真实坐标保护：
**候选22/24，小于这批Base的23/24**。不能因为只差一个坐标就放宽原规则。

全五项组合M31为局部平方、旧版默认权重初始化、隐藏dropout、平方撤缩放但保留中心化、Adam WD=.001。
它的Ring23/24（11/12完整折）改善成立；两个混合任务27/48、44/72也高于Base的13/48、21/72，
但这些收益不能抵消XOR下降。它没有成为选中的候选。

## 选择A的完整结果

每个任务2个新实例、每实例6折，n=1000、p=128；四任务分母依次24、24、48、72。
下表“完整折”按XOR、Ring、Ring+XOR、Ring+XOR+Sum排序，每项分母均为12。
“通过条件”只是原12条的描述性计数，正式判定必须12条全部通过，不按该计数挑选候选。

R=局部平方；W=旧版默认权重初始化；H=第一Mish之后dropout=.043；
U=撤去平方通道标准差缩放、保留训练折中心化；D=非gate参数（含bias）Adam耦合WD=.001，gate为0。
U必须随R出现，D在本家族固定存在，并计入改动数。

| 配方 | 改动数 | XOR /24 | Ring /24 | Ring+XOR /48 | Ring+XOR+Sum /72 | 四任务完整折 | 通过条件 /12 |
|---|---:|---:|---:|---:|---:|---|---:|
| Base | 0 | 23 | 0 | 13 | 21 | 11 / 0 / 0 / 0 | 对照 |
| M16 D | 1 | 23 | 0 | 15 | 31 | 11 / 0 / 0 / 0 | 9 |
| M17 RD | 2 | 15 | 11 | 16 | 37 | 6 / 2 / 0 / 0 | 7 |
| M18 WD | 2 | 24 | 2 | 21 | 38 | 12 / 0 / 0 / 0 | 9 |
| M20 HD | 2 | 24 | 1 | 16 | 36 | 12 / 0 / 0 / 0 | 9 |
| M19 RWD | 3 | 20 | 24 | 27 | 45 | 9 / 12 / 1 / 0 | 9 |
| M21 RHD | 3 | 19 | 13 | 19 | 36 | 8 / 4 / 0 / 0 | 7 |
| M22 WHD | 3 | 24 | 2 | 23 | 39 | 12 / 0 / 0 / 0 | 9 |
| M25 RUD | 3 | 16 | 12 | 15 | 38 | 6 / 2 / 0 / 0 | 7 |
| M23 RWHD | 4 | 22 | 23 | 26 | 42 | 11 / 11 / 1 / 0 | 11 |
| M27 RWUD | 4 | 22 | 23 | 27 | 47 | 10 / 11 / 0 / 0 | 10 |
| M29 RHUD | 4 | 19 | 13 | 19 | 37 | 8 / 3 / 0 / 0 | 7 |
| M31 RWHUD | 5 | 22 | 23 | 27 | 44 | 11 / 11 / 0 / 0 | 11 |

每个格子的精确来源及每个候选的12条布尔判定见
[冻结选择决定](../../../../../research/results/ablation/legacy_wd_family_r58_20260912/selection_decision.json)和
[总账审计中的selection_table、selection_reports、artifact_hashes](../../../../../research/results/ablation/legacy_wd_family_r58_20260912/closeout_audit.json)。
各臂目录保留config、来源快照、逐条JSONL、全部checkpoint、summary和两份审计。

## 原判据、最小性与停止规则

原门槛要求Ring至少20/24个真实坐标、8/12完整折、相对Base至少增加4个坐标；XOR至少22/24。
此外，四个任务的真实坐标数和完整折数都不得低于各自配对Base，共12项。
这批Base的XOR是23/24、11/12完整折，所以仅达到22/24下限仍不够。
M18/M20/M22虽各项恢复数不低于Base，Ring的绝对改善门槛仍失败。

按预先冻结的完整层级1、3、4、3、1个配方逐层执行，没有因某个子集失败而跳过其超集。
最终没有合格候选，`selected_mask=null`；按条件分支，没有生成或训练独立确认B。
原720条上限中，624条选择预算用完，96条B预算未使用；可选复制线性控制本轮预先省略。

结论仅是**这个固定含WD有限家族在选择A上没有通过原经验门槛的成员**。
它不证明全部24格、任意超参数或任意方法无解，不是统计非劣效检验，也不证明WD或平方信息本身必要。
不能把尚未执行的B写成“确认失败”，不能把选择结果写成独立确认结果。
R32/R53/R56原失败结论与R57发现集改善均保留，不跨数据批次拼接为配对改善。

## 实现、核验与工程成本

新家族、串行控制器及双重审计均隔离在迁移研究目录；复用原四任务循环和原`summarize`字节码，
仅通过私有全局绑定接入预先登记的配方。WD使用已有隔离实现，主方法和13个冻结来源哈希均保持不变。
默认canonical训练器仍拒绝非零WD；诊断的原始参数L2改变目标，不继承冻结零WD理论的目标等价性。

- [33项CPU测试](../../../../../research/20260920-xor-ring-thread/sources/data/legacy_wd_family_r58_tests_20260912.json)全部通过，其中11项为新家族的范围、配对、层级、预算、初始化及B入口检查。
- [36条完整120轮随机GPU核验](../../../../../research/20260920-xor-ring-thread/sources/data/legacy_wd_family_r58_gpu_verification_v2_20260912.json)全部通过：12配方各实际路径、手工输入/权重/L2梯度参考、同种子重放；完整model、三份Adam、z/u、trace和RNG逐位一致，k=2/4/6不进入训练。
- [历史seed核对](../../../../../research/20260920-xor-ring-thread/sources/data/legacy_wd_family_r58_seed_catalog_20260912.json)检查1000份含seed的保留文件、396个历史整数seed；A/B各72个seed彼此及与历史无交叠，核对时未生成benchmark数据。
- 首次GPU检查器错误地假定第一Mish位于Sequential内部。实际上它在forward中先执行，再进入以dropout为首模块的layers。首次完成14条完整随机训练，一个手工参考入口在训练前检查失败，21条未开始；修正后使用不同v2产物完整重验36条。失败源码、JSONL与[工程成本账](../../../../../research/20260920-xor-ring-thread/sources/data/legacy_wd_family_r58_gpu_failure_account_20260912.json)保留，14条额外训练不混入624条benchmark或恢复证据。最早CPU检查的一处返回元组下标错误亦记在日志步骤71。

最终总账另行独立重算全部12条件，核对完整层级、实际目录、预算、所有臂审计、源码/测试哈希及无训练重试。
来源核对和完成状态均通过，性能判定仍为不通过。

## 冻结身份与后续边界

| 文件 | SHA-256 |
|---|---|
| 主合同 `legacy_wd_family_r58_20260912.json` | `24b3dee42e0089fea1bfefb8c405af221a038647ef3451754303e5b29e7b5380` |
| `selection_decision.json` | `5afbe5fb9a0a08c6200e4bb2118096f7699138d4efeb5d769f121dcf15ac6d80` |
| `result.json` | `ec485d0f09f98d878d49ce5837ef85dd3fad1b52b64b8f3c509d8942c51a1a95` |
| `closeout_audit.json` | `d6ef6528874c9505edccdae17351cc8d6aa28efcb90c4ac8127203f74929cb9f` |

授权ID为`USER-APPROVED-WD-MINIMALITY-20260912`。协议身份保留2026-09-12，实际benchmark执行与关闭日期为2026-09-13。
完整命令、阶段结果和失败边界见[实验manifest](../../../../../research/20260920-xor-ring-thread/EXPERIMENT_MANIFEST.md)及[日志步骤71–77](../../../../../research/20260920-xor-ring-thread/sources/CURRENT_METHOD_MINIMAL_CHANGE_LOG_20260907.md)。
本周期关闭，后续没有自动训练或B候选替换；主方法、默认、原始目录、冻结运行时与既有失败记录均保留。
