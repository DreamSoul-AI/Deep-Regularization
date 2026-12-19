"""Recompute paired post-warmup controls, replay checks and native Auto policies."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ARMS=('direct_ce','gaussian_endpoint_mse','discrete_posterior_ce')
LABELS=('CE','Gaussian Flow','Discrete Flow')
POLICIES=('original_auto','add_C0','add_warmup','add_both')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_score(state,support):
    scores=np.asarray(state['scores'])
    assert np.allclose(scores,np.asarray(state['A'])*np.abs(state['gate']),rtol=1e-6,atol=2e-7)
    ranks=(np.argsort(np.argsort(-scores,kind='stable'))[support]+1).tolist()
    assert ranks==state['truth_ranks']
    assert sum(v<=2 for v in ranks)==state['top2_hits']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path('.tmp/discrete-label-extended-20261219'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    protocol=read(args.input/'protocol.json')
    completed=read(args.input/'completed.json')
    assert completed['status']=='completed' and completed['paired_results']==36
    for p,digest in protocol['sources'].items():
        assert sha256(Path(p).read_bytes()).hexdigest()==digest
    records=[]
    rows=[]
    policy_rows=[]
    deployable=[]
    trace_rows=[]
    for task in ('ring','xor'):
        for fold in range(6):
            folder=args.input/f'{task}-2048-fold{fold}'
            for arm in ARMS:
                r=read(folder/f'{arm}.json')
                old_path=args.reference/f'{task}-2048-fold{fold}'/f'{arm}.json'
                assert sha256(old_path.read_bytes()).hexdigest()==r['original_json_sha256']
                old=read(old_path)
                assert old['selected_c']==r['original_c']
                warm_path=folder/f'{arm}-warm.pt'
                assert sha256(warm_path.read_bytes()).hexdigest()==r['warm_checkpoint_sha256']
                checkpoint=torch.load(warm_path,map_location='cpu',weights_only=True)
                optimizer_steps={float(v['step']) for v in checkpoint['optimizer']['state'].values()}
                assert optimizer_steps=={3000.}
                assert checkpoint['contract']==r['contract']
                del checkpoint
                # Recompute independently; do not call the producer's policy function.
                native={f'positive_{i}':c for i,c in enumerate(old['candidates'])}
                native.update(warmup=r['warm'],C0_6000=r['branches']['no_admm'])
                positive=[f'positive_{i}' for i in range(3)]
                orders=dict(original_auto=positive,add_C0=[*positive,'C0_6000'],
                            add_warmup=['warmup',*positive],add_both=['warmup',*positive,'C0_6000'])
                for policy,order in orders.items():
                    expected_name=min(order,key=lambda key:native[key]['validation_loss'])
                    actual=r['policies']['actual'][policy]
                    assert actual['name']==expected_name
                    assert actual['validation_loss']==native[expected_name]['validation_loss']
                    assert actual['top2_hits']==native[expected_name]['top2_hits']
                    assert actual['truth_ranks']==native[expected_name]['truth_ranks']
                assert r['policies']['any_five_candidate_both']==any(s['top2_hits']==2 for s in native.values())
                support=r['contract']['metadata']['support']
                stages=dict(warmup=r['warm'],C0=r['branches']['no_admm'],locked_ADMM=r['branches']['locked_admm'])
                for stage,s in stages.items():
                    check_score(s,support)
                    observations=([dict(step=0,top2_hits=r['warm']['top2_hits'])]+s['training']['trace']) if stage!='warmup' else [dict(step=0,top2_hits=s['top2_hits'])]
                    first_double=next((v['step'] for v in observations if v['top2_hits']==2),None)
                    first_drop=(next((v['step'] for v in observations if v['top2_hits']<2),None)
                                if r['warm']['top2_hits']==2 else None)
                    rows.append(dict(task=task,fold=fold,arm=arm,stage=stage,truth_ranks=s['truth_ranks'],
                                     top2_hits=s['top2_hits'],native_validation=s['validation_loss'],
                                     x_only_validation=s['x_only_validation'],old_C=r['original_c'],
                                     first_observed_double_step=first_double,first_observed_drop_step=first_drop,
                                     historical_pool_verified=r['historical_pool_verified']))
                assert r['branches']['no_admm']['training']['steps']==6000
                assert r['branches']['locked_admm']['training']['steps']==6000
                for policy,p in r['policies']['actual'].items():
                    if p['name']=='warmup':
                        model_path=warm_path
                        score_source=r['warm']
                    elif p['name']=='C0_6000':
                        model_path=folder/f'{arm}-C0.pt'
                        score_source=r['branches']['no_admm']
                    else:
                        assert int(p['name'].split('_')[-1])==old['selected_index']
                        model_path=Path(r['branches']['locked_admm']['model_reference'])
                        score_source=old['selected']
                    assert model_path.exists()
                    columns=np.argsort(-np.asarray(score_source['scores']),kind='stable')[:2].tolist()
                    permutation=r['contract']['metadata']['permutation']
                    deployable.append(dict(task=task,fold=fold,arm=arm,policy=policy,chosen=p['name'],
                                           native_validation=p['validation_loss'],model_path=model_path.as_posix(),
                                           columns_in_model_order=columns,
                                           original_columns_zero_based=[permutation[j] for j in columns],
                                           historical_pool_verified=r['historical_pool_verified'],
                                           promoted_to_default=False))
                    policy_rows.append(dict(task=task,fold=fold,arm=arm,policy=policy,chosen=p['name'],
                                            validation_loss=p['validation_loss'],truth_ranks=p['truth_ranks'],
                                            top2_hits=p['top2_hits'],historical_pool_verified=r['historical_pool_verified']))
                for branch in ('no_admm','locked_admm'):
                    trace_rows.append(dict(task=task,fold=fold,arm=arm,branch=branch,step=0,
                                           top2_hits=r['warm']['top2_hits'],truth_ranks=r['warm']['truth_ranks']))
                    for point in r['branches'][branch]['training']['trace']:
                        check_score(point,support)
                        trace_rows.append(dict(task=task,fold=fold,arm=arm,branch=branch,step=point['step'],
                                               top2_hits=point['top2_hits'],truth_ranks=point['truth_ranks']))
                records.append(r)
    write_csv(args.output/'stage-paired.csv',rows)
    write_csv(args.output/'policy-paired.csv',policy_rows)
    write_csv(args.output/'trajectories.csv',trace_rows)
    (args.output/'candidate-policy-manifest.json').write_text(json.dumps(deployable,indent=2)+'\n',encoding='utf-8')
    summary=[]
    for task in ('ring','xor'):
        for arm in ARMS:
            group=[r for r in records if r['task']==task and r['arm']==arm]
            verified=[r for r in group if r['historical_pool_verified']]
            entry=dict(task=task,arm=arm,folds=6,warm_both=sum(r['warm']['top2_hits']==2 for r in group),
                       C0_both=sum(r['branches']['no_admm']['top2_hits']==2 for r in group),
                       ADMM_both=sum(r['branches']['locked_admm']['top2_hits']==2 for r in group),
                       replay_verified=len(verified),
                       model_bitwise_equal=sum(r['branches']['locked_admm']['replay_check']['model_bitwise_equal'] for r in group),
                       no_admm_better=sum(r['branches']['no_admm']['top2_hits']>r['branches']['locked_admm']['top2_hits'] for r in group),
                       admm_better=sum(r['branches']['locked_admm']['top2_hits']>r['branches']['no_admm']['top2_hits'] for r in group),
                       policy_both={p:sum(r['policies']['actual'][p]['top2_hits']==2 for r in verified) for p in POLICIES},
                       policy_eligible=len(verified),
                       five_candidate_oracle_both=sum(r['policies']['any_five_candidate_both'] for r in verified))
            summary.append(entry)
    report=dict(rows=summary,paired_cases=36,historical_verified=sum(r['historical_pool_verified'] for r in records),
                bitwise_replays=sum(r['branches']['locked_admm']['replay_check']['model_bitwise_equal'] for r in records),
                exact_comparison_definition='per-tensor maximum absolute numeric difference equals zero; not serialized-file byte equality',
                warm_max_abs=max(max(r['reconstruction_check'][f] for f in ('gate','A','scores')) for r in records),
                model_max_abs=max(r['branches']['locked_admm']['replay_check']['model_max_abs'] for r in records))
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    steps=(0,32,256,1024,3000,6000)
    for i,task in enumerate(('ring','xor')):
        for j,arm in enumerate(ARMS):
            ax=axes[i,j]
            for branch,color,label in (('no_admm','#218aab','Continue AdamW, C=0'),('locked_admm','#c26834','Locked positive C + ADMM')):
                chosen=[r for r in trace_rows if (r['task'],r['arm'],r['branch'])==(task,arm,branch)]
                means=[sum(r['top2_hits']==2 for r in chosen if r['step']==s) for s in steps]
                ax.plot(steps,means,color=color,marker='o',label=label)
            ax.set(title=task.upper()+' | '+LABELS[j],xlabel='Steps after the shared Y warmup',
                   ylabel='Fold with both true features in Top-2',ylim=(-.2,6.2),yticks=range(7))
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Same warm model and AdamW moments | 2048 features | 6 paired Fold | fixed LR 0.001')
    fig.savefig(args.output/'postwarm-trajectories.png',dpi=160)
    fig.savefig(args.output/'postwarm-trajectories.svg')
    plt.close(fig)
    text=['# 2048维预热后配对：无ADMM、原ADMM与Auto C','',
          '本轮从同一个重建并保存的Y预热模型与AdamW状态出发，比较等预算6000步的C=0继续优化及原Auto所选正C。模型、数据、行划分、batch/时间/标签噪声、学习率和评分保持一致。C=0只关闭项目ADMM项，保留原AdamW weight decay。','',
          f'完整36组已运行；旧预热没有权重/优化器文件，因此重建并保存，原终点仅回放必要的36条所选C。历史池验证通过{report["historical_verified"]}/36，终点模型参数数值完全一致{report["bitwise_replays"]}/36，最大模型参数差{report["model_max_abs"]:.3g}。没有重新训练另72条C路径。比较采用逐张量最大绝对差，不声称两个序列化文件逐字节相同。','',
          '```mermaid','flowchart TD',
          '  A["固定原数据、seed、Fold重建预热"] --> B["保存同一模型与AdamW状态"]',
          '  B --> C["6000步 C=0：继续AdamW，无ADMM"]',
          '  B --> D["6000步：原已选C＋原ADMM"]',
          '  D --> E["逐参数核对旧终点；匹配后复用旧C候选"]',
          '  B --> F["预热模型候选"]',
          '  C --> G["候选池：只按内层验证损失选择"]',
          '  E --> G','  F --> G',
          '  G --> H["固定选择后评估Top-2；真值不参与选档"]','```','',
          '## 相同起点、相同续训预算','',
          '| 数据集 | 目标 | 预热末 | 无ADMM继续6000步 | 原选C＋ADMM 6000步 |',
          '| --- | --- | ---: | ---: | ---: |']
    for r in summary:
        text.append(f'| {r["task"].upper()} | {LABELS[ARMS.index(r["arm"])]} | {r["warm_both"]}/6 | {r["C0_both"]}/6 | {r["ADMM_both"]}/6 |')
    text.extend(['','数字为两列真值同时进入Top-2的Fold数。预热模型没有经过后续6000步，不能把它当作等训练时长的对照；真正等预算对比是后两列。','',
                 '![配对轨迹](postwarm-trajectories.png)','',
                 '曲线与主表采用同一指标：六个Fold中双真值Top-2的数量，不是单列召回率或置信区间。阶段CSV的首次双命中/退出时间，只指0、32、256、1024、3000、6000步这些已存观测点，不是精确到每一步的首次事件；未把中间的真值最佳点加入选档政策。','',
                 '## 只用验证损失的实际选档回放','',
                 '| 数据集 | 目标 | 已核配对 | 原三正C | 加C=0终点 | 加预热模型 | 两者都加 |',
                 '| --- | --- | ---: | ---: | ---: | ---: | ---: |'])
    for r in summary:
        v=r['policy_both']; n=r['policy_eligible']
        text.append(f'| {r["task"].upper()} | {LABELS[ARMS.index(r["arm"])]} | {n}/6 | {v["original_auto"]}/{n} | {v["add_C0"]}/{n} | {v["add_warmup"]}/{n} | {v["add_both"]}/{n} |')
    text.extend(['','每种政策均按相应候选的原内层验证任务损失最小项决定，不读取真值来选。加入C=0增加一次6000步试验；加入预热模型使用已有更早检查点，不增加一次完整训练，但被选模型训练时长更短。不能把这些政策称为等搜索成本或单纯改C数值的效果。历史重建不匹配的条目不计入扩展政策分母，原始配对仍完整保留。候选池扩展由前阶段问题提出，本轮沿已看过的Fold做机制诊断，不是独立种子确认。','',
                 '## Oracle仅作事后诊断','',
                 '| 数据集 | 目标 | 五候选中任一双命中 |',
                 '| --- | --- | ---: |'])
    for r in summary:
        text.append(f'| {r["task"].upper()} | {LABELS[ARMS.index(r["arm"])]} | {r["five_candidate_oracle_both"]}/{r["policy_eligible"]} |')
    text.extend(['','这个表使用真值检查候选覆盖，不是可部署成绩，未反向修改主表。当前维度与数据仍固定在原2048维、705或706条拟合行，单数据seed 0与模型seed 0的六个Fold。','',
                 '## 条件预测风险与接口','',
                 '逐阶段CSV另存原时间混合验证损失和t=0的条件预测风险。后者不给任何真实Y状态：CE使用空标签槽，离散后验CE对两个均匀源类别取平均，连续MSE对四个独立高斯源取平均（seed880）。这只是预先固定的诊断，没有用于本轮政策选档，不能跨CE与MSE比较绝对损失值，也不是已经验证的生成分布边缘似然。','',
                 '每列输入仍是7个高斯响应＋原值，乘四路局部时间基得到32通道；gate作用在原列的整块32通道，首层为65553→128，四个128宽隐藏层。A取每列128×32块的Frobenius范数，按A|g|排名。Y不可删；Z/u原更新不变。','',
                 '## 复核与限制','',
                 '[逐Fold阶段表](stage-paired.csv) · [无真值政策选档](policy-paired.csv) · [实际候选模型与选列清单](candidate-policy-manifest.json) · [逐检查点轨迹](trajectories.csv) · [复算汇总](summary.json) · [可编辑图](postwarm-trajectories.svg)。候选清单可定位所选模型和原始列号，未改变任何默认训练或选档设置。',
                 '原始输出在`.tmp/flow-postwarm-paired-20261219/`，包含全部预热模型及AdamW、C=0终点、必要回放核对、源码与数据合同和退出/资源回执。旧结果未覆盖，两个旧理论继续暂停；未重调骨干、学习率、C网格或依赖。',
                 '本轮能区分固定配方下继续优化与整条项目ADMM分支的影响，不代表所有正则强度、其他样本量或独立种子。没有进一步拆开二次项、soft threshold及动态A，因此不能指认某一个组件。最终机制判断需同时看等预算后两列和验证选档，不能单凭预热到终点的变化。'])
    (args.output/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()
