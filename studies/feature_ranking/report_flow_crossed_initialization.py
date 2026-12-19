"""Complete crossed-study report contract, preflight-only unless --execute."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

from . import flow_crossed_data as contract


def csv_file(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def score_check(state,support):
    scores=state['scores']
    assert len(scores)==2048 and all(math.isfinite(v) for v in scores)
    assert all(math.isclose(s,a*abs(g),rel_tol=1e-6,abs_tol=2e-7) for s,a,g in zip(scores,state['A'],state['gate']))
    ranks={j:i+1 for i,j in enumerate(sorted(range(2048),key=lambda j:(-scores[j],j)))}
    actual=[ranks[j] for j in support]
    assert actual==state['truth_ranks'] and sum(v<=2 for v in actual)==state['top2_hits']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('.tmp/flow-crossed-init-plan-20261219'))
    p.add_argument('--training-output',type=Path)
    p.add_argument('--diagnostic-output',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    jobs,cases,locks=contract.load_plan(args.plan)
    args.output.mkdir(parents=True,exist_ok=True)
    pre=dict(status='preflight_only',report_has_actual_new_results=False,required_selectors=324,required_states=972,
             expected_init_data_cells=9,source_sha256=contract.digest(Path(__file__)))
    (args.output/'preflight.json').write_text(json.dumps(pre,indent=2),encoding='utf-8')
    if not args.execute:
        print(json.dumps(pre));return
    if args.training_output is None or args.diagnostic_output is None:raise RuntimeError('Complete training and diagnostic outputs required')
    trained=contract.read(args.training_output/'completed.json');diagnosed=contract.read(args.diagnostic_output/'completed.json')
    assert trained['status']=='completed' and trained['selectors']==324
    assert diagnosed['status']=='completed' and diagnosed['states']==972
    diag={}
    for item in diagnosed['index']:
        path=Path(item['path']);assert contract.digest(path)==item['sha256']
        r=contract.read(path)
        if r['status']=='reused':
            assert contract.digest(r['reference'])==r['reference_sha256']
            raw=contract.read(r['reference'])
        else:raw=r
        key=(r['task'],r['data_seed'],r['initialization_seed'],r['fold'],r['arm'],r['stage'])
        assert key not in diag;diag[key]=raw
    assert len(diag)==972
    # Existing independent-of-producer arithmetic for the accepted criterion.
    import torch
    torch.set_num_threads(1)
    from .report_flow_label_permutations import criterion
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[];candidate_rows=[];blocks=defaultdict(list);input_hashes={}
    for job in jobs:
        index=contract.read(contract.index_path(args.training_output,job))
        assert contract.digest(index['result'])==index['result_sha256']
        r=contract.read(index['result']);meta=cases[job['case']]
        d,i,f=int(job['data_seed']),int(job['initialization_seed']),int(job['fold'])
        assert r['metadata']==meta and r['model_seed']==i
        candidates=r['candidates'];assert len(candidates)==3 and all(c['c']>0 and math.isfinite(c['validation_loss']) for c in candidates)
        chosen=min(range(3),key=lambda n:candidates[n]['validation_loss'])
        assert r['selected_c']==candidates[chosen]['c']==r['short']['c']==r['long']['c']
        candidate_rows.append(dict(task=job['task'],data_seed=d,initialization_seed=i,fold=f,arm=job['arm'],
                                   selected_c=r['selected_c'],selected_index=chosen,
                                   candidate_rank_coverage=int(any(c['top2_hits']==2 for c in candidates)),
                                   selected_rank_hit=int(r['short']['top2_hits']==2),
                                   candidate_predictive_oracle='unavailable for unsaved diagonal candidates'))
        for stage in ('warm','short','long'):
            state=r[stage];score_check(state,meta['support'])
            raw=diag[job['task'],d,i,f,job['arm'],stage]
            assert raw['metadata']==meta and raw['truth_ranks']==state['truth_ranks'] and raw['top2_hits']==state['top2_hits']
            assert raw['checkpoint_sha256']==index['checkpoint_sha256'][stage]
            actual=(raw['test_x_sha256'],raw['test_y_sha256'],raw['test_rows'])
            if job['case'] not in input_hashes:input_hashes[job['case']]=actual
            assert input_hashes[job['case']]==actual
            for regime,values in raw['results'].items():
                effects=values['effects'];lock=locks[job['case']]
                assert effects['truth_1']['columns']==meta['support'][:1] and effects['truth_2']['columns']==meta['support'][1:]
                assert effects['truth_pair']['columns']==meta['support']
                assert effects['fixed_noise_pair']['columns']==lock['common_high_noise_positions']
                for n,pair in enumerate(contract.noise_pairs(meta,lock)):
                    assert effects[f'random_pair_{n}']['columns']==pair
                checked={k:criterion(values['effects'],k,values['baseline_loss']) for k in ('truth_1','truth_2','truth_pair')}
                for name,result in checked.items():
                    for field,value in result.items():
                        saved=values['criteria'][name][field]
                        if isinstance(value,float):assert math.isclose(value,saved,rel_tol=1e-10,abs_tol=1e-10)
                        else:assert value==saved
                clear=all(c['clear'] for c in checked.values());assert clear==values['both_clear']
                row=dict(task=job['task'],data_seed=d,initialization_seed=i,fold=f,arm=job['arm'],stage=stage,regime=regime,
                         rank1=state['truth_ranks'][0],rank2=state['truth_ranks'][1],both_top2=int(state['top2_hits']==2),
                         both_clear=int(clear),positive_but_missed=int(clear and state['top2_hits']!=2),
                         baseline_loss=values['baseline_loss'],pair_excess=checked['truth_pair']['excess'])
                rows.append(row);blocks[job['task'],d,i,job['arm'],stage,regime].append(row)
    assert len(rows)==1944 and len(candidate_rows)==324 and len(input_hashes)==36
    cells=[]
    for key,values in blocks.items():
        assert len(values)==6
        t,d,i,a,s,g=key
        cells.append(dict(task=t,data_seed=d,initialization_seed=i,arm=a,stage=s,regime=g,
                          folds=6,both_top2=sum(v['both_top2'] for v in values),both_clear=sum(v['both_clear'] for v in values),
                          positive_but_missed=sum(v['positive_but_missed'] for v in values)))
    sensitivity=[]
    for task in ('ring','xor'):
        for d in range(3):
            for fold in range(6):
                for arm in ('direct_ce','gaussian_endpoint_mse','discrete_posterior_ce'):
                    for stage in ('warm','short','long'):
                        values=[r for r in rows if (r['task'],r['data_seed'],r['fold'],r['arm'],r['stage'],r['regime'])==(task,d,fold,arm,stage,'x_only_t0')]
                        assert len(values)==3
                        n=sum(v['both_clear'] for v in values)
                        sensitivity.append(dict(task=task,data_seed=d,fold=fold,arm=arm,stage=stage,initializations_positive=n,
                                                group='all' if n==3 else 'none' if n==0 else 'initialization_sensitive'))
    csv_file(args.output/'per-fold.csv',rows);csv_file(args.output/'nine-cell-summary.csv',cells)
    csv_file(args.output/'candidate-selection.csv',candidate_rows);csv_file(args.output/'initialization-sensitivity.csv',sensitivity)
    transitions=[]
    selected={(r['task'],r['data_seed'],r['initialization_seed'],r['fold'],r['arm'],r['stage'],r['regime']):r for r in rows}
    for job in jobs:
        for regime in ('native','x_only_t0'):
            base=(job['task'],int(job['data_seed']),int(job['initialization_seed']),int(job['fold']),job['arm'])
            stages={s:selected[(*base,s,regime)] for s in ('warm','short','long')}
            transitions.append(dict(task=base[0],data_seed=base[1],initialization_seed=base[2],fold=base[3],arm=base[4],regime=regime,
                                    warm_clear=stages['warm']['both_clear'],short_clear=stages['short']['both_clear'],long_clear=stages['long']['both_clear'],
                                    warm_hit=stages['warm']['both_top2'],short_hit=stages['short']['both_top2'],long_hit=stages['long']['both_top2']))
    assert len(transitions)==648
    csv_file(args.output/'stage-transitions.csv',transitions)
    arms=('direct_ce','gaussian_endpoint_mse','discrete_posterior_ce')
    labels=('CE','Continuous Flow','Discrete Flow')
    for metric in ('both_top2','both_clear'):
        fig,axes=plt.subplots(2,3,figsize=(10,6),sharex=True,sharey=True)
        for ti,task in enumerate(('ring','xor')):
            for ai,arm in enumerate(arms):
                matrix=[[next(c[metric] for c in cells if (c['task'],c['data_seed'],c['initialization_seed'],c['arm'],c['stage'],c['regime'])==(task,d,i,arm,'long','x_only_t0')) for i in range(3)] for d in range(3)]
                ax=axes[ti,ai];ax.imshow(matrix,vmin=0,vmax=6,cmap='Blues')
                for d in range(3):
                    for i in range(3):ax.text(i,d,f'{matrix[d][i]}/6',ha='center',va='center',color='white' if matrix[d][i]>=4 else 'black')
                ax.set(title=f'{task.upper()} / {labels[ai]}',xticks=range(3),yticks=range(3),xlabel='Initialization seed')
        axes[0,0].set_ylabel('Data seed');axes[1,0].set_ylabel('Data seed')
        fig.suptitle(f'2048 features / 12000 optimizer steps / {metric}',fontsize=11);fig.tight_layout()
        for ext in ('svg','png'):fig.savefig(args.output/f'{metric}.{ext}',dpi=160)
        plt.close(fig)
    summary=dict(status='verified',selectors=324,states=972,condition_rows=1944,cells=cells,
                 independence='three data seeds crossed with three initialization values; overlapping Folds')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    text=['# 数据与初始化完整交叉结果','',
          '同一原数据／Fold内只换初始化。三种初始化值与三份数据完整交叉，不能当作54个独立数据集。C各自按原Auto选，6000步锁C续训至12000；原A|g|排名不改。',
          '', '![原Top-2九格](both_top2.png)','', '![双列收益九格](both_clear.png)','',
          '[逐Fold及阶段](per-fold.csv) · [阶段转移](stage-transitions.csv) · [所有九格](nine-cell-summary.csv) · [同数据初始化反转](initialization-sensitivity.csv) · [C选择与候选覆盖](candidate-selection.csv) · [完整汇总](summary.json)',
          '', '双列收益沿原固定外层输入干预与预定噪声余量判据；不等于完整生成准确率。未保存的原对角未选C权重不能补成预测收益oracle。t=0与原生目标分列，不能用带真实Y_t的损失替代仅凭X的分类成绩。']
    (args.output/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='verified',selectors=324,states=972,rows=1944)))


if __name__=='__main__':main()
