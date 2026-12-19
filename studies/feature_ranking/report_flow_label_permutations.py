"""Recompute frozen-checkpoint permutation evidence independently of its producer."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean,stdev

import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ARMS=('direct_ce','gaussian_endpoint_mse','discrete_posterior_ce')
LABELS=dict(zip(ARMS,('CE','Continuous Flow','Discrete Flow')))
STAGES=('warm','short','long')


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def criterion(effects,key,baseline):
    controls=([k for k in effects if 'noise_' in k and not k.endswith('pair')] if key!='truth_pair'
              else [k for k in effects if 'noise_pair' in k or k.startswith('random_pair')])
    worst=max(controls,key=lambda k:abs(mean(effects[k]['loss_delta_by_permutation'])))
    truth=effects[key]['loss_delta_by_permutation'];noise=effects[worst]['loss_delta_by_permutation']
    assert len(truth)==len(noise)==8 and all(math.isfinite(v) for v in truth+noise)
    sign=1 if mean(noise)>=0 else -1
    paired=[a-sign*b for a,b in zip(truth,noise)]
    se=stdev(paired)/math.sqrt(8)
    floor=max(.01*abs(baseline),2*se,1e-5)
    return dict(truth_delta=mean(truth),noise_envelope=abs(mean(noise)),worst_control=worst,
                excess=mean(paired),paired_mc_se=se,required_margin=floor,clear=mean(paired)>floor)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reference',type=Path,default=Path('.tmp/flow-seeds-duration-2048-20261219'))
    args=p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    completion=read(args.input/'completed.json')
    assert completion['models']==162 and completion['status']=='completed' and not completion['failures']
    assert read(args.input.parent/'exit.json')['exit_code']==0
    protocol=read(args.input/'protocol.json')
    assert digest(Path('studies/feature_ranking/diagnose_flow_label_permutations.py'))==protocol['source_sha256']
    assert digest(args.reference/'protocol.json')==protocol['input_protocol_sha256']
    assert read(args.input/'self-checks.json')['status']=='passed'
    rows=[];effects_rows=[];manifests=[];identities={};controls={};missed_columns=[]
    for seed in range(3):
        for fold in range(6):
            for arm in ARMS:
                original_path=args.reference/f'seed{seed}-xor-2048-fold{fold}'/f'{arm}.json'
                original=read(original_path)
                for stage in STAGES:
                    path=args.input/f'seed{seed}-fold{fold}-{arm}-{stage}.json'
                    r=read(path)
                    assert (r['seed'],r['fold'],r['arm'],r['stage'])==(seed,fold,arm,stage)
                    assert r['metadata']==original['metadata']
                    assert r['source_json_sha256']==digest(original_path)
                    cp=Path(r['checkpoint']);assert digest(cp)==r['checkpoint_sha256']
                    assert r['truth_ranks']==original[stage]['truth_ranks'] and r['top2_hits']==original[stage]['top2_hits']
                    assert r['test_rows'] in (166,167)
                    identity=(r['test_x_sha256'],r['test_y_sha256'],r['test_rows'])
                    key=seed,fold
                    if key not in identities:identities[key]=identity
                    assert identity==identities[key]
                    fixed=(r['fixed_noise'],r['random_pairs'])
                    if key not in controls:controls[key]=fixed
                    assert controls[key]==fixed
                    truth=r['metadata']['support']
                    assert all(j not in truth for pair in [r['fixed_noise'],r['current_noise'],*r['random_pairs']] for j in pair)
                    for regime,values in r['results'].items():
                        assert regime in ('native','x_only_t0')
                        assert len(values['effects'])==17
                        c={k:criterion(values['effects'],k,values['baseline_loss']) for k in ('truth_1','truth_2','truth_pair')}
                        for name,expected in c.items():
                            for field,v in expected.items():
                                actual=values['criteria'][name][field]
                                if isinstance(v,float):assert math.isclose(v,actual,rel_tol=1e-10,abs_tol=1e-10)
                                else:assert actual==v
                        both=all(v['clear'] for v in c.values());assert both==values['both_clear']
                        hit=r['top2_hits']==2
                        group=('positive_and_ranked' if hit else 'positive_but_missed') if both else 'not_clear_both'
                        row=dict(seed=seed,fold=fold,arm=arm,stage=stage,regime=regime,test_rows=r['test_rows'],
                                 truth_rank_1=r['truth_ranks'][0],truth_rank_2=r['truth_ranks'][1],
                                 both_top2=int(hit),both_clear=int(both),group=group,
                                 baseline_loss=values['baseline_loss'],
                                 truth1_delta=c['truth_1']['truth_delta'],truth2_delta=c['truth_2']['truth_delta'],
                                 truth_pair_delta=c['truth_pair']['truth_delta'],noise_pair_envelope=c['truth_pair']['noise_envelope'],
                                 pair_excess=c['truth_pair']['excess'],pair_required=c['truth_pair']['required_margin'],
                                 single1_clear=int(c['truth_1']['clear']),single2_clear=int(c['truth_2']['clear']),
                                 pair_clear=int(c['truth_pair']['clear']),truth_pair_output_rms=values['effects']['truth_pair']['output_rms'],
                                 cached_full_max_abs=r['cached_full_max_abs'],checkpoint_sha256=r['checkpoint_sha256'])
                        rows.append(row)
                        if regime=='x_only_t0' and both and not hit:
                            state=original[stage]
                            order=sorted(range(len(state['scores'])),key=lambda j:(-state['scores'][j],j))
                            rank={j:i+1 for i,j in enumerate(order)}
                            for role,columns in (('truth',truth),('highest_noise',r['current_noise'])):
                                for j in columns:
                                    missed_columns.append(dict(seed=seed,fold=fold,arm=arm,stage=stage,role=role,
                                                               original_feature=r['metadata']['permutation'][j]+1,
                                                               rank=rank[j],gate=state['gate'][j],A=state['A'][j],
                                                               original_score=state['scores'][j]))
                        for name,item in values['effects'].items():
                            effects_rows.append(dict(seed=seed,fold=fold,arm=arm,stage=stage,regime=regime,
                                                     intervention=name,original_features=json.dumps([r['metadata']['permutation'][j]+1 for j in item['columns']]),
                                                     mean_loss_delta=mean(item['loss_delta_by_permutation']),output_rms=item['output_rms']))
                    manifests.append(dict(path=path.name,sha256=digest(path),checkpoint=r['checkpoint'],checkpoint_sha256=r['checkpoint_sha256']))
    assert len(rows)==324 and len(manifests)==162 and len(identities)==18
    summary=[]
    for regime in ('x_only_t0','native'):
        for arm in ARMS:
            for stage in STAGES:
                block=[r for r in rows if (r['regime'],r['arm'],r['stage'])==(regime,arm,stage)]
                assert len(block)==18
                summary.append(dict(regime=regime,arm=arm,stage=stage,folds=18,
                                    both_top2=sum(r['both_top2'] for r in block),both_clear=sum(r['both_clear'] for r in block),
                                    positive_but_missed=sum(r['group']=='positive_but_missed' for r in block),
                                    positive_and_ranked=sum(r['group']=='positive_and_ranked' for r in block),
                                    not_clear_both=sum(r['group']=='not_clear_both' for r in block),
                                    pair_only=sum(r['pair_clear'] and not r['both_clear'] for r in block)))
    write_csv(args.output/'per-fold.csv',rows)
    write_csv(args.output/'interventions.csv',effects_rows)
    write_csv(args.output/'summary.csv',summary)
    write_csv(args.output/'source-manifest.csv',manifests)
    if missed_columns:write_csv(args.output/'positive-but-missed-columns.csv',missed_columns)
    result=dict(status='verified',checkpoints=162,regime_results=324,data_folds=18,failed=[],
                maximum_cached_full_error=max(r['cached_full_max_abs'] for r in rows),summary=summary)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

    fig,axes=plt.subplots(1,3,figsize=(11,3.5),sharey=True)
    for ax,arm in zip(axes,ARMS):
        block=[r for r in summary if r['regime']=='x_only_t0' and r['arm']==arm]
        ax.plot([0,6000,12000],[r['both_clear'] for r in block],marker='o',label='Both features: positive use')
        ax.plot([0,6000,12000],[r['both_top2'] for r in block],marker='s',linestyle='--',label='Both features: Top-2')
        ax.set(title=LABELS[arm],xlabel='Post-warmup optimizer steps',xticks=[0,6000,12000],ylim=(-.5,18.5))
        ax.set_yticks(range(0,19,3));ax.grid(alpha=.2)
    axes[0].set_ylabel('Paired Folds / 18');axes[-1].legend(fontsize=7)
    fig.suptitle('XOR / 2048 features: t=0 input-permutation diagnosis',fontsize=11)
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(args.output/f'truth-use-vs-ranking.{ext}',dpi=160)
    plt.close(fig)
    text=['# XOR：模型是否利用真值，以及排名是否漏选','',
          '这是既有2048维XOR检查点的前向干预诊断，没有训练、改C或换评分。三seed×六Fold、三目标、预热末／6000／12000步共162个状态，全部通过；两种输入条件分别报告。',
          '', '主表在t=0不给模型任何真实Y输入：连续使用四个独立高斯源，离散对两个均匀源类别平均，CE标签槽为零。Y仅用于计算误差。所有外层测试行（166/167）完整使用，未用于选C。本诊断不是完整生成采样的分类准确率。',
          '', '| 目标 | 时点 | 原Top-2 | 双列明确正收益 | 有正收益但漏排 | 未检出明确双列收益 |',
          '| --- | --- | ---: | ---: | ---: | ---: |']
    for r in summary:
        if r['regime']!='x_only_t0':continue
        text.append(f"| {LABELS[r['arm']]} | {r['stage']} | {r['both_top2']}/18 | {r['both_clear']}/18 | {r['positive_but_missed']}/18 | {r['not_clear_both']}/18 |")
    text+=['','![真值收益与原排名](truth-use-vs-ranking.png)','',
           '“双列明确正收益”须真值对、两列分别打乱的误差增量均超过匹配噪声上界，并超过预先锁定的1%原误差、两倍配对置换标准误、1e-5的最大余量。原A|g|排名和Top-2未修改。没有通过该操作性判据不代表函数完全不连接真值，也不证明任务不可学习。',
           '正收益是相对同一模型打乱输入之后的误差，不代表该模型的绝对分类误差已经达标，也不等同于完整生成质量。',
           '', '## 原生目标对照','',
           '原生条件保留与既有验证相同的四组随机t和带噪／离散Y_t，每次干预只改变X。这里看误差响应，不能当作仅凭X的分类成绩；不同目标的损失单位不直接比较。',
           '', '| 目标 | 时点 | 双列明确正收益 | 有正收益但漏排 |',
           '| --- | --- | ---: | ---: |']
    for r in summary:
        if r['regime']=='native':text.append(f"| {LABELS[r['arm']]} | {r['stage']} | {r['both_clear']}/18 | {r['positive_but_missed']}/18 |")
    text+=['', '## 对照与可复核范围','',
           '共同噪声锚点为每Fold的CE预热末最高分两列噪声，跨模型和时点固定；还包括当前状态的高分噪声对及八个固定随机噪声对。真值与噪声均用八个相同行置换。成对共同打乱保留两列相互关系，破坏其与Y的行对应；单列干预另列。',
           '缓存首层投影只节省重复计算：局部时间基仍按原样本的t乘上置换后的X响应，不能把不同t下的整段基向量直接互换。全部测试行、干预与draw使用缓存计算；完整前向比对的范围是每状态、两种条件各自的首个draw、前8行、原预测及真值对第一次置换。其余行／干预／置换／draw没有逐一再跑完整前向。输入和gate不变。',
           f"全量独立复算324个条件的置换数组和判据；缓存/完整前向最大绝对差{result['maximum_cached_full_error']:.6g}，失败清单为空。原始逐置换数组、完整元信息和哈希保留在本地`.tmp/flow-xor-label-permutation-20261219/run/`。",
           '', '[逐Fold指标与分组](per-fold.csv) · [全部干预均值及原始列号](interventions.csv) · [汇总](summary.json) · [原始JSON与检查点哈希](source-manifest.csv)',
           '', '此判据只描述固定模型、固定测试样本和预先固定扰动的预测收益；标准误反映置换随机性，不是18个独立数据集的显著性。当前研究用过的外层诊断不再视为后续选方法的独立确认集。']
    if missed_columns:text+=['','[有预测收益但漏排名的原始gate、A、分数和高分噪声列](positive-but-missed-columns.csv)']
    (args.output/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
