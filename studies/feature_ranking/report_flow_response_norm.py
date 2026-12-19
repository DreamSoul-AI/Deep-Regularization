"""Verify and summarize the same-checkpoint Frobenius/RMS ranking comparison."""
import argparse
import csv
from pathlib import Path
from statistics import median

import torch
import numpy as np
from scipy.stats import spearmanr

from . import compare_flow_response_norm as run

SCORES = ('gate','effective','rms_gate','a_only','rms_only')
LABELS = ('gate','A × gate','响应 RMS × gate','仅 A','仅响应 RMS')


def collect(root):
    manifest = root/'manifest.json'
    meta = run.base.read(manifest)
    assert meta == run.protocol()
    stamp = run.base.stamp(manifest)
    rows, agreements = [], []
    for name,dim,case,_,_,identity in run.paired.cases():
        path = root/f'{name}-response.json'
        ref = meta['references'][name]
        parent = Path(ref['path'])
        assert run.base.stamp(parent)==ref['sha256']
        original = run.base.read(parent)
        raw = run.base.read(path)
        assert raw['dim']==dim and raw['identity']==identity and raw['reference']==ref['sha256']
        assert raw['manifest_sha256']==stamp
        for stage in ('warm','final'):
            data = raw[stage]
            previous = original[stage]
            assert data['a']==previous['a'] and data['gate']==previous['gate']
            assert data['effective']==previous['effective'] and data['train_rows']==705
            a, g, rms = [np.array(data[k]) for k in ('a','g','rms')]
            assert all(v.shape==(2048,) and np.isfinite(v).all() and (v>=0).all() for v in (a,g,rms))
            values = dict(gate=g,effective=g*a,rms_gate=g*rms,a_only=a,rms_only=rms)
            for key in SCORES:
                scored = data[key]
                np.testing.assert_allclose(scored['scores'],values[key],rtol=1e-6)
                assert run.paired.ranking(np.array(scored['scores']),case['permutation'])==scored
                x1,x2=scored['truth_ranks']
                rows.append(dict(**identity,stage=stage,score=key,x1=x1,x2=x2,hit=int(max(x1,x2)<=2),
                                 top2=' '.join(map(str,scored['top2_features'])),
                                 source=path.as_posix(),sha256=run.base.stamp(path)))
            agreements.append(dict(**identity,stage=stage,
                                   spearman_a_rms=float(spearmanr(a,rms).statistic),
                                   spearman_gate_products=float(spearmanr(a*g,rms*g).statistic),
                                   top2_overlap=len(set(data['effective']['top2_features'])&
                                                    set(data['rms_gate']['top2_features']))))
    assert len(rows)==120 and len(agreements)==24 and len(list(root.glob('*seed*.json')))==12
    return rows,agreements


def summary(rows):
    stats=[]
    for stage in ('warm','final'):
        for task in ('ring','xor'):
            for score in SCORES:
                matched=[r for r in rows if (r['stage'],r['task'],r['score'])==(stage,task,score)]
                assert len(matched)==6
                stats.append(dict(stage=stage,task=task,score=score,n=6,hits=sum(r['hit'] for r in matched),
                                  median_worse_rank=median(max(r['x1'],r['x2']) for r in matched)))
    return stats


def figure(stats,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.5),sharey=True)
    fig.subplots_adjust(left=.09,right=.965,top=.77,bottom=.2,wspace=.17)
    fig.text(.06,.9,'2048 维：同一个模型的权重范数与实际响应排名',
             fontsize=16,weight='bold',color='#173650')
    for axis,task in zip(axes,('ring','xor'),strict=True):
        group=[r['hits'] for r in stats if r['stage']=='final' and r['task']==task]
        bars=axis.bar(range(len(SCORES)),group,color=['#487498','#2c5b76','#008274','#98abb7','#67aea4'])
        axis.bar_label(bars,[f'{h}/6' for h in group],padding=4)
        axis.set_title('Ring' if task=='ring' else 'XOR',loc='left',weight='bold')
        axis.set_xticks(range(len(SCORES)),LABELS,rotation=18)
        axis.set_ylim(0,6.8)
        axis.grid(axis='y',alpha=.2)
        axis.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('两列真值同时进前二的 Fold 数')
    fig.text(.06,.04,'训练仍沿用原自适应阈值。响应 RMS 只用训练样本计算，终点评估排名。',color='#405e76',fontsize=10)
    fig.savefig(out/'ranking.png',dpi=155)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    rows,agreements=collect(args.root)
    stats=summary(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('paired',rows),('agreement',agreements),('summary',stats)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    figure(stats,args.out)
    for r in stats:
        if r['stage']=='final':
            print(r)
    for task in ('ring','xor'):
        group=[r for r in agreements if r['task']==task and r['stage']=='final']
        print(task,'median Spearman A/RMS',median(r['spearman_a_rms'] for r in group),
              'A*g/RMS*g',median(r['spearman_gate_products'] for r in group),
              'same top2 sets',sum(r['top2_overlap']==2 for r in group))


if __name__=='__main__':
    main()
