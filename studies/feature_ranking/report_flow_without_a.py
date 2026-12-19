"""Recompute the 2 by 2 training-threshold and ranking-readout comparison."""
import argparse
import csv
from bisect import bisect_left
from pathlib import Path
from statistics import median

import torch
import numpy as np

from . import compare_flow_without_a as run

READOUTS = ('effective','gate')
ARMS = [(a,r) for a in ('adaptive','uniform') for r in READOUTS]
LABELS = ('自适应阈值 / A×gate', '自适应阈值 / gate',
          '统一阈值 / A×gate', '统一阈值 / gate')
FOLDS = [(s,f) for s in (7,8,9) for f in (0,1)]


def collect(root):
    manifest = root/'manifest.json'
    meta = run.base.read(manifest)
    assert meta==run.protocol()
    stamp = run.base.stamp(manifest)
    rows = []
    for name,dim,case,_,_,identity in run.cases():
        perm = case['permutation']
        ref = meta['references'][name]
        archive_path = Path(ref['path'])
        archive = run.base.read(archive_path)
        assert run.base.stamp(archive_path)==ref['sha256']
        warm_by_arm = {}
        for arm in run.ARMS:
            path = root/f'{name}-{arm}.json'
            raw = run.base.read(path)
            assert raw['dim']==dim and raw['identity']==identity and raw['arm']==arm
            assert raw['reference']==ref['sha256'] and raw['manifest_sha256']==stamp and raw['c']==meta['c']
            warm, final = raw['warm'],raw['final']
            warm_by_arm[arm] = warm
            assert warm['effective']['scores']==archive['warm']['scores']
            assert [p['step'] for p in raw['points']]==[0,*sorted(run.recipe.POST)]
            assert raw['points'][-1]['gate_ranks']==final['gate']['truth_ranks']
            assert raw['points'][-1]['ranks'][:2]==final['effective']['truth_ranks']
            if arm=='adaptive':
                exact = final['effective']['scores']==archive['final']['scores']
                assert exact==raw['archived_final_exact']
                assert final['effective']['truth_ranks']==archive['final']['truth_ranks']
            for key in READOUTS:
                v = np.asarray(final[key]['scores'])
                assert np.isfinite(v).all() and np.min(v)>=0
                assert run.ranking(v,perm)==final[key]
                if key=='effective':
                    np.testing.assert_allclose(v,np.asarray(final['a'])*final['gate']['scores'],rtol=1e-6)
                a = sorted(warm['a'])
                t = run.recipe.C/run.core.RHO
                would_be_active = len(a)-bisect_left(a,1.)
                warm_median = median(a)
                already_active = raw['points'][1]['active_z']
                x1,x2 = final[key]['truth_ranks']
                rows.append(dict(**identity,arm=arm,readout=key,warm_x1=warm[key]['truth_ranks'][0],
                                 warm_x2=warm[key]['truth_ranks'][1],x1=x1,x2=x2,hit=int(max(x1,x2)<=2),
                                 warm_median_a=warm_median,adaptive_nominal_median_threshold=t/warm_median,
                                 warm_columns_a_at_least_one=would_be_active,first_active_z=already_active,
                                 last_active_z=raw['points'][-1]['active_z'],dev=final['dev'],
                                 adaptive_matches_archived_scores=raw['archived_final_exact'],
                                 source=path.as_posix(),sha256=run.base.stamp(path)))
        assert warm_by_arm['adaptive']==warm_by_arm['uniform']
    assert len(rows)==48 and len(list(root.glob('*seed*.json')))==24
    return rows


def summarize(rows):
    stats = []
    for task in ('ring','xor'):
        for arm, readout in ARMS:
            group = sorted((r for r in rows if (r['task'],r['arm'],r['readout'])==(task,arm,readout)),
                           key=lambda r:(r['seed'],r['fold']))
            assert [(r['seed'],r['fold']) for r in group]==FOLDS
            stats.append(dict(task=task,arm=arm,readout=readout,hits=sum(r['hit'] for r in group),n=6,
                              median_worse_rank=median(max(r['x1'],r['x2']) for r in group),
                              median_first_active_z=median(r['first_active_z'] for r in group),
                              median_last_active_z=median(r['last_active_z'] for r in group),
                              median_dev=median(r['dev'] for r in group)))
    return stats


def plot(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family'] = 'Microsoft YaHei'
    fig,axes = plt.subplots(1,2,figsize=(12,4.85))
    fig.subplots_adjust(left=.165,right=.955,top=.76,bottom=.16,wspace=.48)
    fig.text(.055,.9,'2048 维：A 对训练和终点排序分别有什么影响？',
             fontsize=17,weight='bold',color='#173650')
    fig.text(.055,.827,'格内是两列真值中靠后的名次，右侧是同时进前二的次数。',color='#405e76')
    ranks = {(r['task'],r['arm'],r['readout'],r['seed'],r['fold']):max(r['x1'],r['x2']) for r in rows}
    for ax,task in zip(axes,('ring','xor'),strict=True):
        ax.set_title('Ring' if task=='ring' else 'XOR',loc='left',pad=10,weight='bold')
        data = np.array([[ranks[task,a,k,s,f] for s,f in FOLDS] for a,k in ARMS])
        colors = [[[.78,.92,.86] if v<=2 else [.98,.89,.78] if v<=10 else [.95,.75,.70]
                   for v in group] for group in data]
        ax.imshow(colors,aspect='auto')
        for (i,j),v in np.ndenumerate(data):
            ax.text(j,i,str(v),ha='center',va='center',fontsize=10,weight='bold' if v==2 else 'normal')
        for i,h in enumerate((data<=2).sum(axis=1)):
            ax.text(5.57,i,f'{h}/6',ha='left',va='center',weight='bold')
        ax.set_xlim(-.5,6.16)
        ax.set_yticks(range(4),LABELS)
        ax.set_xticks(range(6),[f'{s}/{f}' for s,f in FOLDS])
        ax.set_xticks(np.arange(.5,5.6),minor=True)
        ax.set_yticks(np.arange(.5,3),minor=True)
        ax.grid(which='minor',color='white',lw=1.4)
        ax.axhline(1.5,color='white',lw=4)
        ax.spines[:].set_visible(False)
        ax.tick_params(which='both',length=0)
    fig.text(.055,.054,'同一预热状态分支，C 和 ρ 固定。横轴为 seed / Fold。',color='#405e76')
    fig.savefig(out/'ranking.png',dpi=155)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = collect(args.root)
    stats = summarize(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('paired',rows),('summary',stats)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as file:
            writer = csv.DictWriter(file,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    plot(rows,args.out)
    for row in stats:
        print(row)


if __name__=='__main__':
    main()
