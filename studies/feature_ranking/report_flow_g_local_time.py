"""Check fixed-C 8->4 versus 32->4 pairs and render a ranking figure."""
import argparse
import csv
from pathlib import Path
from statistics import median

from . import compare_flow_g_local_time_2048 as run
import numpy as np

CELLS = [(d,t) for d in (1024,2048) for t in ('ring','xor')]
FOLDS = [(s,f) for s in run.SEEDS for f in run.FOLDS]


def load_pairs(root, experiment=run):
    manifest = root/'manifest.json'
    meta = experiment.base.read(manifest)
    assert meta == experiment.protocol()
    stamp = experiment.base.stamp(manifest)
    rows = []
    for name,dim,case,_,_,identity in experiment.cases():
        ref = meta['references'][name]
        file = Path(ref['path'])
        path = root/f'{name}-{experiment.ARM}.json'
        a,b = experiment.base.read(file),experiment.base.read(path)
        assert b['manifest_sha256']==stamp and b['reference']==experiment.base.stamp(file)==ref['sha256']
        assert a['c']==b['c']==meta['c'] and b['identity']==a['identity']==identity
        baseline = getattr(experiment,'BASE_ARM','G')
        assert a['dim']==b['dim']==dim and (a['arm'],b['arm'])==(baseline,experiment.ARM)
        row = dict(dim=dim,**identity,c=meta['c'],reference=file.as_posix(),reference_sha256=ref['sha256'],
                   result=path.as_posix(),result_sha256=experiment.base.stamp(path))
        for label,r in [('base',a),('local',b)]:
            experiment.prior.check_result(r,case['permutation'])
            points=r['points']
            ranks=points[-1]['ranks'][:2]
            hit=[max(p['ranks'][:2])<=2 for p in points]
            for point in points[1:]:
                assert np.array_equal(np.abs(point['prox_input'])>point['threshold'],np.array(point['z'])!=0)
            s=points[-1]['score']
            fields=dict(warm_x1=points[0]['ranks'][0],warm_x2=points[0]['ranks'][1],
                        x1=ranks[0],x2=ranks[1],hit=int(hit[-1]),ever=int(any(hit)),
                        first_step=next((p['step'] for p,h in zip(points,hit) if h),None),
                        gap=(min(s[:2])-s[2])/s[2])
            row.update({f'{label}_{k}':v for k,v in fields.items()})
        rows.append(row)
    assert len(rows)==len(list(root.glob('*seed*.json')))==24
    return sorted(rows,key=lambda r:(r['dim'],r['task'],r['seed'],r['fold']))


def summary(rows):
    result=[]
    for dim,task in CELLS:
        group=[r for r in rows if (r['dim'],r['task'])==(dim,task)]
        assert [(r['seed'],r['fold']) for r in group]==FOLDS
        result.append(dict(dim=dim,task=task,n=len(group),
                           base=sum(r['base_hit'] for r in group),local=sum(r['local_hit'] for r in group),
                           gain=sum(r['local_hit']>r['base_hit'] for r in group),
                           loss=sum(r['base_hit']>r['local_hit'] for r in group),
                           base_median_worse=median(max(r['base_x1'],r['base_x2']) for r in group),
                           local_median_worse=median(max(r['local_x1'],r['local_x2']) for r in group)))
    return result


def plot(rows,out,*,title='原 G   /   恢复每列的四路局部时间基',
         labels=('8→4 原版','32→4 局部时间')):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator
    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes=plt.subplots(2,2,figsize=(10.9,7.3),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.965,bottom=.135,top=.80,hspace=.36,wspace=.21)
    fig.text(.065,.923,title,weight='bold',fontsize=18,color='#173650')
    fig.text(.065,.875,'每条线对应同一个 seed 和 Fold。纵轴是两列真值中靠后的名次，越靠上越好。',color='#435e74')
    for ax,(dim,task) in zip(axes.flat,CELLS,strict=True):
        group=[r for r in rows if (r['dim'],r['task'])==(dim,task)]
        baseline=sum(r['base_hit'] for r in group)
        local=sum(r['local_hit'] for r in group)
        ax.set_title(f'{dim} {"Ring" if task=="ring" else "XOR"}    {baseline}/6 → {local}/6',loc='left',
                     fontsize=12,weight='bold')
        for i,r in enumerate(group):
            first=max(r['base_x1'],r['base_x2'])
            last=max(r['local_x1'],r['local_x2'])
            color='#007064' if last==2 and first>2 else '#bb593f' if first==2 and last>2 else '#6d8297'
            jitter=(i-2.5)*.014
            ax.plot([jitter,1+jitter],[first,last],'o-',markersize=4.5,lw=1.5,alpha=.85,color=color)
        ax.set_xlim(-.12,1.12)
        ax.set_yscale('log')
        ax.set_ylim(2460,1.55)
        ax.yaxis.set_major_locator(FixedLocator([2,10,100,1000,2048]))
        ax.set_yticklabels(['2','10','100','1000','2048'])
        ax.axhline(2,color='#258d7c',lw=.75,ls='--')
        ax.set_xticks([0,1],labels)
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.text(.065,.038,'绿线表示新增命中，红线表示原有命中丢失。固定 C = 0.02193535。每格 3 个 seed，各 2 个 Fold。',
             color='#435e74',fontsize=10)
    fig.savefig(out/'rank-pairs.png',dpi=155)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    rows=load_pairs(args.root)
    stats=summary(rows)
    args.out.mkdir(exist_ok=True,parents=True)
    for name,data in [('paired',rows),('summary',stats)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    plot(rows,args.out)
    for row in stats:
        print(row)


if __name__=='__main__':
    main()
