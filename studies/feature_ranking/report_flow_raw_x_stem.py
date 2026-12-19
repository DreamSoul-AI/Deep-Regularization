"""Recompute paired rankings for the raw-X input projection."""
import argparse
import csv
from pathlib import Path
from statistics import median

import torch
import numpy as np

from . import compare_flow_raw_x_stem as run

KEYS = ('effective','gate')
ROWS = [('original','effective'),('raw','effective'),('original','gate'),('raw','gate')]
LABELS = ('原逐列编码 / A×gate','原始 X 直投影 / A×gate','原逐列编码 / gate','原始 X 直投影 / gate')
FOLDS = [(s,f) for s in (7,8,9) for f in (0,1)]


def collect(root):
    manifest = root/'manifest.json'
    meta = run.base.read(manifest)
    assert meta==run.protocol()
    rows = []
    stamp = run.base.stamp(manifest)
    for name,dim,case,_,_,identity in run.cases():
        ref = meta['references'][name]
        control = Path(ref['path'])
        new = root/f'{name}-{run.ARM}.json'
        assert run.base.stamp(control)==ref['sha256']
        for arm,path in [('original',control),('raw',new)]:
            raw = run.base.read(path)
            assert raw['identity']==identity and raw['dim']==dim and raw['c']==meta['c']
            if arm=='raw':
                assert raw['reference']==ref['sha256'] and raw['manifest_sha256']==stamp
            warm, final = raw['warm'],raw['final']
            np.testing.assert_allclose(final['effective']['scores'],
                                       np.asarray(final['a'])*final['gate']['scores'],rtol=1e-6)
            assert [p['step'] for p in raw['points']]==[0,*sorted(run.recipe.POST)]
            for score in KEYS:
                v = np.array(final[score]['scores'])
                assert np.isfinite(v).all() and np.min(v)>=0
                assert run.paired.ranking(v,case['permutation'])==final[score]
                x1,x2 = final[score]['truth_ranks']
                columns = median(warm['a'])
                rows.append(dict(**identity,arm=arm,score=score,
                                 warm_x1=warm[score]['truth_ranks'][0],warm_x2=warm[score]['truth_ranks'][1],
                                 x1=x1,x2=x2,hit=int(max(x1,x2)<=2),
                                 warm_median_a=columns,warm_nominal_threshold=meta['c']/meta['rho']/columns,
                                 first_active_z=raw['points'][1]['active_z'],
                                 last_active_z=raw['points'][-1]['active_z'],dev=final['dev'],
                                 path=path.as_posix(),sha256=run.base.stamp(path)))
    assert len(rows)==48 and len(list(root.glob('*seed*.json')))==12
    return rows


def summarize(rows):
    stats = []
    for task in ('ring','xor'):
        for arm,score in ROWS:
            group = sorted((r for r in rows if (r['task'],r['arm'],r['score'])==(task,arm,score)),
                           key=lambda r:(r['seed'],r['fold']))
            assert [(r['seed'],r['fold']) for r in group]==FOLDS
            stats.append(dict(task=task,arm=arm,score=score,n=len(group),hits=sum(r['hit'] for r in group),
                              median_worse_rank=median(max(r['x1'],r['x2']) for r in group),
                              median_warm_a=median(r['warm_median_a'] for r in group),
                              median_warm_nominal_threshold=median(r['warm_nominal_threshold'] for r in group),
                              median_first_active_z=median(r['first_active_z'] for r in group),
                              median_last_active_z=median(r['last_active_z'] for r in group),
                              median_dev=median(r['dev'] for r in group)))
    return stats


def plot(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family'] = 'Microsoft YaHei'
    fig,axes = plt.subplots(1,2,figsize=(11.7,4.7))
    fig.subplots_adjust(left=.18,right=.95,top=.76,bottom=.16,wspace=.53)
    fig.text(.055,.9,'2048 维：原始 X 乘 gate 后直接投到 128 维',
             fontsize=17,weight='bold',color='#173650')
    fig.text(.055,.827,'格内是两列真值中靠后的名次，右侧是同时进前二的次数。',color='#405e76')
    lookup = {(r['task'],r['arm'],r['score'],r['seed'],r['fold']):max(r['x1'],r['x2']) for r in rows}
    for ax,task in zip(axes,('ring','xor'),strict=True):
        ax.set_title('Ring' if task=='ring' else 'XOR',loc='left',pad=10,weight='bold')
        data = np.array([[lookup[task,arm,score,s,f] for s,f in FOLDS] for arm,score in ROWS])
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
        ax.tick_params(which='both',length=0,pad=5)
    fig.text(.055,.054,'同 seed / Fold，固定原自适应阈值配方，保留 Y 和时间残差块。',color='#405e76')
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
