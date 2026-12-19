"""Recompute the 2048-feature ranks and plot paired feature selection."""
import argparse
import csv
from pathlib import Path
from statistics import median

import torch
import numpy as np

from . import compare_flow_remove_pre_norm as run

ARMS = ('LayerNorm-static','RMSNorm-static','no-norm-static',
        'LayerNorm-time','RMSNorm-time','no-norm-time')
LABELS = ('静态 / LayerNorm', '静态 / RMSNorm', '静态 / 无归一化',
          '时间门 / LayerNorm', '时间门 / RMSNorm', '时间门 / 无归一化')
FOLDS = [(seed, fold) for seed in (7,8,9) for fold in (0,1)]


def collect(root):
    manifest = root / 'manifest.json'
    meta = run.base.read(manifest)
    assert meta == run.protocol()
    stamp = run.base.stamp(manifest)
    rows = []
    for name, dim, case, _, _, identity in run.cases():
        for arm in ARMS:
            ref = meta['references'][name].get(arm)
            path = Path(ref['path']) if ref else root/f'{name}-{arm}.json'
            sha = run.base.stamp(path)
            raw = run.base.read(path)
            assert raw['identity']==identity and raw['dim']==dim and raw['c']==meta['c']
            if ref:
                assert raw['arm']==ref['arm'] and sha==ref['sha256']
            else:
                assert raw['arm']==arm and raw['manifest_sha256']==stamp
            run.prior.check_result(raw, case['permutation'])
            observed = [max(p['ranks'][:2])<=2 for p in raw['points']]
            end, warm = raw['final'], raw['warm']
            rows.append(dict(dim=dim,**identity,arm=arm,reused=int(ref is not None),
                             warm_x1=warm['truth_ranks'][0],warm_x2=warm['truth_ranks'][1],
                             x1=end['truth_ranks'][0],x2=end['truth_ranks'][1],
                             hit=int(observed[-1]),ever=int(any(observed)),
                             first_hit=next((p['step'] for p,h in zip(raw['points'],observed) if h),None),
                             dev=end['dev'],path=path.as_posix(),sha256=sha))
    assert len(rows)==72 and sum(r['reused'] for r in rows)==48
    assert len(list(root.glob('*seed*.json')))==24 and not list(root.glob('*.partial'))
    return rows


def summarize(rows):
    summary, contrasts = [], []
    for task in ('ring','xor'):
        groups = {}
        for arm in ARMS:
            group = sorted((r for r in rows if r['task']==task and r['arm']==arm),
                           key=lambda r:(r['seed'],r['fold']))
            assert [(r['seed'],r['fold']) for r in group]==FOLDS
            groups[arm] = group
            summary.append(dict(task=task,arm=arm,n=len(group),hits=sum(r['hit'] for r in group),
                                ever=sum(r['ever'] for r in group),
                                median_worse_rank=median(max(r['x1'],r['x2']) for r in group),
                                median_dev_mse=median(r['dev'] for r in group)))
        for suffix in ('static','time'):
            variant = f'no-norm-{suffix}'
            for norm in ('LayerNorm','RMSNorm'):
                baseline = f'{norm}-{suffix}'
                delta = [b['hit']-a['hit'] for a,b in zip(groups[baseline],groups[variant],strict=True)]
                contrasts.append(dict(task=task,baseline=baseline,variant=variant,
                                      gains=delta.count(1),losses=delta.count(-1),net=sum(delta)))
    return summary, contrasts


def plot(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family'] = 'Microsoft YaHei'
    fig, axes = plt.subplots(1,2,figsize=(11.4,5.3))
    fig.subplots_adjust(left=.15,right=.95,top=.80,bottom=.16,wspace=.4)
    fig.text(.055,.92,'2048 维：去掉前置归一化后，两列真值排第几？',
             fontsize=17,weight='bold',color='#173650')
    fig.text(.055,.86,'格内给出两列真值中靠后的名次，右侧给出同时进前二的 Fold 数。',color='#405e76')
    lookup = {(r['task'],r['arm'],r['seed'],r['fold']):max(r['x1'],r['x2']) for r in rows}
    for axis,task in zip(axes,('ring','xor'),strict=True):
        axis.set_title('Ring' if task=='ring' else 'XOR',loc='left',pad=8,weight='bold')
        data = np.array([[lookup[task,arm,s,f] for s,f in FOLDS] for arm in ARMS])
        colors = np.array([[[.78,.92,.86] if v==2 else [.98,.89,.78] if v<=10 else [.95,.75,.70]
                            for v in group] for group in data])
        axis.imshow(colors,aspect='auto')
        for (i,j), value in np.ndenumerate(data):
            axis.text(j,i,str(value),ha='center',va='center',color='#183247',
                      weight='bold' if value==2 else 'normal')
        for i, hits in enumerate((data==2).sum(axis=1)):
            axis.text(5.58,i,f'{hits}/6',va='center',color='#183247',weight='bold')
        axis.set_xlim(-.5,6.15)
        axis.set_yticks(range(6),LABELS)
        axis.set_xticks(range(6),[f'{s}/{f}' for s,f in FOLDS])
        axis.set_xticks(np.arange(.5,5.6),minor=True)
        axis.set_yticks(np.arange(.5,5),minor=True)
        axis.grid(which='minor',color='white',lw=1.5)
        axis.axhline(2.5,color='white',lw=4)
        axis.spines[:].set_visible(False)
        axis.tick_params(which='both',length=0,pad=5)
    fig.text(.055,.048,'横轴为 seed / Fold。所有组固定 C = 0.02193535，保留时间调制。',color='#405e76')
    fig.savefig(out/'ranking.png',dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = collect(args.root)
    summary, contrasts = summarize(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    for filename,data in [('paired',rows),('summary',summary),('contrasts',contrasts)]:
        with (args.out/f'{filename}.csv').open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    plot(rows,args.out)
    for row in summary + contrasts:
        print(row)


if __name__ == '__main__':
    main()
