"""Recompute gate rankings across the raw-C grid and Gaussian width change."""
import argparse
import csv
from pathlib import Path
from statistics import mean, median

import torch
import numpy as np

from . import compare_flow_gaussian_width_and_raw_c as run

RAW = (0.,.25,.5,.75,1.)
WIDTHS = ('gaussian7','gaussian15')
SCORES = ('gate','effective')


def collect(root):
    manifest = root/'manifest.json'
    meta = run.base.read(manifest)
    assert meta == run.protocol()
    stamp = run.base.stamp(manifest)
    rows = []
    for name, dim, case, _, _, identity in run.cases():
        ref = meta['references'][name]
        raw_old = Path(ref['raw_path'])
        original = Path(ref['original']['path'])
        assert run.base.stamp(raw_old)==ref['raw_sha256']
        assert run.base.stamp(original)==ref['original']['sha256']
        refs = [('raw',f,raw_old if f==1. else root/f'{name}-raw-c{f:g}.json') for f in RAW]
        refs.extend(((WIDTHS[0],1.,original),(WIDTHS[1],1.,root/f'{name}-{run.WIDE}.json')))
        archived_raw = run.base.read(raw_old)
        perm = case['permutation']
        for arm,factor,path in refs:
            snapshot = run.base.read(path)
            assert snapshot['identity']==identity and snapshot['dim']==dim
            assert snapshot['c']==factor*meta['c']
            if path not in (raw_old,original):
                assert snapshot['manifest_sha256']==stamp and snapshot['raw_reference']==ref['raw_sha256']
            warm,final = snapshot['warm'],snapshot['final']
            if arm=='raw':
                assert warm==archived_raw['warm']
                if factor!=1.:
                    run.scan.check_path(dict(points=snapshot['points'],c=snapshot['c'],
                                             warm=warm['effective'],final=final['effective']),perm)
            for readout in SCORES:
                picked = final[readout]
                assert run.raw.paired.ranking(np.array(picked['scores']),perm)==picked
                x1,x2=picked['truth_ranks']
                rows.append(dict(**identity,arm=arm,factor=factor,c=snapshot['c'],readout=readout,
                                 x1=x1,x2=x2,hit=int(max(x1,x2)<=2),dev=final['dev'],
                                 warm_median_a=median(warm['a']),first_active_z=snapshot['points'][1]['active_z'],
                                 final_active_z=snapshot['points'][-1]['active_z'],
                                 source=path.as_posix(),sha256=run.base.stamp(path)))
    assert len(rows)==168 and len(list(root.glob('*seed*.json')))==60
    return rows


def summarize(rows):
    stats = []
    for arm,factor in [('raw',f) for f in RAW]+[(a,1.) for a in WIDTHS]:
        for task in ('ring','xor'):
            for readout in SCORES:
                group = [r for r in rows if (r['task'],r['arm'],r['factor'],r['readout'])==(task,arm,factor,readout)]
                assert len(group)==6
                stats.append(dict(task=task,arm=arm,factor=factor,readout=readout,n=len(group),
                                  hits=sum(r['hit'] for r in group),mean_dev=mean(r['dev'] for r in group),
                                  median_worse_rank=median(max(r['x1'],r['x2']) for r in group),
                                  median_first_active_z=(median(r['first_active_z'] for r in group) if factor else None)))
    positive = [f for f in RAW if f>0]
    losses = {f:mean(r['dev'] for r in rows if r['arm']=='raw' and r['factor']==f and r['readout']=='gate')
              for f in positive}
    return stats,min(positive,key=losses.__getitem__)


def plot(stats,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes=plt.subplots(2,2,figsize=(10.8,7.1),sharey=True)
    fig.subplots_adjust(left=.08,right=.965,top=.81,bottom=.11,hspace=.45,wspace=.23)
    fig.text(.055,.925,'2048 维：原始直投影扫 C 与高斯基增宽',fontsize=17,weight='bold',color='#173650')
    fig.text(.055,.875,'纵轴为两个真值都进前二的 Fold 数。',color='#405e76')
    for i,task in enumerate(('ring','xor')):
        label='Ring' if task=='ring' else 'XOR'
        raw_ax,wide_ax=axes[i]
        raw_ax.set_title(f'{label} · 原始 X 直投影',loc='left',weight='bold')
        wide_ax.set_title(f'{label} · 逐列高斯响应数',loc='left',weight='bold')
        for j,(readout,color) in enumerate([('gate','#087167'),('effective','#b2603d')]):
            marker='o' if j==0 else 's'
            display='按 gate' if j==0 else '按 A×gate'
            raw_rows=[s for s in stats if s['task']==task and s['arm']=='raw' and s['readout']==readout]
            raw_ax.plot([k+(j-.5)*.055 for k in range(len(RAW))],[s['hits'] for s in raw_rows],
                        marker=marker,label=display,color=color)
            wide_rows=[s for s in stats if s['task']==task and s['arm'] in WIDTHS and s['readout']==readout]
            wide_ax.bar([k+(j-.5)*.21 for k in range(len(WIDTHS))],[s['hits'] for s in wide_rows],
                        width=.20,color=color)
        raw_ax.set_xticks(range(len(RAW)),[f'{f:g}×' for f in RAW])
        wide_ax.set_xticks(range(len(WIDTHS)),['7 个 + 原值','15 个 + 原值'])
        for ax in (raw_ax,wide_ax):
            ax.set_yticks(range(0,7,2))
            ax.set_ylim(-.2,6.5)
            ax.grid(axis='y',alpha=.22)
            ax.spines[['top','right']].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper right',bbox_to_anchor=(.965,.93),ncol=2,frameon=False)
    fig.text(.055,.043,'左图横轴为原 C 的倍数。右图两组均使用原 C，逐列投影输出仍是 4 路。',color='#405e76')
    fig.savefig(out/'comparison.png',dpi=155)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    rows=collect(args.root)
    stats,best=summarize(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('paired',rows),('summary',stats)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    plot(stats,args.out)
    for s in stats:
        print(s)
    print('Lowest pooled validation MSE among positive raw C values:',best)


if __name__=='__main__':
    main()
