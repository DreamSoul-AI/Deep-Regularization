"""Verify matched ranks and render the normalization by residual scaling comparison."""
import argparse
import csv
from pathlib import Path
from statistics import median

from . import compare_flow_pre_rms_layerscale as run
import numpy as np

ARMS = ('LayerNorm-static','LayerNorm-time','RMSNorm-static','RMSNorm-time')
LABELS = ('AdaLN + LayerScale','AdaLN + 时间门','AdaRMSNorm + LayerScale','AdaRMSNorm + 时间门')
CELLS = [(d,t) for d in (1024,2048) for t in ('ring','xor')]
FOLDS = [(s,f) for s in (7,8,9) for f in (0,1)]
CONTRASTS = (('LayerNorm-time','LayerNorm-static'),('RMSNorm-time','RMSNorm-static'),
             ('LayerNorm-static','RMSNorm-static'),('LayerNorm-time','RMSNorm-time'))


def load(root):
    manifest=root/'manifest.json'
    meta=run.base.read(manifest)
    assert meta==run.protocol()
    stamp=run.base.stamp(manifest)
    rows=[]
    for label,dim,case,_,_,identity in run.cases():
        for arm in ARMS:
            ref=meta['references'][label].get(arm)
            path=Path(ref['path']) if ref else root/f'{label}-{run.ARM}.json'
            sha=run.base.stamp(path)
            raw=run.base.read(path)
            assert raw['identity']==identity and raw['dim']==dim and raw['c']==meta['c']
            if ref:
                assert sha==ref['sha256'] and raw['arm']==run.CONTROLS[arm][2]
            else:
                assert raw['manifest_sha256']==stamp and raw['arm']==run.ARM
            run.prior.check_result(raw,case['permutation'])
            points=raw['points']
            x1,x2=points[-1]['ranks'][:2]
            observed_hit=[max(p['ranks'][:2])<=2 for p in points]
            rows.append(dict(dim=dim,**identity,arm=arm,reused=int(ref is not None),
                             warm_x1=points[0]['ranks'][0],warm_x2=points[0]['ranks'][1],
                             x1=x1,x2=x2,hit=int(observed_hit[-1]),ever=int(any(observed_hit)),
                             first_hit=next((p['step'] for p,h in zip(points,observed_hit) if h),None),
                             path=path.as_posix(),sha256=sha))
    assert len(rows)==96 and sum(r['reused'] for r in rows)==72
    assert len(list(root.glob('*seed*.json')))==24 and not list(root.glob('*.partial'))
    return rows


def aggregate(rows):
    summary=[]
    contrasts=[]
    for d,t in CELLS:
        groups={}
        for arm in ARMS:
            group=sorted((r for r in rows if (r['dim'],r['task'],r['arm'])==(d,t,arm)),
                         key=lambda r:(r['seed'],r['fold']))
            assert [(r['seed'],r['fold']) for r in group]==FOLDS
            groups[arm]=group
            summary.append(dict(dim=d,task=t,arm=arm,n=len(group),hit=sum(r['hit'] for r in group),
                                median_worse_rank=median(max(r['x1'],r['x2']) for r in group)))
        for a,b in CONTRASTS:
            pairs=list(zip(groups[a],groups[b],strict=True))
            diffs=[]
            for left,right in pairs:
                assert all(left[k]==right[k] for k in ('seed','fold','data_sha256','split_sha256'))
                diffs.append(right['hit']-left['hit'])
            contrasts.append(dict(dim=d,task=t,baseline=a,variant=b,
                                  gain=diffs.count(1),loss=diffs.count(-1),net=sum(diffs)))
    return summary,contrasts


def figure(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharey=True)
    fig.subplots_adjust(left=.22,right=.96,top=.81,bottom=.115,hspace=.49,wspace=.12)
    fig.text(.046,.92,'前置归一化与残差缩放    /    四种组合的配对排名',
             fontsize=16,weight='bold',color='#173650')
    fig.text(.046,.865,'每格给出两列真值中靠后的名次。第 2 名表示两列同时进入前二。',color='#405e76')
    lookup={(r['dim'],r['task'],r['arm'],r['seed'],r['fold']):r for r in rows}
    for ax,(d,t) in zip(axes.flat,CELLS,strict=True):
        ax.set_title(f'{d} {"Ring" if t=="ring" else "XOR"}',loc='left',pad=10,fontsize=12,weight='bold')
        data=np.array([[max(lookup[d,t,a,s,f]['x1'],lookup[d,t,a,s,f]['x2'])
                       for s,f in FOLDS] for a in ARMS])
        colors=np.array([[[.79,.93,.88] if v<=2 else [.99,.89,.78] if v<=10 else [.95,.75,.68]
                          for v in group] for group in data])
        ax.imshow(colors,aspect='auto')
        for (i,j),v in np.ndenumerate(data):
            ax.text(j,i,str(v),ha='center',va='center',fontsize=10,
                    weight='bold' if v==2 else 'normal',color='#183247')
        for i,hit in enumerate((data<=2).sum(axis=1)):
            ax.text(5.57,i,f'{hit}/6',ha='left',va='center',fontsize=10,weight='bold',color='#183247')
        ax.set_xlim(-.5,6.15)
        ax.set_yticks(range(4),LABELS)
        ax.set_xticks(range(6),[f'{s}/{f}' for s,f in FOLDS])
        ax.set_xticks(np.arange(.5,5.6),minor=True)
        ax.set_yticks(np.arange(.5,3),minor=True)
        ax.grid(which='minor',color='white',lw=2)
        ax.tick_params(which='both',length=0,pad=6)
        ax.spines[:].set_visible(False)
        ax.axhline(1.5,color='white',lw=4)
    fig.text(.046,.037,'各列为 seed / Fold。固定 C = 0.02193535。由三组存档和一组新训练组成，全部复算。',
             color='#405e76')
    fig.savefig(out/'ranking.png',dpi=155)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    rows=load(args.root)
    summary,contrasts=aggregate(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('paired',rows),('summary',summary),('contrasts',contrasts)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    figure(rows,args.out)
    for row in summary:
        print(row)
    print('Verified 96 results, including 72 reused')


if __name__=='__main__':
    main()
