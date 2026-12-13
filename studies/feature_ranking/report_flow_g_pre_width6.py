"""Recompute the paired four-, six-, and eight-channel ranking comparison."""
import argparse
import csv
from pathlib import Path

from . import compare_flow_g_pre_width6 as run
import numpy as np

CELLS = [(d,t) for d in (1024,2048) for t in ('ring','xor')]
FOLDS = [(s,f) for s in (7,8,9) for f in (0,1)]
WIDTHS = (4,6,8)


def collect(root):
    manifest=root/'manifest.json'
    meta=run.base.read(manifest)
    assert meta==run.protocol()
    stamp=run.base.stamp(manifest)
    rows=[]
    for label,dim,case,_,_,identity in run.cases():
        for width,arm in zip(WIDTHS,(run.REFERENCES[0],run.ARM,run.REFERENCES[1]),strict=True):
            ref=meta['references'][label].get(arm)
            path=Path(ref['path']) if ref else root/f'{label}-{arm}.json'
            sha=run.base.stamp(path)
            raw=run.base.read(path)
            assert raw['dim']==dim and raw['identity']==identity and raw['arm']==arm and raw['c']==meta['c']
            if ref:
                assert sha==ref['sha256']
            else:
                assert raw['manifest_sha256']==stamp
            run.prior.check_result(raw,case['permutation'])
            points=raw['points']
            ranked=points[-1]['ranks'][:2]
            found=[max(p['ranks'][:2])<=2 for p in points]
            rows.append(dict(dim=dim,**identity,width=width,reused=int(ref is not None),
                             warm_x1=points[0]['ranks'][0],warm_x2=points[0]['ranks'][1],
                             x1=ranked[0],x2=ranked[1],hit=int(found[-1]),ever=int(any(found)),
                             first_hit=next((p['step'] for p,h in zip(points,found) if h),None),
                             score_x1=points[-1]['score'][0],score_x2=points[-1]['score'][1],
                             strongest_noise=points[-1]['score'][2],path=path.as_posix(),sha256=sha))
    assert len(rows)==72 and sum(r['reused'] for r in rows)==48
    assert len(list(root.glob('*seed*.json')))==24 and not list(root.glob('*.partial'))
    return rows


def aggregate(rows):
    summary,pairs=[],[]
    for dim,task in CELLS:
        groups={}
        for width in WIDTHS:
            group=sorted((r for r in rows if (r['dim'],r['task'],r['width'])==(dim,task,width)),
                         key=lambda r:(r['seed'],r['fold']))
            assert [(r['seed'],r['fold']) for r in group]==FOLDS
            groups[width]=group
            summary.append(dict(dim=dim,task=task,width=width,n=len(group),hits=sum(r['hit'] for r in group)))
        for width in (4,8):
            diff=[]
            for a,b in zip(groups[width],groups[6],strict=True):
                assert all(a[k]==b[k] for k in ('seed','fold','data_sha256','split_sha256'))
                diff.append(b['hit']-a['hit'])
            pairs.append(dict(dim=dim,task=task,reference=width,variant=6,retained=sum(
                a['hit'] and b['hit'] for a,b in zip(groups[width],groups[6],strict=True)),
                gain=diff.count(1),loss=diff.count(-1),net=sum(diff)))
    return summary,pairs


def plot(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes=plt.subplots(2,2,figsize=(11.25,6.5),sharey=True)
    fig.subplots_adjust(left=.19,right=.96,top=.82,bottom=.13,hspace=.52,wspace=.17)
    fig.text(.05,.923,'前置 G    /    X 的投影宽度 4、6、8',fontsize=17,weight='bold',color='#173650')
    fig.text(.05,.865,'每格是两列中靠后的名次。第 2 名表示两列同时进入前二。',color='#425f76')
    lookup={(r['dim'],r['task'],r['width'],r['seed'],r['fold']):r for r in rows}
    for ax,(d,t) in zip(axes.flat,CELLS,strict=True):
        ax.set_title(f'{d} {"Ring" if t=="ring" else "XOR"}',loc='left',pad=10,fontsize=12,weight='bold')
        ranks=np.array([[max(lookup[d,t,w,s,f]['x1'],lookup[d,t,w,s,f]['x2'])
                         for s,f in FOLDS] for w in WIDTHS])
        colors=np.array([[[.8,.93,.88] if rank==2 else [.99,.89,.75] if rank<=10 else [.95,.74,.68]
                          for rank in row] for row in ranks])
        ax.imshow(colors,aspect='auto')
        for (i,j),rank in np.ndenumerate(ranks):
            ax.text(j,i,str(rank),ha='center',va='center',fontsize=10,color='#173650')
        for i,n in enumerate((ranks==2).sum(axis=1)):
            ax.text(5.57,i,f'{n}/6',va='center',weight='bold',color='#173650')
        ax.set_xlim(-.5,6.2)
        ax.set_yticks(range(3),['8→4 原版','8→6 新组','8 路直连'])
        ax.set_xticks(range(6),[f'{s}/{f}' for s,f in FOLDS])
        ax.set_xticks(np.arange(.5,5.6),minor=True)
        ax.set_yticks((.5,1.5),minor=True)
        ax.grid(which='minor',color='white',lw=2)
        ax.tick_params(which='both',length=0,pad=5)
        ax.spines[:].set_visible(False)
    fig.text(.05,.047,'各列为 seed / Fold，C 固定为 0.02193535。',color='#425f76')
    fig.savefig(out/'ranking.png',dpi=155)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    rows=collect(args.root)
    summary,pairs=aggregate(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('paired',rows),('summary',summary),('contrasts',pairs)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    plot(rows,args.out)
    for row in pairs:
        print(row)


if __name__=='__main__':
    main()
