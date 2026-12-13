"""Recount matched rankings and diagnose the original 1024 Ring regressions."""
import argparse
import csv
from pathlib import Path

from . import compare_flow_g_pre_input_time as run
import numpy as np

ARMS = (run.parent.ARM,*run.ARMS)
LABELS = ('前置 G · 原版','X 每列 8 路直连','全局时间 MLP')
CELLS = [(d,t) for d in (1024,2048) for t in ('ring','xor')]
FOLDS = [(s,f) for s in (7,8,9) for f in (0,1)]


def collect(root):
    manifest=root/'manifest.json'
    meta=run.base.read(manifest)
    assert meta==run.protocol()
    stamp=run.base.stamp(manifest)
    rows=[]
    for key,dim,case,_,_,identity in run.cases():
        ref=meta['references'][key]
        for arm in ARMS:
            reused=arm==ARMS[0]
            path=Path(ref['path']) if reused else root/f'{key}-{arm}.json'
            sha=run.base.stamp(path)
            raw=run.base.read(path)
            assert raw['identity']==identity and raw['dim']==dim and raw['arm']==arm and raw['c']==meta['c']
            if reused:
                assert sha==ref['sha256'] and raw['manifest_sha256']==meta['previous']
            else:
                assert raw['manifest_sha256']==stamp and raw['reference']==ref['sha256']
            run.prior.check_result(raw,case['permutation'])
            points=raw['points']
            hit=[max(p['ranks'][:2])<=2 for p in points]
            rows.append(dict(dim=dim,**identity,arm=arm,hit=int(hit[-1]),ever=int(any(hit)),
                             warm_x1=points[0]['ranks'][0],warm_x2=points[0]['ranks'][1],
                             x1=points[-1]['ranks'][0],x2=points[-1]['ranks'][1],
                             first_hit=next((p['step'] for p,h in zip(points,hit) if h),None),
                             path=path.as_posix(),sha256=sha,reused=int(reused)))
    assert len(rows)==72 and sum(r['reused'] for r in rows)==24
    assert len(list(root.glob('*seed*.json')))==48 and not list(root.glob('*.partial'))
    return rows


def compare(rows):
    summaries=[]
    for dim,task in CELLS:
        groups=[]
        for arm in ARMS:
            group=sorted((r for r in rows if (r['dim'],r['task'],r['arm'])==(dim,task,arm)),
                         key=lambda r:(r['seed'],r['fold']))
            assert [(r['seed'],r['fold']) for r in group]==FOLDS
            groups.append(group)
            diffs=[]
            for a,b in zip(groups[0],group,strict=True):
                assert a['data_sha256']==b['data_sha256'] and a['split_sha256']==b['split_sha256']
                diffs.append(b['hit']-a['hit'])
            summaries.append(dict(dim=dim,task=task,arm=arm,n=len(group),hits=sum(r['hit'] for r in group),
                                  gain=diffs.count(1),loss=diffs.count(-1)))
    return summaries


def ring_traces():
    traces=[]
    with run.INDEX.open(encoding='utf8') as f:
        rows=[r for r in csv.DictReader(f) if r['dim']=='1024' and r['task']=='ring']
    assert len(rows)==6
    for row in rows:
        for label,path,sha_key in [('原 G','reference','reference_sha256'),('前置 G','result','result_sha256')]:
            p=Path(row[path])
            assert run.base.stamp(p)==row[sha_key]
            raw=run.base.read(p)
            assert raw['identity']['split_sha256']==row['split_sha256']
            for point in raw['points']:
                s=point['score']
                traces.append(dict(seed=int(row['seed']),fold=int(row['fold']),arm=label,step=point['step'],
                                   rank1=point['ranks'][0],rank2=point['ranks'][1],
                                   truth1=s[0],truth2=s[1],strongest_noise=s[2],
                                   ratio=min(s[:2])/s[2],
                                   gate1=point['g'][0],gate2=point['g'][1],
                                   a1=point['a'][0],a2=point['a'][1],
                                   z1=point.get('z',[None,None])[0],z2=point.get('z',[None,None])[1],
                                   source=p.as_posix(),sha256=row[sha_key]))
    assert len(traces)==372
    return traces


def plot(rows,traces,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Microsoft YaHei'

    fig,axes=plt.subplots(2,2,figsize=(10.9,6.35),sharey=True)
    fig.subplots_adjust(left=.20,right=.96,top=.82,bottom=.13,hspace=.53,wspace=.17)
    fig.text(.045,.93,'前置 G   /   输入压缩与全局时间编码',weight='bold',fontsize=18,color='#173650')
    fig.text(.045,.88,'每格是两列真值中靠后的名次。第 2 名表示两列同时进入前二。',color='#426179')
    key={(r['dim'],r['task'],r['arm'],r['seed'],r['fold']):r for r in rows}
    for ax,(d,t) in zip(axes.flat,CELLS,strict=True):
        ax.set_title(f'{d} {"Ring" if t=="ring" else "XOR"}',loc='left',weight='bold',pad=10)
        rank=np.array([[max(key[d,t,a,s,f]['x1'],key[d,t,a,s,f]['x2']) for s,f in FOLDS] for a in ARMS])
        colors=np.array([[[.8,.93,.88] if x==2 else [.99,.89,.75] if x<=10 else [.95,.74,.68]
                          for x in group] for group in rank])
        ax.imshow(colors,aspect='auto')
        for (i,j),x in np.ndenumerate(rank):
            ax.text(j,i,str(x),ha='center',va='center',color='#173650',fontsize=10)
        for i,n in enumerate((rank==2).sum(axis=1)):
            ax.text(5.58,i,f'{n}/6',va='center',weight='bold',color='#173650')
        ax.set_xlim(-.5,6.2)
        ax.set_yticks(range(3),LABELS)
        ax.set_xticks(range(6),[f'{s}/{f}' for s,f in FOLDS])
        ax.set_xticks(np.arange(.5,5.6),minor=True)
        ax.set_yticks((.5,1.5),minor=True)
        ax.grid(which='minor',color='white',lw=2)
        ax.tick_params(which='both',length=0,pad=5)
        ax.spines[:].set_visible(False)
    fig.text(.045,.047,'各列为 seed / Fold，固定 C = 0.02193535。',color='#426179')
    fig.savefig(out/'rankings.png',dpi=155)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10.2,4.8),sharey=True)
    fig.subplots_adjust(left=.105,right=.97,top=.75,bottom=.22,wspace=.17)
    fig.text(.045,.92,'1024 维 Ring   /   原 G 与前置 G 的两个漏选 Fold',weight='bold',fontsize=16,color='#173650')
    fig.text(.045,.865,'纵轴比较较弱真值与最强噪声的分数。跨过 1 才能让两列同时进前二。',color='#426179')
    for ax,(seed,fold) in zip(axes,((8,0),(9,0)),strict=True):
        ax.set_title(f'Seed {seed} / Fold {fold}',loc='left',weight='bold',pad=10)
        for arm,color in [('原 G','#176088'),('前置 G','#c65c3f')]:
            ps=[r for r in traces if (r['seed'],r['fold'],r['arm'])==(seed,fold,arm)]
            ax.plot([r['step'] for r in ps],[r['ratio'] for r in ps],'-o',ms=2.8,lw=1.65,label=arm,color=color)
        ax.axhline(1,color='#50666f',ls='--',lw=1)
        ax.set_yscale('log')
        ax.set_xlabel('ADMM 步数')
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('较弱真值 / 最强噪声')
    axes[1].legend(frameon=False)
    fig.text(.045,.065,'第 0 步是预热结束。分数统一为 A × |g|，纵轴使用对数刻度。',color='#426179')
    fig.savefig(out/'ring-diagnosis.png',dpi=155)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    rows=collect(args.root)
    summary=compare(rows)
    traces=ring_traces()
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('paired',rows),('summary',summary),('ring-diagnosis',traces)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    plot(rows,traces,args.out)
    for r in summary:
        print(r)


if __name__=='__main__':
    main()
