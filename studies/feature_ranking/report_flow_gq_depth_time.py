"""Recompute paired Top-2 outcomes for the fixed-C G/Q experiments offline."""
import argparse
import csv
from pathlib import Path
from statistics import median

from . import compare_flow_gq_depth_time as run
import numpy as np

CELLS = [(dim, task) for dim in sorted(run.DIMS) for task in ('ring', 'xor')]
ORDER = ('G', 'G-FFN', 'G-Time', 'Q', 'Q-FFN', 'Q-Time')
PAIRS = (('G','G-FFN'), ('G','G-Time'), ('Q','Q-FFN'), ('Q','Q-Time'), ('G','Q'))


def measure(raw, path, perm, reused):
    run.check_result(raw, perm)
    points = raw['points']
    hit = [int(max(p['ranks'][:2]) <= 2) for p in points]
    for p in points[1:]:
        assert np.array_equal(np.abs(p['prox_input']) > np.array(p['threshold']), np.array(p['z']) != 0)
    sustained = next((p['step'] for i,p in enumerate(points) if all(hit[i:])), None)
    best = min(max(p['ranks'][:2]) for p in points)
    norm = raw['arm'].startswith('G')
    scale = np.asarray(raw['final_scales' if norm else 'final_time_gate'])
    assert scale.shape == ((3,128) if norm else (3,len(run.q.TIMES),128))
    assert np.isfinite(scale).all()
    start, end = points[0], points[-1]
    return dict(dim=raw['dim'], **raw['identity'], arm=raw['arm'], reused=int(reused),
                warm_x1=start['ranks'][0], warm_x2=start['ranks'][1], warm_hit=hit[0],
                x1=end['ranks'][0], x2=end['ranks'][1], hit=hit[-1],
                truth_in_top2=sum(int(x<=2) for x in end['ranks'][:2]),
                best_worst_rank=best, sustained_from=sustained, ever=max(hit),
                score_x1=end['score'][0], score_x2=end['score'][1], max_noise=end['score'][2],
                active_z=end['active_z'], z1=end['z'][0], z2=end['z'][1],
                path=path.as_posix(), sha256=run.base.stamp(path))


def collect(root, partial=False):
    manifest = root/'manifest.json'
    meta = run.base.read(manifest)
    assert meta == run.protocol()
    controls = run.legacy()
    stamp = run.base.stamp(manifest)
    rows = []
    for dim,task in CELLS:
        for seed in (7,8,9):
            for key,case,_,_,identity in run.cases(dim,task,seed):
                for arm in ORDER:
                    name = f'{dim}-{key}-{arm}'
                    prior = controls.get(name)
                    path = Path(prior['path']) if prior else root/f'{name}.json'
                    if partial and not prior and not path.exists():
                        continue
                    raw = run.base.read(path)
                    assert raw['c']==meta['c'] and raw['identity']==identity==meta['inputs'][f'{dim}-{key}']
                    assert raw['arm']==arm and raw['dim']==dim
                    if not prior:
                        assert raw['manifest_sha256']==stamp and raw['seconds']>0
                    row = measure(raw,path,case['permutation'],prior is not None)
                    if prior:
                        assert row['sha256']==prior['sha256'] and row['hit']==int(prior['hit'])
                    rows.append(row)
    if not partial:
        assert len(rows)==216 and sum(r['reused'] for r in rows)==48
        assert len(list(root.glob('*seed*.json')))==168 and not list(root.glob('*.part'))
    return rows


def summarize(rows):
    summary, comparisons = [], []
    for dim,task in CELLS:
        cell = {(r['seed'],r['fold'],r['arm']): r for r in rows if r['dim']==dim and r['task']==task}
        assert len(cell)==36
        groups = {}
        for arm in ORDER:
            group = [cell[s,f,arm] for s in (7,8,9) for f in (0,1)]
            groups[arm] = group
            hits = sum(r['hit'] for r in group)
            summary.append(dict(dim=dim,task=task,arm=arm,hits=hits,
                                one=sum(r['truth_in_top2']==1 for r in group),
                                none=sum(r['truth_in_top2']==0 for r in group),
                                warm=sum(r['warm_hit'] for r in group),
                                never=sum(1-r['ever'] for r in group),
                                dropped=sum(r['ever']-r['hit'] for r in group),
                                last_stable=max(r['sustained_from'] for r in group) if hits==6 else None,
                                median_worse_rank=median(max(r['x1'],r['x2']) for r in group)))
        for ref,arm in PAIRS:
            delta = []
            for a,b in zip(groups[ref],groups[arm],strict=True):
                assert all(a[k]==b[k] for k in ('seed','fold','data_sha256','split_sha256'))
                delta.append(b['hit']-a['hit'])
            comparisons.append(dict(dim=dim,task=task,ref=ref,arm=arm,gain=delta.count(1),
                                    loss=delta.count(-1),net=sum(delta)))
    return summary, comparisons


def plot(summary,rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes=plt.subplots(2,1,figsize=(11.4,8.6),height_ratios=[1,1.08])
    fig.subplots_adjust(left=.23,right=.965,top=.84,bottom=.105,hspace=.55)
    fig.text(.038,.94,'G 与 Q    /    双层 FFN 和时间编码对特征排名的影响',
             fontsize=18,weight='bold',color='#183349')
    fig.text(.038,.898,'每次只改一项。成功要求训练终点的前两名恰好是两列真值。每种条件使用 3 个数据 seed，各取 2 个 Fold。',
             fontsize=11,color='#456079')
    labels=['G 原版', 'G + 双层 FFN', 'G 换时间 MLP', 'Q 原版', 'Q + 双层 FFN', 'Q 换时间 MLP']
    keys=[(s,f) for s in (7,8,9) for f in (0,1)]
    lookup={(r['dim'],r['task'],r['arm']):r['hits'] for r in summary}
    hits=np.array([[lookup[d,t,a] for d,t in CELLS] for a in ORDER])
    big={(r['arm'],r['task'],r['seed'],r['fold']):r for r in rows if r['dim']==2048}
    ranks=np.array([[max(big[a,t,s,f]['x1'],big[a,t,s,f]['x2']) for t in ('ring','xor') for s,f in keys]
                    for a in ORDER])
    for i,ax in enumerate(axes):
        if i==0:
            cmap=LinearSegmentedColormap.from_list('hits',['#f0f4f9','#95d6cb','#006954'])
            ax.imshow(hits,cmap=cmap,aspect='auto',vmin=0,vmax=6)
            ax.set_xticks(range(6),[f'{d} {t.upper() if t=="xor" else "Ring"}' for d,t in CELLS])
            ax.set_title('两列都进前二的次数    /    越高越好',loc='left',pad=12)
            for (j,k),v in np.ndenumerate(hits):
                ax.text(k,j,f'{v}/6',ha='center',va='center',color='white' if v>=5 else '#173f49',weight='bold')
            for x in (1.5,3.5):
                ax.axvline(x,color='white',lw=4)
        else:
            color=np.array([[[.83,.94,.9] if v==2 else ([1,.89,.73] if v<=10 else [.96,.69,.62])
                             for v in row] for row in ranks])
            ax.imshow(color,aspect='auto')
            ax.set_xticks(range(12),[f'{s} / {f}' for s,f in keys]*2)
            ax.set_xlabel('数据 seed / Fold',labelpad=7)
            ax.set_title('2048 维较弱真值的名次    /    第 2 名即成功',loc='left',pad=28)
            for x,title in ((2.5,'Ring'),(8.5,'XOR')):
                ax.text(x,-.77,title,ha='center',weight='bold',color='#284660')
            ax.axvline(5.5,color='white',lw=5)
            for (j,k),v in np.ndenumerate(ranks):
                ax.text(k,j,str(v),ha='center',va='center',fontsize=10,color='#15324a' if v==2 else '#672d22')
        ax.set_yticks(range(6),labels)
        ax.set_xticks(np.arange(.5,(6 if i==0 else 12)-1),minor=True)
        ax.set_yticks(np.arange(.5,5),minor=True)
        ax.grid(which='minor',lw=1.5,color='white')
        ax.axhline(2.5,color='white',lw=4)
        ax.spines[:].set_visible(False)
        ax.tick_params(which='both',length=0,pad=6)
    fig.text(.038,.019,'固定 C = 0.02193535。每列按终点 A × |g| 排名。下图橙色表示第 3–10 名，红色表示第 11 名及以后。',
             fontsize=10,color='#456079')
    fig.savefig(out/'ranking.png',dpi=150)
    plt.close(fig)


def plot_xor(rows,out):
    """Post-hoc trajectories, including every 2048-column XOR run, with no tuning."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes=plt.subplots(1,2,figsize=(12.3,4.85))
    fig.subplots_adjust(left=.075,right=.974,bottom=.217,top=.72,wspace=.24)
    fig.text(.04,.922,'2048 维 XOR    /    哪些训练找回了两列真值？',fontsize=17,weight='bold',color='#183349')
    fig.text(.04,.855,'按最后一步是否命中分组。细线代表单次训练，粗线是组内中位数。仅展示 ADMM 第 512 步以后的记录点。',
             fontsize=11,color='#456079')
    trace=[]
    for success,color,title in [(0,'#b65737','未命中'),(1,'#006f62','命中')]:
        ranks,counts=[],[]
        for row in rows:
            if (row['dim'],row['task'],row['hit']) != (2048,'xor',success):
                continue
            points=[p for p in run.base.read(Path(row['path']))['points'] if p['step']>=512]
            steps=[p['step'] for p in points]
            ranks.append([max(p['ranks'][:2]) for p in points])
            counts.append([p['active_z'] for p in points])
            for p in points:
                trace.append(dict(arm=row['arm'],seed=row['seed'],fold=row['fold'],hit=success,
                                  step=p['step'],x1=p['ranks'][0],x2=p['ranks'][1],active_z=p['active_z']))
        if not ranks:
            continue
        for ax,values in zip(axes,(ranks,counts)):
            ax.plot(steps,np.array(values).T,color=color,lw=.7,alpha=.19)
            ax.plot(steps,np.median(values,axis=0),color=color,lw=2.3,label=f'{title} {len(values)} 次')
    axes[0].set_yscale('log')
    axes[0].set_yticks([2,10,100,1000,2048],['2','10','100','1000','2048'])
    axes[0].set_ylim(2450,1.6)
    axes[1].set_ylim(bottom=0)
    for ax,name in zip(axes,('两列中靠后的名次（越靠上越好）','ADMM 辅助变量 Z 的非零列数')):
        ax.set_title(name,pad=10,fontsize=12,loc='left',color='#183349')
        ax.set_xticks([512,1504,3008,4512,6000])
        ax.set_xlim(460,6080)
        ax.set_xlabel('ADMM 步数')
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[1].legend(frameon=False)
    fig.text(.04,.045,'两图使用相同的 36 次训练。Z 的非零数仅用于诊断，最终名次仍按每列的 A × |g| 计算。',
             fontsize=10,color='#456079')
    fig.savefig(out/'xor2048.png',dpi=150)
    plt.close(fig)
    return trace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--progress',action='store_true')
    args=parser.parse_args()
    rows=collect(args.root,args.progress)
    print('Verified',len(rows),'records, including',sum(r['reused'] for r in rows),'reused')
    if args.progress:
        return
    if not args.out:
        parser.error('--out required')
    summary,paired=summarize(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    trace=plot_xor(rows,args.out)
    for name,data in [('paired',rows),('summary',summary),('contrasts',paired),('xor2048',trace)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    plot(summary,rows,args.out)


if __name__ == '__main__':
    main()
