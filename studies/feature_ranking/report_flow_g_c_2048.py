"""Verify the 2048-column C sweep, including warm state and paired ranking."""
import argparse
import csv
from pathlib import Path
from statistics import median

from . import sweep_flow_g_c_2048 as sweep
import numpy as np

base = sweep.base
TASKS = ('xor','ring')


def gather(root, partial):
    path = root/'manifest.json'
    manifest = base.read(path)
    assert manifest == sweep.check_prior()
    tag = base.stamp(path)
    rows, trajectory = [], []
    for key,case,_,_,identity,arm in sweep.scheduled():
        stem = f'{sweep.DIM}-{key}-{arm}'
        anchor = base.read(sweep.OLDER / f'{stem}.json')
        for scale in sweep.GRID:
            path=root/f'{stem}-c{scale:g}.json'
            if partial and not path.exists():
                continue
            raw=base.read(path)
            assert raw['identity']==identity and raw['manifest_sha256']==tag
            assert raw['c']==scale*base.C and raw['multiplier']==scale and raw['arm']==arm
            assert raw['warm']['scores']==anchor['warm']['scores'] and raw['reused']==(scale==1)
            if raw['reused']:
                assert raw['points']==anchor['points'] and raw['final']==anchor['final']
            sweep.check_path(raw,case['permutation'])
            points=raw['points']
            warm,end=points[0],points[-1]
            worse=[max(p['ranks'][:2]) for p in points]
            found=[r<=2 for r in worse]
            common=dict(**identity,arm=arm,multiplier=scale,c=raw['c'])
            rows.append(dict(**common,warm_x1=warm['ranks'][0],warm_x2=warm['ranks'][1],
                             warm_g_x1=raw['warm_factors']['abs_g'][0],warm_g_x2=raw['warm_factors']['abs_g'][1],
                             warm_a_x1=raw['warm_factors']['a'][0],warm_a_x2=raw['warm_factors']['a'][1],
                             x1=end['ranks'][0],x2=end['ranks'][1],best_worse=min(worse),
                             best_step=points[worse.index(min(worse))]['step'],
                             first_top2=points[found.index(True)]['step'] if any(found) else None,
                             warm=int(found[0]),terminal=int(found[-1]),any_top2=int(any(found)),
                             one=sum(r<=2 for r in end['ranks'][:2])==1,
                             z_count=end['active_z'],in_z1=end.get('z',[None,None])[0],
                             in_z2=end.get('z',[None,None])[1],reused=int(raw['reused']),path=path.as_posix(),
                             sha256=base.stamp(path)))
            for p, rank in zip(points,worse,strict=True):
                trajectory.append(dict(**common,step=p['step'],x1=p['ranks'][0],x2=p['ranks'][1],
                                       worse=rank,hit=int(rank<=2),z_count=p['active_z'],
                                       z1=p.get('z',[None,None])[0],z2=p.get('z',[None,None])[1]))
    if not partial:
        assert len(rows)==144 and sum(r['reused'] for r in rows)==24 and len(trajectory)==144*31
        assert len(list(root.glob('2048-*.json')))==144 and not list(root.glob('*.partial'))
    return rows,trajectory


def summarize(rows):
    result=[]
    for task in TASKS:
        for arm in sweep.ARMS:
            ref={(r['seed'],r['fold']):r for r in rows if r['task']==task and r['arm']==arm and r['multiplier']==1}
            for scale in sweep.GRID:
                group=[r for r in rows if (r['task'],r['arm'],r['multiplier'])==(task,arm,scale)]
                if not group:
                    continue
                compared=[(r,ref[r['seed'],r['fold']]) for r in group if (r['seed'],r['fold']) in ref]
                assert all(a['data_sha256']==b['data_sha256'] and a['split_sha256']==b['split_sha256']
                           for a,b in compared)
                result.append(dict(task=task,arm=arm,multiplier=scale,c=scale*base.C,n=len(group),
                                   warm=sum(r['warm'] for r in group),any_top2=sum(r['any_top2'] for r in group),
                                   terminal=sum(r['terminal'] for r in group),one=sum(r['one'] for r in group),
                                   median_worse_rank=median(max(r['x1'],r['x2']) for r in group),
                                   gain=sum(a['terminal']>b['terminal'] for a,b in compared),
                                   loss=sum(a['terminal']<b['terminal'] for a,b in compared)))
    return result


def plot(out,summary,trajectory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes=plt.subplots(1,2,figsize=(10.3,4.2),sharey=True)
    fig.subplots_adjust(left=.08,right=.97,top=.78,bottom=.21,wspace=.15)
    fig.text(.045,.92,'2048 维    /    改变正则系数 C 后的特征排名',weight='bold',fontsize=17,color='#183349')
    for ax,task in zip(axes,TASKS):
        ax.set_title(task.upper() if task=='xor' else 'Ring',loc='left',fontsize=13,weight='bold')
        for arm,color in [('G','#186290'),('G-Time','#da7351')]:
            counts=[r['terminal'] for r in summary if r['task']==task and r['arm']==arm]
            ax.plot(range(len(sweep.GRID)),counts,'o-',label='原 G' if arm=='G' else 'G 换时间 MLP',color=color,lw=2)
        ax.set_xticks(range(len(sweep.GRID)),[f'{m:g}×' for m in sweep.GRID])
        ax.set_xlabel('原固定 C 的倍数')
        ax.axvline(3,lw=.85,ls='--',color='#7c8891')
        ax.set_yticks(range(7))
        ax.set_ylim(-.38,6.38)
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('两列都进前二的次数')
    axes[1].legend(frameon=False,loc='lower left')
    fig.text(.045,.045,'每点 3 个 seed、各 2 个 Fold。0× 为无 ADMM 续训，虚线对应上轮的固定 C。',color='#456079')
    fig.savefig(out/'grid.png',dpi=160)
    plt.close(fig)

    fig,axes=plt.subplots(2,3,figsize=(12.4,6.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.97,top=.79,bottom=.14,hspace=.44,wspace=.12)
    fig.text(.043,.94,'2048 维 XOR    /    两列真值的排名从哪里分开？',fontsize=17,weight='bold',color='#183349')
    fig.text(.043,.884,'每幅图是一组 seed / Fold。显示两列中靠后的名次，越靠上越好。步数 0 是预热结束。',color='#456079')
    for i,ax in enumerate(axes.flat):
        seed,fold=7+i//2,i%2
        ax.set_title(f'{seed} / {fold}',loc='left',fontsize=11,weight='bold')
        for arm,color in [('G','#186290'),('G-Time','#da7351')]:
            for scale,style in [(0,'--'),(1,'-')]:
                ps=[p for p in trajectory if (p['task'],p['seed'],p['fold'],p['arm'],p['multiplier'])==('xor',seed,fold,arm,scale)]
                ax.plot([p['step'] for p in ps],[p['worse'] for p in ps],style,color=color,
                        label=f'{"原 G" if arm=="G" else "G 换时间 MLP"} · {scale:g}× C',lw=1.6)
        ax.set_yscale('log')
        ax.set_ylim(2350,1.65)
        ax.set_yticks([2,10,100,1000],['2','10','100','1000'])
        ax.set_xticks([0,2000,4000,6000])
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,frameon=False,loc='lower center',bbox_to_anchor=(.5,.018))
    fig.savefig(out/'xor_trace.png',dpi=160)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--progress',action='store_true')
    args=parser.parse_args()
    rows,trajectory=gather(args.root,args.progress)
    summary=summarize(rows)
    print('Verified',len(rows),'ranking records')
    for r in summary:
        print(r['task'],r['arm'],r['multiplier'],r['terminal'],r['n'],r['any_top2'])
    if args.progress:
        return
    if not args.out:
        parser.error('--out required')
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('paired',rows),('summary',summary),('trajectory',trajectory)]:
        with (args.out/f'{name}.csv').open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    plot(args.out,summary,trajectory)


if __name__=='__main__':
    main()
