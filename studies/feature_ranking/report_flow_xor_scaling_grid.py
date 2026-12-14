"""Verify the XOR scaling grid and report paired effects of more training rows."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_xor_scaling_grid as run


def collect(root, allow_partial=False):
    manifest = root/'manifest.json'
    meta = run.base.read(manifest)
    assert meta==run.protocol()
    stamp = run.base.stamp(manifest)
    rows = []
    for name,dim,case,_,_,_,identity in run.cases():
        expected = meta['refs'][name]
        for n in run.ROWS:
            path = root/f'{name}-n{n}.json'
            if allow_partial and not path.is_file():
                continue
            q = run.base.read(path)
            assert q['identity']==identity and q['dim']==dim and q['rows']==n and q['manifest_sha256']==stamp
            assert q['dev_sha256']==expected['dev_sha256']
            assert q['fit_sha256']==expected['fit_small_sha256' if n==run.ROWS[0] else 'fit_large_sha256']
            final = q['final']
            for kind in ('effective','gate'):
                res = final[kind]
                assert run.prior.paired.ranking(np.array(res['scores']),case['permutation'])==res
            np.testing.assert_allclose(final['effective']['scores'],np.array(final['a'])*final['gate']['scores'],rtol=1e-6)
            ranks = final['effective']['truth_ranks']
            assert q['points'][-1]['ranks']==ranks
            if q['reference']:
                assert n==run.ROWS[0] and q['reference']==expected['reference']
                archived = run.reuse(q['reference'])
                assert all(q[k]==v for k,v in archived.items())
            else:
                assert tuple(p['step'] for p in q['points'])==run.STEPS
                assert tuple(p['step'] for p in q['probes'])==run.PROBES
            probe = q['probes'][-1]
            truth_delta = float(np.mean(probe['truth']['deltas']))
            noise_delta = max(abs(np.mean(pair['deltas'])) for pair in probe['noise'])
            rows.append(dict(dim=dim,rows=n,**identity,rank1=ranks[0],rank2=ranks[1],hit=int(max(ranks)<=2),
                             gate_hit=int(max(final['gate']['truth_ranks'])<=2),
                             first_z=q['points'][1]['active_z'],true_pair_delta_mse=truth_delta,
                             max_noise_delta_mse=noise_delta,learned=int(truth_delta-noise_delta>.1),
                             validation_mse=final['dev'],dev_sha256=q['dev_sha256'],fit_sha256=q['fit_sha256'],
                             reused=int(q['reference'] is not None),seconds=q.get('seconds'),
                             source=path.as_posix(),sha256=run.base.stamp(path)))
    assert allow_partial or len(rows)==180
    return rows


def summarize(rows):
    cells,paired,seeds = [],[],[]
    for dim in run.DIMS:
        tables = {}
        for n in run.ROWS:
            group = [r for r in rows if (r['dim'],r['rows'])==(dim,n)]
            tables[n] = {(r['seed'],r['fold']):r for r in group}
            if not group:
                continue
            worst = [max(r['rank1'],r['rank2']) for r in group]
            cells.append(dict(dim=dim,rows=n,folds=len(group),top2=sum(r['hit'] for r in group),
                              learned=sum(r['learned'] for r in group),gate_top2=sum(r['gate_hit'] for r in group),
                              median_worse_rank=float(np.median(worst)),first_all_z_zero=sum(r['first_z']==0 for r in group),
                              validation_mse_median=float(np.median([r['validation_mse'] for r in group]))))
            for seed in run.SEEDS:
                seed_rows = [r for r in group if r['seed']==seed]
                if not seed_rows:
                    continue
                seeds.append(dict(dim=dim,rows=n,seed=seed,folds=len(seed_rows),top2=sum(r['hit'] for r in seed_rows)))
        small,large = (tables[n] for n in run.ROWS)
        overlap = [(small[k],large[k]) for k in sorted(small.keys()&large.keys())]
        for a,b in overlap:
            assert a['dev_sha256']==b['dev_sha256'] and a['split_sha256']==b['split_sha256']
        if overlap:
            paired.append(dict(dim=dim,folds=len(overlap),small_hits=sum(a['hit'] for a,b in overlap),
                               large_hits=sum(b['hit'] for a,b in overlap),
                               gained=sum(b['hit']>a['hit'] for a,b in overlap),
                               lost=sum(a['hit']>b['hit'] for a,b in overlap),
                               learned_gained=sum(b['learned']>a['learned'] for a,b in overlap),
                               learned_lost=sum(a['learned']>b['learned'] for a,b in overlap)))
    return cells,paired,seeds


def draw(cells,seeds,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family']='Microsoft YaHei'
    color = {705:'#126883',2820:'#ad5935'}
    fig,axes = plt.subplots(1,2,figsize=(11,4.8),sharex=True)
    fig.subplots_adjust(left=.08,right=.97,top=.76,bottom=.18,wspace=.27)
    fig.text(.08,.92,'XOR  /  特征维数与训练样本量',weight='bold',fontsize=17)
    fig.text(.08,.85,'相同架构、C 和验证集。每个点含 6 个数据 seed、18 个 Fold。')
    for n in run.ROWS:
        group = [r for r in cells if r['rows']==n]
        for i,metric in enumerate(('top2','learned')):
            axis = axes[i]
            axis.plot(run.DIMS,[r[metric]/r['folds'] for r in group],color=color[n],marker='o',lw=2,label=f'{n:,} 行')
            if metric=='top2':
                for seed in run.SEEDS:
                    seed_points = [r for r in seeds if (r['seed'],r['rows'])==(seed,n)]
                    axis.plot(run.DIMS,[r['top2']/r['folds'] for r in seed_points],color=color[n],alpha=.15,lw=.8)
        for axis in axes:
            axis.set_xscale('log',base=2)
            axis.set_xticks(run.DIMS,[str(d) for d in run.DIMS])
            axis.set_ylim(-.035,1.04)
            axis.set_xlabel('输入特征数')
            axis.grid(alpha=.16)
            axis.spines[['top','right']].set_visible(False)
    axes[0].set_title('两列真值都进 Top-2',loc='left',weight='bold')
    axes[1].set_title('终点明显依赖真值对',loc='left',weight='bold')
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper right',bbox_to_anchor=(.97,.905),ncol=2,frameon=False)
    fig.savefig(out/'scaling.png',dpi=155)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--partial',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows = collect(args.root,args.partial)
    cells,paired,seeds = summarize(rows)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('folds',rows),('cells',cells),('paired-sample-effect',paired),('by-seed',seeds)]:
        if not data:
            continue
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
    if not args.partial:
        assert all(r['folds']==18 for r in cells+paired)
        draw(cells,seeds,args.out)
    print('Coverage',len(rows),'/ 180',flush=True)
    for row in paired:
        print(row)


if __name__=='__main__':
    main()
