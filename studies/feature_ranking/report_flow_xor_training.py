"""Verify the 2048 XOR training ablations and recompute paired contrasts."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_xor_training as run


def read_result(path, source, arm, stamp, c, perm):
    q = run.base.read(path)
    assert all(q[k]==v for k,v in source.items())
    assert q['arm']==arm and q['c']==c and q['manifest_sha256']==stamp
    result = q['final']
    for kind in ('effective','gate'):
        record = result[kind]
        assert run.prior.paired.ranking(np.array(record['scores']),perm)==record
    np.testing.assert_allclose(result['effective']['scores'],np.array(result['a'])*result['gate']['scores'],rtol=1e-6)
    assert result['dev']>=0 and np.isfinite(result['dev'])
    assert q['points'][-1]['ranks']==result['effective']['truth_ranks']
    assert q['probes'][-1]['step']==6000
    if (q['reused'] or arm=='original' and source['cohort']=='evaluation') and not q.get('replayed'):
        reference = Path(source['reference']['path'])
        assert run.base.stamp(reference)==source['reference']['sha256']
        archived = run.base.read(reference)
        assert result==archived['final']
        if q['reused']:
            assert q['points']==archived['points'] and q['probes']==archived['probes']
    if not q['reused']:
        updates = q['updates']
        assert tuple(p['step'] for p in updates)==run.PROX_STEPS
        assert tuple(p['step'] for p in q['points'])==run.STEPS
        assert tuple(p['step'] for p in q['probes'])==run.PROBES
        assert all(p['c']==run.c_at(arm,c,p['step']) for p in updates)
        expected_lr = [run.recipe.BASE_LR*(1-.5*max(0,p['step']-3000)/3000) if arm=='lr-decay'
                       else run.recipe.BASE_LR for p in updates]
        np.testing.assert_allclose([p['lr'] for p in updates],expected_lr,rtol=1e-6,atol=0)
    return q


def collect(root):
    manifest = root/'manifest.json'
    meta = run.base.read(manifest)
    assert meta==run.protocol()
    stamp = run.base.stamp(manifest)
    choice = run.base.read(root/'selection.json')
    assert choice==run.select_c(root,meta,stamp)
    rows,curves = [],[]
    for cohort in ('development','evaluation'):
        arms = list(run.FIXED) if cohort=='development' else [*run.FIXED,*run.INTERVENTIONS]
        for key,case,_,_,_,identity in run.cases(cohort):
            perm = case['permutation']
            cols = np.argsort(perm)[:2]
            for n in run.grid.ROWS:
                tag = f'{key}-n{n}'
                source = meta['sources'][tag]
                replay_root = root/'control-replays'
                marker = replay_root/f'{tag}-manifest.json'
                replacements = {}
                if marker.exists():
                    correction = run.base.read(marker)
                    assert cohort=='evaluation' and correction['manifest_sha256']==stamp
                    replacements = correction['replacements']
                    assert set(replacements)==({'original'} if correction['matched_warm'] else set(arms))
                records = {}
                for arm in arms:
                    c = run.recipe.C*run.FIXED[arm] if arm in run.FIXED else choice['c']
                    path = root/f'{tag}-{arm}.json'
                    if arm in replacements:
                        replacement = replacements[arm]
                        path = replay_root/replacement['path']
                        assert run.base.stamp(path)==replacement['sha256']
                    q = read_result(path,source,arm,stamp,c,perm)
                    assert bool(q.get('replayed'))==(arm in replacements)
                    records[arm] = q
                    ranks = q['final']['effective']['truth_ranks']
                    scores = np.asarray(q['final']['effective']['scores'])
                    noise = scores[perm>=2].max()
                    common = dict(**identity,cohort=cohort,rows=n,arm=arm,c=c)
                    effect = []
                    for probe in q['probes']:
                        truth = float(np.mean(probe['truth']['deltas']))
                        biggest = max(abs(np.mean(p['deltas'])) for p in probe['noise'])
                        effect.append((probe['step'],truth-biggest))
                        curves.append(dict(**common,step=probe['step'],truth_delta=truth,noise_delta=biggest,margin=truth-biggest))
                    updates = q.get('updates')
                    first_sustained = next((step for i,(step,_) in enumerate(effect)
                                            if all(value>.1 for _,value in effect[i:])),None)
                    rows.append(dict(**common,rank1=ranks[0],rank2=ranks[1],hit=int(max(ranks)<=2),
                                     learned=int(effect[-1][1]>.1),probe_margin=effect[-1][1],
                                     first_sustained_probe=first_sustained,dev=q['final']['dev'],
                                     rank_margin=float(scores[cols].min()-noise),
                                     relative_rank_margin=float(scores[cols].min()/noise-1) if noise>0 else None,
                                     first_z=q['points'][1]['active_z'],
                                     tail_truth_flips=sum(p['truth_flips'] for p in updates[-32:]) if updates else None,
                                     tail_support_flips=sum(p['support_flips'] for p in updates[-32:]) if updates else None,
                                     reused=int(q['reused']),replayed=int(bool(q.get('replayed'))),
                                     source=path.as_posix(),sha256=run.base.stamp(path)))
                reference = records['half']
                for q in records.values():
                    assert q['probes'][0]==reference['probes'][0]
                    assert q['points'][0]['ranks']==reference['points'][0]['ranks']
                    if not q['reused']:
                        assert q['warm']==reference['warm']
    assert len(rows)==240
    return rows,curves,choice


def summarize(rows, choice):
    summary = []
    for n in run.grid.ROWS:
        group = [r for r in rows if r['cohort']=='evaluation' and r['rows']==n]
        arms = {arm:{(r['seed'],r['fold']):r for r in group if r['arm']==arm}
                for arm in (*run.FIXED,*run.INTERVENTIONS)}
        for arm, table in arms.items():
            ref = 'original' if arm in run.FIXED else choice['arm']
            assert len(table)==18 and table.keys()==arms[ref].keys()
            old = arms[ref]
            def gain(key):
                return sum(row[key]>old[pair][key] for pair,row in table.items())

            def loss(key):
                return sum(row[key]<old[pair][key] for pair,row in table.items())

            def seed_delta(seed):
                return sum(row['hit']-old[pair]['hit'] for pair,row in table.items() if pair[0]==seed)

            vals = list(table.values())
            flips = [row['tail_truth_flips'] for row in vals if row['tail_truth_flips'] is not None]
            summary.append(dict(rows=n,arm=arm,reference_arm=ref,folds=len(table),
                                top2=sum(row['hit'] for row in vals),learned=sum(row['learned'] for row in vals),
                                ranked_miss_with_signal=sum(row['learned'] and not row['hit'] for row in vals),
                                gain_top2=gain('hit'),loss_top2=loss('hit'),gain_signal=gain('learned'),loss_signal=loss('learned'),
                                seed_top2_delta=' '.join(str(seed_delta(seed)) for seed in run.grid.SEEDS),
                                first_zero=sum(row['first_z']==0 for row in vals),
                                dev_median=float(np.median([row['dev'] for row in vals])),
                                tail_trace_coverage=len(flips),truth_tail_flips=sum(flips) if len(flips)==18 else None))
    return summary


def draw(summary,choice,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes = plt.subplots(1,2,figsize=(11,5),sharey=True)
    fig.subplots_adjust(left=.08,right=.98,top=.75,bottom=.24,wspace=.15)
    fig.text(.08,.92,'2048 XOR  /  训练阶段对照',weight='bold',fontsize=17)
    fig.text(.08,.86,f"固定 C 选自独立开发集。训练干预共同参照为 {choice['c']:.5f}。")
    names = ('0.5×C0','原 C0','2×C0','渐进 C','低 t','学习率衰减')
    x = np.arange(len(names))
    for ax,n in zip(axes,run.grid.ROWS,strict=True):
        group = [r for r in summary if r['rows']==n]
        ax.bar(x-.16,[r['top2'] for r in group],width=.32,color='#176481',label='两列进 Top-2')
        ax.bar(x+.16,[r['learned'] for r in group],width=.32,color='#ad5935',label='终点明显依赖真值')
        ax.set_title(f'{n:,} 行 · 18 个 Fold',loc='left',weight='bold')
        ax.set_xticks(x,names,rotation=32,ha='right')
        ax.set_yticks(range(0,19,3))
        ax.grid(axis='y',alpha=.2)
        ax.spines[['right','top']].set_visible(False)
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,frameon=False,loc='upper right',bbox_to_anchor=(.98,.93))
    fig.savefig(out/'training-comparison.png',dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows,curves,choice = collect(args.root)
    summary = summarize(rows,choice)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,data in [('ranking',rows),('permutation',curves),('summary',summary)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as file:
            writer = csv.DictWriter(file,fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
    draw(summary,choice,args.out)
    print('Selection',choice)
    for row in summary:
        print(row)


if __name__=='__main__':
    main()
