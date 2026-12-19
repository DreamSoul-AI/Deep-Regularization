"""Recompute paired Top-2 results, gate trajectories and permutation diagnostics."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_stem_interventions as run
from .report_flow_response_threshold import final_streak


def read_branch(root, name, dim, arm, identity, ref, stamp, permutation, old):
    path = root/f'{name}-{arm}.json'
    q = run.base.read(path)
    assert q['dim']==dim and q['identity']==identity and q['arm']==arm
    assert q['reference']==ref['sha256'] and q['manifest_sha256']==stamp
    if 'reused' in q:
        assert arm=='live' and q['reused']==ref['probes_sha256']
    final = q['final']
    for name in ('effective','gate'):
        scores = final[name]
        assert run.previous.paired.ranking(np.array(scores['scores']),permutation)==scores
    np.testing.assert_allclose(final['effective']['scores'],np.array(final['a'])*final['gate']['scores'],rtol=1e-6)
    if arm=='live':
        assert final['effective']['scores']==old['final']['scores'] and final['dev']==old['final']['dev']
    elif arm=='frozen-projection':
        assert q['median_projection_change']==0 and q['truth_projection_change']==[0,0]
    else:
        assert q['median_projection_change']>0
    assert tuple(p['step'] for p in q['points'])==run.OBSERVE_STEPS
    assert tuple(p['step'] for p in q['probes'])==run.PROBE_STEPS
    assert q['points'][0]['ranks']==old['warm']['truth_ranks']
    assert q['points'][-1]['ranks']==final['effective']['truth_ranks']
    return q,path


def collect(root):
    manifest = root/'manifest.json'
    meta = run.base.read(manifest)
    assert meta==run.protocol()
    stamp = run.base.stamp(manifest)
    rankings, trajectory, probes = [], [], []
    for name,dim,case,_,_,identity in run.parent.cases():
        ref = meta['refs'][name]
        root_old = Path(ref['path'])
        assert run.base.stamp(root_old)==ref['sha256']
        old = run.base.read(root_old)
        live = None
        for arm in run.ARMS:
            q,path = read_branch(root,name,dim,arm,identity,ref,stamp,case['permutation'],old)
            if arm=='live':
                live = q
            else:
                assert q['probes'][0]==live['probes'][0]
                assert q['points'][0]['g']==live['points'][0]['g']
            common = dict(dim=dim,**identity,arm=arm)
            signal_probes = []
            for p in q['probes']:
                expected = np.array(p['truth']['deltas'])
                noise = np.array([n['deltas'] for n in p['noise']])
                assert expected.shape==(8,) and noise.shape==(8,8)
                signal_probes.append(dict(**common,step=p['step'],base_mse=p['baseline_mse'],
                                          truth_delta_mse=expected.mean(),noise_max_abs_delta_mse=np.abs(noise.mean(1)).max()))
            probes.extend(signal_probes)
            for p in q['points']:
                trajectory.append(dict(**common,step=p['step'],g1=p['g'][0],g2=p['g'][1],
                                       a1=p['a'][0] if 'a' in p else None,a2=p['a'][1] if 'a' in p else None,
                                       rank1=p['ranks'][0],rank2=p['ranks'][1],margin=p['margin'],
                                       z1=p.get('z',[None,None])[0],z2=p.get('z',[None,None])[1],
                                       threshold1=p.get('threshold',[None,None])[0],threshold2=p.get('threshold',[None,None])[1],
                                       active_z=p.get('active_z')))
            final = q['final']
            ranks = final['effective']['truth_ranks']
            gate_ranks = final['gate']['truth_ranks']
            gate_start = final_streak([min(abs(g) for g in p['g'])>.1 for p in q['points']])
            probe_start = final_streak([p['truth_delta_mse']>p['noise_max_abs_delta_mse']+.1 for p in signal_probes])
            rankings.append(dict(**common,rank1=ranks[0],rank2=ranks[1],hit=int(max(ranks)<=2),
                                 gate_rank1=gate_ranks[0],gate_rank2=gate_ranks[1],gate_hit=int(max(gate_ranks)<=2),
                                 dev=final['dev'],margin=q['points'][-1]['margin'],
                                 first_top2=next((p['step'] for p in q['points'] if max(p['ranks'])<=2),None),
                                 gate_persistent=None if gate_start is None else q['points'][gate_start]['step'],
                                 probe_persistent=None if probe_start is None else signal_probes[probe_start]['step'],
                                 final_truth_delta=signal_probes[-1]['truth_delta_mse'],
                                 median_projection_change=q.get('median_projection_change'),
                                 source=path.as_posix(),sha256=run.base.stamp(path)))
    assert len(rankings)==72 and len(trajectory)==72*len(run.OBSERVE_STEPS) and len(probes)==72*len(run.PROBE_STEPS)
    return rankings,trajectory,probes


def summarize(rows):
    results = []
    for dim in (1024,2048):
        for task in ('ring','xor'):
            cases = [r for r in rows if (r['dim'],r['task'])==(dim,task)]
            live = {(r['seed'],r['fold']):r for r in cases if r['arm']=='live'}
            for arm in run.ARMS:
                branch = {(r['seed'],r['fold']):r for r in cases if r['arm']==arm}
                assert len(branch)==6 and branch.keys()==live.keys()
                added = [f'{s}/{f}' for (s,f),r in branch.items() if r['hit'] and not live[s,f]['hit']]
                lost = [f'{s}/{f}' for (s,f),r in branch.items() if not r['hit'] and live[s,f]['hit']]
                results.append(dict(dim=dim,task=task,arm=arm,top2=sum(r['hit'] for r in branch.values()),
                                    gate_top2=sum(r['gate_hit'] for r in branch.values()),
                                    added=' '.join(added),lost=' '.join(lost),
                                    dev_median=float(np.median([r['dev'] for r in branch.values()]))))
    return results


def draw(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family']='Microsoft YaHei'
    arms = dict(live=('#176683','原前置 AdaLN'),quadratic=('#aa542f','低秩二次残差'),
                **{'frozen-projection':('#368047','冻结逐列投影')})
    for dim,task in [(1024,'ring'),(2048,'xor')]:
        group = [r for r in rows if (r['dim'],r['task'])==(dim,task)]
        fig,axes = plt.subplots(2,3,figsize=(12,6),sharex=True,sharey=True)
        fig.subplots_adjust(left=.075,right=.98,top=.76,bottom=.13,hspace=.32,wspace=.16)
        fig.text(.075,.91,f'{dim} {task.upper()}  /  入口消融',weight='bold',fontsize=17)
        fig.text(.075,.85,'两列真值中较小的 gate 绝对值')
        folds = sorted({(r['seed'],r['fold']) for r in group})
        for axis,(seed,fold) in zip(axes.flat,folds,strict=True):
            axis.set_title(f'seed {seed} / Fold {fold}',loc='left',fontsize=10,weight='bold')
            for arm,(color,label) in arms.items():
                traces = [r for r in group if (r['seed'],r['fold'],r['arm'])==(seed,fold,arm)]
                axis.plot([r['step'] for r in traces],[min(abs(r['g1']),abs(r['g2'])) for r in traces],
                          color=color,label=label,lw=1.2)
            axis.axhline(.1,ls=':',color='#718296',lw=.8)
            axis.set_xticks([0,2000,4000,6000])
            axis.grid(alpha=.15)
            axis.spines[['top','right']].set_visible(False)
        handles,labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper right',bbox_to_anchor=(.98,.915),ncol=3,frameon=False)
        fig.text(.075,.045,'横轴为 ADMM 步数，0 为 Y 预热末。虚线对应 gate 的 0.1 判据。',fontsize=9)
        fig.savefig(out/f'{dim}-{task}-gate.png',dpi=155)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rankings,trajectory,probes = collect(args.root)
    summary = summarize(rankings)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('ranking',rankings),('trajectory',trajectory),('permutation',probes),('summary',summary)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    draw(trajectory,args.out)
    for row in summary:
        print(row)


if __name__=='__main__':
    main()
