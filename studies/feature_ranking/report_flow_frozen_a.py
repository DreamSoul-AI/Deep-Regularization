"""Recompute Top-2 and summarize when the truth gates diverge."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_frozen_a as run


def probe_fields(probe):
    truth = np.array(probe['truth']['deltas'])
    noise = np.array([x['deltas'] for x in probe['noise']])
    assert truth.shape==(8,) and noise.shape==(8,8)
    noise_pair_means = noise.mean(axis=1)
    return dict(baseline_mse=probe['baseline_mse'],truth_delta=truth.mean(),
                noise_median=np.median(noise_pair_means),noise_max=noise_pair_means.max(),
                truth_exceeds_noise_max=int(truth.mean()>noise_pair_means.max()))


def first_window(delta):
    """First one-based step of 32 consecutive differences of at least 0.01."""
    windows = np.lib.stride_tricks.sliding_window_view(delta >= .01,32)
    matching = np.flatnonzero(windows.all(axis=1))
    return int(matching[0]+1) if len(matching) else None


def collect(root):
    meta = run.base.read(root/'manifest.json')
    assert meta==run.protocol()
    stamp = run.base.stamp(root/'manifest.json')
    rows, divergence, probes, trajectory = [], [], [], []
    for name,_,case,_,_,identity in run.paired.cases():
        if identity['task']!='xor':
            continue
        path = root/f'{name}.json'
        ref = meta['refs'][name]
        q = run.base.read(path)
        assert q['identity']==identity and q['manifest_sha256']==stamp and q['reference']==ref['sha256']
        assert tuple(a['arm'] for a in q['arms'])==run.ARMS
        assert all(a['points'][0]==q['arms'][0]['points'][0] for a in q['arms'])
        sha = run.base.stamp(path)
        probes.append(dict(**identity, stage='warm', **probe_fields(q['warm_probe'])))
        live_trace = np.array(q['arms'][0]['gate_trace'])
        for a in q['arms']:
            arm = a['arm']
            final = a['final']
            score = np.array(final['effective']['scores'])
            for key in ('gate','effective'):
                stored = final[key]
                assert run.paired.ranking(np.array(stored['scores']),case['permutation'])==stored
            np.testing.assert_allclose(score,np.array(final['gate']['scores'])*final['a'],rtol=1e-6)
            assert [p['step'] for p in a['points']]==meta['steps_observed']
            x1,x2 = final['effective']['truth_ranks']
            g1,g2 = final['gate']['truth_ranks']
            points = a['points']
            seen = next((p['step'] for p in points if max(p['ranks'][:2])<=2),None)
            rows.append(dict(**identity,arm=arm,x1=x1,x2=x2,g1=g1,g2=g2,hit=int(max(x1,x2)<=2),
                             gate_hit=int(max(g1,g2)<=2),first_hit=seen,dev=final['dev'],
                             source=path.as_posix(),sha256=sha))
            probes.append(dict(**identity, stage=arm, **probe_fields(a['probe'])))
            trace,task,admm = [np.array(a[k]) for k in ('gate_trace','task_grad','admm_grad')]
            assert trace.shape==task.shape==admm.shape==(6000,3)
            if arm!='live':
                delta = np.max(np.abs(trace[:,:2]-live_trace[:,:2]),axis=1)
                first = np.flatnonzero(delta>0)
                divergence.append(dict(**identity,arm=arm,first_numeric=int(first[0]+1) if len(first) else None,
                                       first_sustained=first_window(delta),
                                       max_difference_through_first_update=delta[:32].max()))
            previous = 0
            for p in points:
                step = p['step']
                cols = dict(g_x1=p['g'][0],g_x2=p['g'][1],a_x1=p['a'][0],a_x2=p['a'][1],
                            rank_x1=p['ranks'][0],rank_x2=p['ranks'][1],
                            noise_id=p['ids'][3],noise_score=p['score'][3],
                            z_x1=None,z_x2=None,threshold_x1=None,threshold_x2=None,active_z=p.get('active_z'))
                if 'z' in p:
                    for k in ('z','threshold'):
                        cols[f'{k}_x1'],cols[f'{k}_x2']=p[k][:2]
                if step:
                    chunk = slice(previous,step)
                    for label,g in [('task',task),('admm',admm)]:
                        cols[f'{label}_x1'],cols[f'{label}_x2']=g[chunk,:2].mean(axis=0)
                        cols[f'{label}_rms_x1'],cols[f'{label}_rms_x2']=np.sqrt((g[chunk,:2]**2).mean(axis=0))
                    np.testing.assert_allclose(trace[step-1,:2],p['g'][:2],rtol=0,atol=0)
                else:
                    for label in ('task','admm','task_rms','admm_rms'):
                        cols[f'{label}_x1']=cols[f'{label}_x2']=None
                trajectory.append(dict(**identity,arm=arm,step=step,**cols))
                previous = step
    assert len(rows)==18 and len(probes)==24 and len(divergence)==12
    return rows, probes, divergence, trajectory


def plot(rows,trajectory,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes=plt.subplots(2,3,figsize=(12,6.7),sharex=True,sharey=True)
    fig.subplots_adjust(left=.085,right=.97,top=.79,bottom=.13,hspace=.38,wspace=.2)
    fig.text(.08,.932,'2048 XOR：同一预热状态后，两列真值的 gate',weight='bold',fontsize=17)
    fig.text(.08,.879,'每种颜色对应一组训练，实线为第一列，虚线为第二列。纵轴是 gate 绝对值。')
    colors=dict(live='#176683',frozen='#b05822',off='#387743')
    nicknames=dict(live='实时 A',frozen='固定 A',off='无 ADMM')
    folds=sorted({(r['seed'],r['fold']) for r in rows})
    for axis,(seed,fold) in zip(axes.flat,folds,strict=True):
        axis.set_title(f'seed {seed} / Fold {fold}',loc='left',fontsize=11,weight='bold')
        for arm in run.ARMS:
            group=[r for r in trajectory if (r['seed'],r['fold'],r['arm'])==(seed,fold,arm)]
            t=[r['step'] for r in group]
            for i,style in [(1,'-'),(2,'--')]:
                axis.plot(t,[abs(r[f'g_x{i}']) for r in group],style,color=colors[arm],lw=1.05,
                          label=nicknames[arm] if i==1 else None)
        axis.grid(alpha=.18)
        axis.spines[['top','right']].set_visible(False)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper right',bbox_to_anchor=(.97,.889),ncol=3,frameon=False)
    fig.text(.085,.044,'横轴为续训步数，0 是 Y 预热末。三组共享预热模型和 AdamW 状态。')
    fig.savefig(out/'gate-trajectories.png',dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows,probes,divergence,trajectory = collect(args.root)
    args.out.mkdir(parents=True,exist_ok=True)
    for stem,records in [('ranking',rows),('permutation',probes),('divergence',divergence),('trajectory',trajectory)]:
        with (args.out/f'{stem}.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    plot(rows,trajectory,args.out)
    for arm in run.ARMS:
        group=[r for r in rows if r['arm']==arm]
        print(arm, 'top-2',sum(r['hit'] for r in group),'gate-only',sum(r['gate_hit'] for r in group))
    for r in probes:
        if r['stage']=='warm':
            print('warm', r['seed'],r['fold'],r['truth_delta'],r['noise_median'],r['noise_max'])


if __name__=='__main__':
    main()
