"""Recompute rankings and threshold contrasts for the channel-norm experiment."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_column_norm_threshold as run
from .report_flow_frozen_a import first_window
from .report_flow_response_threshold import final_streak


def collect(root):
    manifest = root/'manifest.json'
    meta = run.base.read(manifest)
    assert meta==run.protocol()
    stamp = run.base.stamp(manifest)
    ranking, trajectory, warm = [], [], []
    for name,dim,case,_,_,identity in run.prior.paired.cases():
        if name not in meta['refs']:
            continue
        ref = meta['refs'][name]
        path = root/f'{name}.json'
        raw = run.base.read(path)
        assert raw['dim']==dim and raw['identity']==identity and raw['manifest_sha256']==stamp
        assert raw['reference']==ref['sha256'] and tuple(a['arm'] for a in raw['arms'])==run.ARMS
        reference = Path(ref['path'])
        assert run.base.stamp(reference)==ref['sha256']
        live = run.base.read(reference)['arms'][0]
        source = run.base.stamp(path)
        lengths = np.array(raw['warm_column_lengths'])
        assert lengths.shape==(dim,8) and np.isfinite(lengths).all() and (lengths>=0).all()
        names = case['permutation']+1
        energy = (lengths**2).sum(axis=1)
        effective_channels = lengths.sum(axis=1)**2/energy
        peak_energy = lengths.max(axis=1)**2/energy
        peak_channel = lengths.argmax(axis=1)+1
        assert ((effective_channels>=1-1e-6)&(effective_channels<=8+1e-6)).all()
        for original,eff,peak,channel in zip(names,effective_channels,peak_energy,peak_channel,strict=True):
            warm.append(dict(seed=identity['seed'],fold=identity['fold'],feature=original,
                             effective_channels=eff,peak_energy_fraction=peak,peak_channel=channel))
        for branch in (live,*raw['arms']):
            arm = branch['arm']
            final = branch['final']
            for kind in ('effective','gate'):
                rank = final[kind]
                assert run.prior.paired.ranking(np.array(rank['scores']),case['permutation'])==rank
            np.testing.assert_allclose(final['effective']['scores'],np.array(final['a'])*final['gate']['scores'],rtol=1e-6)
            trace = np.array(branch['gate_trace'])
            assert trace.shape==(run.prior.STEPS,2) and np.isfinite(trace).all()
            assert branch['probes'][0]==live['probes'][0] and branch['points'][0]==live['points'][0]
            steps = branch['points']
            assert tuple(p['step'] for p in steps)==run.prior.STAGE_STEPS
            np.testing.assert_allclose([p['median'] for p in steps[1:]],
                                       [p['median'] for p in live['points'][1:]],rtol=1e-6,atol=0)
            probes = {p['step']:p for p in branch['probes']}
            assert tuple(probes)==run.response.PROBE_STEPS
            margins = {}
            for p in steps:
                step = p['step']
                if step:
                    np.testing.assert_array_equal(trace[step-1],p['g'])
                strengths = p.get('column_scale',p.get('a',[None,None]))
                threshold = p.get('threshold',[None,None])
                row = dict(seed=identity['seed'],fold=identity['fold'],arm=arm,step=step,
                           g1=p['g'][0],g2=p['g'][1],rank1=p['ranks'][0],rank2=p['ranks'][1],
                           median=p.get('median'),threshold1=threshold[0],threshold2=threshold[1],
                           scale1=strengths[0],scale2=strengths[1],active_z=p.get('active_z'),
                           truth_delta_mse=None,noise_max_abs_delta_mse=None)
                if step in probes:
                    probe = probes[step]
                    truth = float(np.mean(probe['truth']['deltas']))
                    noise = max(abs(np.mean(pair['deltas'])) for pair in probe['noise'])
                    row.update(truth_delta_mse=truth,noise_max_abs_delta_mse=noise)
                    margins[step] = truth-noise
                trajectory.append(row)
            assert steps[-1]['ranks']==final['effective']['truth_ranks']
            hits = final['effective']['truth_ranks']
            gate = final['gate']['truth_ranks']
            start = final_streak(np.abs(trace).min(axis=1)>.1)
            probe_start = final_streak([m>.1 for m in margins.values()])
            delta = np.abs(trace-np.array(live['gate_trace'])).max(axis=1)
            ranking.append(dict(**identity,arm=arm,rank1=hits[0],rank2=hits[1],hit=int(max(hits)<=2),
                                gate_rank1=gate[0],gate_rank2=gate[1],gate_hit=int(max(gate)<=2),
                                first_sustained_diff=first_window(delta),
                                gate_persistent=None if start is None else start+1,
                                probe_persistent=None if probe_start is None else list(margins)[probe_start],
                                truth_delta_mse=trajectory[-1]['truth_delta_mse'],
                                final_active_z=steps[-1]['active_z'],
                                max_columns_outside_bounds=max(p['outside_original_bounds'] for p in steps[1:]),
                                source=(reference if arm=='live' else path).as_posix(),
                                sha256=(ref['sha256'] if arm=='live' else source)))
    assert len(ranking)==18 and len(trajectory)==18*len(run.prior.STAGE_STEPS)
    return ranking,trajectory,warm


def draw(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family']='Microsoft YaHei'
    fig, axes = plt.subplots(2,3,figsize=(12,6),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.98,top=.76,bottom=.13,hspace=.32,wspace=.16)
    fig.text(.075,.91,'2048 XOR  /  逐通道范数进入阈值',weight='bold',fontsize=17)
    fig.text(.075,.85,'两列真值中较小的 gate 绝对值')
    folds = sorted({(r['seed'],r['fold']) for r in rows})
    for axis,(seed,fold) in zip(axes.flat,folds,strict=True):
        axis.set_title(f'seed {seed} / Fold {fold}',loc='left',fontsize=10,weight='bold')
        for arm,color,label in [('live','#176683','Frobenius'),('column-sum','#aa542f','列范数和'),
                                ('column-max','#368047','最大列范数')]:
            group = [r for r in rows if (r['seed'],r['fold'],r['arm'])==(seed,fold,arm)]
            axis.plot([r['step'] for r in group],[min(abs(r['g1']),abs(r['g2'])) for r in group],
                      color=color,label=label,lw=1.2)
        axis.axhline(.1,ls=':',color='#718296',lw=.8)
        axis.set_xticks([0,2000,4000,6000])
        axis.grid(alpha=.15)
        axis.spines[['top','right']].set_visible(False)
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper right',bbox_to_anchor=(.98,.915),ncol=3,frameon=False)
    fig.text(.075,.045,'横轴为 ADMM 步数，0 为 Y 预热末。虚线标记 gate 持续高于 0.1 的判据。',fontsize=9)
    fig.savefig(out/'gate.png',dpi=155)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ranking,trajectory,warm = collect(args.root)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('ranking',ranking),('trajectory',trajectory),('warm-shape',warm)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    draw(trajectory,args.out)
    for r in ranking:
        print(*(r[k] for k in ('seed','fold','arm','rank1','rank2','gate_rank1','gate_rank2',
                               'first_sustained_diff','gate_persistent','probe_persistent','truth_delta_mse',
                               'max_columns_outside_bounds')))


if __name__=='__main__':
    main()
