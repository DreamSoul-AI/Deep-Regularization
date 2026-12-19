"""Verify the paired RMS-threshold runs and export ranking and probe traces."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_response_threshold as run


def final_streak(condition):
    misses = np.flatnonzero(~np.asarray(condition, dtype=bool))
    start = int(misses[-1]+1) if len(misses) else 0
    return start if start<len(condition) else None


def collect(root):
    meta = run.base.read(root/'manifest.json')
    assert meta==run.protocol()
    stamp = run.base.stamp(root/'manifest.json')
    ranking, traces, probes = [], [], []
    for name,dim,case,_,_,identity in run.prior.paired.cases():
        if name not in meta['refs']:
            continue
        ref = meta['refs'][name]
        path = root/f'{name}.json'
        raw = run.base.read(path)
        src = run.base.stamp(path)
        old = run.base.read(Path(ref['path']))['arms'][0]
        assert raw['dim']==dim and raw['identity']==identity and raw['manifest_sha256']==stamp
        assert raw['reference']==ref['sha256'] and tuple(a['arm'] for a in raw['arms'])==run.ARMS
        assert raw['arms'][0]['final']==old['final'] and raw['arms'][0]['gate_trace']==old['gate_trace']
        for arm in raw['arms']:
            key = arm['arm']
            trace = np.array(arm['gate_trace'])
            assert trace.shape==(run.prior.STEPS,2) and np.isfinite(trace).all()
            points = arm['points']
            assert tuple(p['step'] for p in points)==run.prior.STAGE_STEPS
            np.testing.assert_allclose([p['median'] for p in points[1:]],
                                       [p['median'] for p in old['points'][1:]],rtol=1e-6,atol=0)
            final = arm['final']
            for score in ('effective','gate'):
                q = final[score]
                assert run.prior.paired.ranking(np.array(q['scores']),case['permutation'])==q
            np.testing.assert_allclose(final['effective']['scores'],np.array(final['a'])*final['gate']['scores'],rtol=1e-6)
            for p in points:
                step = p['step']
                if step:
                    np.testing.assert_array_equal(trace[step-1],p['g'])
                traces.append(dict(seed=identity['seed'],fold=identity['fold'],arm=key,step=step,
                                   g1=p['g'][0],g2=p['g'][1],rank1=p['ranks'][0],rank2=p['ranks'][1],
                                   margin=p['margin'],median=p.get('median'),
                                   threshold1=p.get('threshold',[None,None])[0],threshold2=p.get('threshold',[None,None])[1],
                                   active_z=p.get('active_z')))
            assert tuple(p['step'] for p in arm['probes'])==run.PROBE_STEPS
            these_probes = []
            for p in arm['probes']:
                truth = float(np.mean(p['truth']['deltas']))
                strongest_noise = max(abs(np.mean(n['deltas'])) for n in p['noise'])
                these_probes.append(dict(seed=identity['seed'],fold=identity['fold'],arm=key,step=p['step'],
                                         truth_delta_mse=truth,noise_max_abs_delta_mse=strongest_noise,
                                         baseline_mse=p['baseline_mse']))
            probes.extend(these_probes)
            strength = np.abs(trace).min(axis=1)
            start = final_streak(strength>.1)
            large = final_streak([p['truth_delta_mse']>p['noise_max_abs_delta_mse']+.1 for p in these_probes])
            ranks = final['effective']['truth_ranks']
            gate = final['gate']['truth_ranks']
            ranking.append(dict(**identity,arm=key,rank1=ranks[0],rank2=ranks[1],hit=int(max(ranks)<=2),
                                gate_rank1=gate[0],gate_rank2=gate[1],gate_hit=int(max(gate)<=2),
                                gate_persistent=None if start is None else start+1,
                                first_top2=next((p['step'] for p in points if max(p['ranks'])<=2),None),
                                probe_persistent=None if large is None else these_probes[large]['step'],
                                final_truth_delta_mse=these_probes[-1]['truth_delta_mse'],
                                final_noise_max_abs_delta_mse=these_probes[-1]['noise_max_abs_delta_mse'],
                                final_active_z=points[-1]['active_z'],
                                max_columns_outside_bounds=max(p['outside_original_bounds'] for p in points[1:]),
                                source=path.as_posix(), sha256=src))
    assert len(ranking)==12 and len(probes)==12*len(run.PROBE_STEPS)
    return ranking, traces, probes


def draw(traces, probes, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams['font.family'] = 'Microsoft YaHei'
    folds = sorted({(r['seed'],r['fold']) for r in traces})
    colors = {'live':'#176683','response-rms':'#aa542f'}
    names = {'live':'原实时 A','response-rms':'响应 RMS'}
    for data, filename, caption, values, line in (
        (traces,'gate.png','两列真值中较小的 gate 绝对值',lambda p:min(abs(p['g1']),abs(p['g2'])),.1),
        (probes,'permutation.png','打乱两列真值后 MSE 增量 − 噪声对最大绝对增量',
         lambda p:p['truth_delta_mse']-p['noise_max_abs_delta_mse'],.1),
    ):
        fig,axes = plt.subplots(2,3,figsize=(12,6),sharex=True,sharey=True)
        fig.subplots_adjust(left=.075,right=.98,top=.76,bottom=.13,hspace=.32,wspace=.16)
        fig.text(.075,.91,'2048 XOR  /  匹配阈值中位数',weight='bold',fontsize=17)
        fig.text(.075,.85,caption,fontsize=11)
        for axis,(seed,fold) in zip(axes.flat,folds,strict=True):
            axis.set_title(f'seed {seed} / Fold {fold}',loc='left',fontsize=10,weight='bold')
            for arm in run.ARMS:
                group = [p for p in data if (p['seed'],p['fold'],p['arm'])==(seed,fold,arm)]
                axis.plot([p['step'] for p in group],[values(p) for p in group],
                          color=colors[arm],label=names[arm],lw=1.2,
                          marker='o' if data is probes else None,markersize=2.4)
            axis.axhline(line,ls=':',color='#718296',lw=.8)
            axis.grid(alpha=.15)
            axis.spines[['top','right']].set_visible(False)
            if data is probes:
                axis.set_xticks([0,2000,4000,6000])
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper right',bbox_to_anchor=(.98,.915),ncol=2,frameon=False)
        fig.text(.075,.045,'横轴为 ADMM 步数，0 为 Y 预热末。虚线标记用于比较持续恢复的 0.1 判据。',fontsize=9)
        fig.savefig(out/filename,dpi=155)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ranking,traces,probes = collect(args.root)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('ranking',ranking),('trajectory',traces),('permutation',probes)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    draw(traces,probes,args.out)
    for row in ranking:
        print(*(row[k] for k in ('seed','fold','arm','rank1','rank2','gate_rank1','gate_rank2',
                                  'gate_persistent','first_top2','probe_persistent','final_truth_delta_mse',
                                  'final_noise_max_abs_delta_mse','final_active_z','max_columns_outside_bounds')))


if __name__=='__main__':
    main()
