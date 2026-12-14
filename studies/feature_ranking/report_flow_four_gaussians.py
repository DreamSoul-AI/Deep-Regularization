"""Recompute rankings and early ADMM behavior for the four-Gaussian X input."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_four_gaussians as run


def collect(root):
    manifest = root/'manifest.json'
    meta = run.base.read(manifest)
    assert meta==run.protocol()
    stamp = run.base.stamp(manifest)
    rankings, trajectory = [], []
    for name,dim,case,_,_,identity in run.parent.cases():
        ref = meta['refs'][name]
        observed = root/f'{name}-{run.ARM}.json'
        path = Path(ref['path'])
        assert run.base.stamp(path)==ref['sha256']
        data = run.base.read(observed)
        assert data['dim']==dim and data['identity']==identity and data['arm']==run.ARM
        assert data['manifest_sha256']==stamp and data['reference']==ref['sha256']
        live = run.base.read(path)
        assert live['identity']==identity and live['arm']=='live'
        for q,raw in ((live,path),(data,observed)):
            final = q['final']
            for key in ('effective','gate'):
                rank = final[key]
                assert run.prior.paired.ranking(np.array(rank['scores']),case['permutation'])==rank
            np.testing.assert_allclose(final['effective']['scores'],np.array(final['a'])*final['gate']['scores'],rtol=1e-6)
            ranks = final['effective']['truth_ranks']
            gate = final['gate']['truth_ranks']
            points = q['points']
            assert points[-1]['ranks']==ranks and tuple(p['step'] for p in points)==run.OBSERVE_STEPS
            probes = {p['step']:p for p in q['probes']}
            assert tuple(probes)==run.PROBE_STEPS
            for p in points:
                step = p['step']
                probe = probes.get(step)
                trajectory.append(dict(dim=dim,**identity,arm=q['arm'],step=step,
                                       g1=p['g'][0],g2=p['g'][1],rank1=p['ranks'][0],rank2=p['ranks'][1],
                                       threshold_median=p.get('threshold_median'),active_z=p.get('active_z'),
                                       truth_delta_mse=np.mean(probe['truth']['deltas']) if probe else None,
                                       strongest_noise_delta_mse=max(abs(np.mean(n['deltas'])) for n in probe['noise']) if probe else None))
            rankings.append(dict(dim=dim,**identity,arm=q['arm'],rank1=ranks[0],rank2=ranks[1],hit=int(max(ranks)<=2),
                                 gate_rank1=gate[0],gate_rank2=gate[1],gate_hit=int(max(gate)<=2),dev=final['dev'],
                                 warm_rank1=points[0]['ranks'][0],warm_rank2=points[0]['ranks'][1],
                                 warm_threshold_median=points[0].get('threshold_median'),first_active_z=points[1]['active_z'],
                                 final_active_z=points[-1]['active_z'],truth_delta_mse=trajectory[-1]['truth_delta_mse'],
                                 source=raw.as_posix(),sha256=run.base.stamp(raw)))
    assert len(rankings)==48 and len(trajectory)==48*len(run.OBSERVE_STEPS)
    return rankings,trajectory


def summarize(rows):
    results = []
    for dim in (1024,2048):
        for task in ('ring','xor'):
            group = [r for r in rows if (r['dim'],r['task'])==(dim,task)]
            live = {(r['seed'],r['fold']):r for r in group if r['arm']=='live'}
            for arm in ('live',run.ARM):
                branch = {(r['seed'],r['fold']):r for r in group if r['arm']==arm}
                assert len(branch)==6 and branch.keys()==live.keys()
                values = list(branch.values())
                medians = [r['warm_threshold_median'] for r in values if r['warm_threshold_median'] is not None]
                results.append(dict(dim=dim,task=task,arm=arm,top2=sum(r['hit'] for r in values),
                                    gate_top2=sum(r['gate_hit'] for r in values),
                                    added=' '.join(f'{s}/{f}' for (s,f),r in branch.items() if r['hit'] and not live[s,f]['hit']),
                                    lost=' '.join(f'{s}/{f}' for (s,f),r in branch.items() if not r['hit'] and live[s,f]['hit']),
                                    first_all_z_zero=sum(r['first_active_z']==0 for r in values),
                                    warm_threshold_median=np.median(medians) if medians else None,
                                    dev_median=np.median([r['dev'] for r in values])))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ranks,trajectory = collect(args.root)
    summary = summarize(ranks)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('ranking',ranks),('trajectory',trajectory),('summary',summary)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for row in summary:
        print(row)


if __name__=='__main__':
    main()
