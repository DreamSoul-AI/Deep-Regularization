"""Locate training and ranking failures in the frozen 2048 XOR threshold comparison."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_gaussian_threshold_matched as run
from . import report_flow_gaussian_threshold_matched as checked


def collect(root):
    ranks, trajectories = checked.collect(root)
    points = {}
    for row in trajectories:
        points.setdefault((row['seed'],row['fold'],row['arm']),[]).append(row)
    expected = {(r['seed'],r['fold'],r['arm']):r for r in ranks}
    detail, competitors = [], []
    for name,case,_,_,identity in run.cases():
        path = root/f'{name}.json'
        raw = run.base.read(path)
        perm = case['permutation']
        truth = np.argsort(perm)[:2]
        for arm in raw['arms']:
            key = identity['seed'],identity['fold'],arm['arm']
            r = expected[key]
            series = points[key]
            probe_series = [p for p in series if p['truth_delta_mse'] is not None]
            clear = [p['step'] for p in probe_series
                     if p['truth_delta_mse']-p['strongest_noise_delta_mse']>.1]
            learned = r['probe_margin']>.1
            if r['hit']:
                outcome = 'top2' if learned else 'top2-without-clear-probe'
            else:
                outcome = 'learned-missed' if learned else 'no-clear-signal'
            a = np.array(arm['final']['a'])
            g = np.array(arm['final']['gate']['scores'])
            s = np.array(arm['final']['effective']['scores'])
            norm_rank = run.prior.paired.ranking(a,perm)['truth_ranks']
            sampled_top2 = [p['step'] for p in series if max(p['rank1'],p['rank2'])<=2]
            first_gate = next((p['step'] for p in series[1:] if min(abs(p['g1']),abs(p['g2']))<=.1),None)
            detail.append(dict(**r,outcome=outcome,warm_rank1=series[0]['rank1'],warm_rank2=series[0]['rank2'],
                               warm_probe_margin=probe_series[0]['truth_delta_mse']-probe_series[0]['strongest_noise_delta_mse'],
                               first_gate_le_point1=first_gate,first_probe=clear[0] if clear else None,
                               first_sampled_top2=sampled_top2[0] if sampled_top2 else None,
                               last_sampled_top2=sampled_top2[-1] if sampled_top2 else None,
                               gate_rank1=arm['final']['gate']['truth_ranks'][0],
                               gate_rank2=arm['final']['gate']['truth_ranks'][1],
                               norm_rank1=norm_rank[0],norm_rank2=norm_rank[1]))
            if outcome!='learned-missed':
                continue
            equal_cost_order = np.argsort(-s,kind='stable')
            targets = set(truth)|set(equal_cost_order[:2])
            rank_a, rank_g, rank_s = (np.argsort(np.argsort(-v,kind='stable'))+1 for v in (a,g,s))
            for j in sorted(targets,key=lambda index:rank_s[index]):
                competitors.append(dict(seed=key[0],fold=key[1],arm=key[2],feature=int(perm[j])+1,
                                        feature_type='truth' if j in truth else 'selected-noise',
                                        g_abs=g[j],a=a[j],effective=s[j],rank_gate=rank_g[j],
                                        rank_norm=rank_a[j],rank_effective=rank_s[j]))
    assert len(detail)==36 and len(expected)==36
    return detail,competitors


def summarize(rows):
    result = []
    for cohort in ('existing','new','all'):
        for arm in run.ARMS:
            group = [r for r in rows if r['arm']==arm and (cohort=='all' or r['cohort']==cohort)]
            no_signal = [r for r in group if r['outcome']=='no-clear-signal']
            result.append(dict(cohort=cohort,arm=arm,folds=len(group),
                               no_clear_signal=len(no_signal),
                               no_clear_signal_with_early_signal=sum(r['first_probe'] is not None for r in no_signal),
                               no_clear_signal_with_early_top2=sum(r['first_sampled_top2'] is not None for r in no_signal),
                               learned_missed=sum(r['outcome']=='learned-missed' for r in group),
                               top2=sum(r['hit'] for r in group),
                               top2_without_clear_probe=sum(r['outcome']=='top2-without-clear-probe' for r in group),
                               first_z_all_zero=sum(r['first_z']==0 for r in group),
                               zero_first_z_top2=sum(r['first_z']==0 and r['hit'] for r in group),
                               zero_first_z_missed=sum(r['first_z']==0 and not r['hit'] for r in group),
                               positive_first_z_missed=sum(r['first_z']>0 and not r['hit'] for r in group)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    detail,competitors = collect(args.root)
    counts = summarize(detail)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('fold-diagnoses',detail),('counts',counts),('ranking-competitors',competitors)]:
        if not rows:
            continue
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for row in counts:
        print(row)
    for row in competitors:
        print(row)


if __name__=='__main__':
    main()
