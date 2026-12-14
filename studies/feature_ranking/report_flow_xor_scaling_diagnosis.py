"""Compare 2048-feature sample gains with the same splits at 1024 features."""
import argparse
import csv
from pathlib import Path

import torch
import numpy as np

from . import compare_flow_xor_scaling_grid as run
from .report_flow_xor_scaling_grid import collect


def ranked_columns(record):
    final = record['final']
    gate = np.asarray(final['gate']['scores'])
    norm = np.asarray(final['a'])
    score = np.asarray(final['effective']['scores'])
    def rank(values):
        return np.argsort(np.argsort(-values, kind='stable'))+1
    return gate, norm, score, rank(gate), rank(norm), rank(score)


def diagnose(root):
    rows = {(r['seed'],r['fold'],r['dim'],r['rows']):r for r in collect(root)}
    layouts = {(identity['seed'],identity['fold'],dim):case['permutation']
               for _,dim,case,_,_,_,identity in run.cases() if dim in (1024,2048)}
    pairs, competitors = [], []
    for seed in run.SEEDS:
        for fold in run.FOLDS:
            old,new = (rows[seed,fold,2048,n] for n in run.ROWS)
            group = {(1,1):'stable',(0,1):'rescued',(0,0):'missed',(1,0):'lost'}[old['hit'],new['hit']]
            detail = dict(seed=seed,fold=fold,group=group,split_sha256=old['split_sha256'])
            for dim in (1024,2048):
                perm = layouts[seed,fold,dim]
                truth = np.argsort(perm)[:2]
                for n in run.ROWS:
                    trial = rows[seed,fold,dim,n]
                    assert trial['split_sha256']==old['split_sha256']
                    path = Path(trial['source'])
                    assert run.base.stamp(path)==trial['sha256']
                    raw = run.base.read(path)
                    gate,norm,score,rank_g,rank_a,rank_s = ranked_columns(raw)
                    rivals = np.flatnonzero(perm>=2)
                    rival = rivals[np.argmax(score[rivals])]
                    prefix = f'd{dim}_n{n}_'
                    fields = dict(rank1=trial['rank1'],rank2=trial['rank2'],
                                  score_gap=score[truth].min()-score[rival],
                                  truth_delta_mse=trial['true_pair_delta_mse'],
                                  probe_margin=trial['true_pair_delta_mse']-trial['max_noise_delta_mse'],
                                  learned=trial['learned'],first_z=trial['first_z'],source=trial['source'],sha256=trial['sha256'])
                    detail.update({prefix+k:v for k,v in fields.items()})
                    peer = rows[seed,fold,2048,n]
                    if not peer['learned'] or peer['hit']:
                        continue
                    watch = {*truth,rival}
                    if dim==1024:
                        wide = run.base.read(Path(peer['source']))['final']['effective']['scores']
                        wide_perm = layouts[seed,fold,2048]
                        wide_noise = np.flatnonzero(wide_perm>=2)
                        wide_rival = wide_perm[wide_noise[np.argmax(np.asarray(wide)[wide_noise])]]
                        watch.update(np.flatnonzero(perm==wide_rival))
                    for j in sorted(watch,key=lambda index:rank_s[index]):
                        competitors.append(dict(seed=seed,fold=fold,dim=dim,rows=n,feature=int(perm[j])+1,
                                                feature_type='truth' if j in truth else
                                                'strongest-noise-by-score' if j==rival else '2048-strongest-noise',
                                                gate_abs=gate[j],norm=norm[j],score=score[j],
                                                rank_gate=rank_g[j],rank_norm=rank_a[j],rank_effective=rank_s[j]))
            pairs.append(detail)
    assert len(pairs)==18
    return pairs,competitors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    pairs,competitors = diagnose(args.root)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('pairs',pairs),('score-components',competitors)]:
        with (args.out/f'{name}.csv').open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for group in ('stable','rescued','missed','lost'):
        cases = [r for r in pairs if r['group']==group]
        if cases:
            print(group,len(cases),[(r['seed'],r['fold']) for r in cases])


if __name__=='__main__':
    main()
