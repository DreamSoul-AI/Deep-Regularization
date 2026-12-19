"""Confirm the fixed-C contrast on six untouched XOR data seeds."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from . import compare_flow_xor_training as run
from .report_flow_xor_training import read_result


SEEDS = (15,16,17,18,19,20)
FIXED = {'original':1., 'double':2.}
HISTORY = Path('.tmp/flow-xor-training-20261215/results')


def cases(cohort):
    assert cohort=='confirmation'
    for seed in SEEDS:
        extra = run.grid.additional_rows(seed)
        for fold,case in enumerate(list(run.grid.generate_cases(seed,'xor',2048))[:3]):
            train,dev = run.validation_split(case)
            identity = dict(task='xor',seed=seed,fold=fold,data_sha256=run.grid.digest(case),
                            split_sha256=run.grid.digest(dict(train=train,dev=dev)))
            yield f'2048-xor-seed{seed}-fold{fold}',case,train,dev,extra,identity


def protocol():
    upstream = HISTORY/'manifest.json'
    old = run.base.read(upstream)
    assert old==run.protocol()
    used = {s['identity']['seed'] for s in old['sources'].values()}
    assert not set(SEEDS)&used
    sources = {}
    for key,case,train,dev,extra,identity in cases('confirmation'):
        x0,y0,_,_ = run.inputs(case,train,dev,extra,705)
        for n in run.grid.ROWS:
            x,y,vx,vy = run.inputs(case,train,dev,extra,n)
            np.testing.assert_array_equal(x[:705],x0)
            np.testing.assert_array_equal(y[:705],y0)
            sources[f'{key}-n{n}'] = dict(cohort='confirmation',identity=identity,n=n,
                                         fit_sha256=run.grid.digest(dict(x=x,y=y)),
                                         dev_sha256=run.grid.digest(dict(x=vx,y=vy)))
    assert len(sources)==36
    return dict(source=run.base.stamp(Path(__file__)),history=run.base.stamp(upstream),seeds=list(SEEDS),
                fixed=FIXED,sources=sources,**{k:old[k] for k in ('gpu','torch','numpy','steps','lr','rho','c','dropout')})


def report(root,out,meta,stamp):
    rows,pairs,probes = [],[],[]
    for key,case,_,_,_,identity in cases('confirmation'):
        perm = case['permutation']
        truth = np.argsort(perm)[:2]
        for n in run.grid.ROWS:
            name = f'{key}-n{n}'
            source = meta['sources'][name]
            record = {}
            for arm,mult in FIXED.items():
                path = root/f'{name}-{arm}.json'
                q = read_result(path,source,arm,stamp,meta['c']*mult,perm)
                record[arm] = q
                final = q['final']
                rank1,rank2 = final['effective']['truth_ranks']
                score = np.asarray(final['effective']['scores'])
                for p in q['probes']:
                    truth_delta = float(np.mean(p['truth']['deltas']))
                    noise_delta = max(abs(np.mean(pair['deltas'])) for pair in p['noise'])
                    probes.append(dict(**identity,rows=n,arm=arm,step=p['step'],truth_delta=truth_delta,
                                       noise_delta=noise_delta,margin=truth_delta-noise_delta))
                tail = q['updates'][-32:]
                row = dict(**identity,rows=n,arm=arm,c=q['c'],rank1=rank1,rank2=rank2,hit=int(max(rank1,rank2)<=2),
                           first_z=q['updates'][0]['active_z'],truth_probe_delta=truth_delta,
                           probe_margin=truth_delta-noise_delta,learned=int(truth_delta-noise_delta>.1),
                           ranking_margin=float(score[truth].min()-score[perm>=2].max()),dev=final['dev'],
                           truth_tail_flips=sum(p['truth_flips'] for p in tail),
                           all_tail_flips=sum(p['support_flips'] for p in tail),
                           source=path.as_posix(),sha256=run.base.stamp(path))
                rows.append(row)
            a,b = record['original'],record['double']
            assert a['warm']==b['warm'] and a['points'][0]==b['points'][0] and a['probes'][0]==b['probes'][0]
            lo,hi = rows[-2:]
            pairs.append(dict(**identity,rows=n,original_rank1=lo['rank1'],original_rank2=lo['rank2'],
                              double_rank1=hi['rank1'],double_rank2=hi['rank2'],original_hit=lo['hit'],double_hit=hi['hit'],
                              hit_diff=hi['hit']-lo['hit'],original_learned=lo['learned'],double_learned=hi['learned'],
                              original_truth_flips=lo['truth_tail_flips'],double_truth_flips=hi['truth_tail_flips']))
    assert len(rows)==72 and len(pairs)==36
    summary = []
    for n in run.grid.ROWS:
        p = [row for row in pairs if row['rows']==n]
        summary.append(dict(rows=n,folds=len(p),original_top2=sum(r['original_hit'] for r in p),
                            double_top2=sum(r['double_hit'] for r in p),gained=sum(r['hit_diff']>0 for r in p),
                            lost=sum(r['hit_diff']<0 for r in p),original_learned=sum(r['original_learned'] for r in p),
                            double_learned=sum(r['double_learned'] for r in p),
                            original_truth_flips=sum(r['original_truth_flips'] for r in p),
                            double_truth_flips=sum(r['double_truth_flips'] for r in p),
                            original_folds_with_flips=sum(r['original_truth_flips']>0 for r in p),
                            double_folds_with_flips=sum(r['double_truth_flips']>0 for r in p),
                            seed_hit_deltas=' '.join(str(sum(r['hit_diff'] for r in p if r['seed']==seed)) for seed in SEEDS)))
    out.mkdir(parents=True,exist_ok=True)
    for label,data in [('ranking',rows),('pairs',pairs),('permutation',probes),('summary',summary)]:
        with (out/f'{label}.csv').open('w',encoding='utf8',newline='') as handle:
            writer = csv.DictWriter(handle,fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
    print(*summary,sep='\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--report',type=Path)
    p.add_argument('--check',action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    meta = protocol()
    print('CHECK 36 untouched confirmation cells, nested training rows, locked C values',flush=True)
    if args.check:
        return
    manifest = args.root/'manifest.json'
    if args.report:
        assert run.base.read(manifest)==meta
        report(args.root,args.report,meta,run.base.stamp(manifest))
        return
    assert torch.cuda.get_device_name()==meta['gpu'] and str(torch.__version__)==meta['torch'] and np.__version__==meta['numpy']
    torch.cuda.set_per_process_memory_fraction(.25)
    args.root.mkdir(parents=True,exist_ok=True)
    if manifest.exists():
        assert run.base.read(manifest)==meta
    else:
        run.base.write_json(manifest,meta)
    with patch.object(run,'cases',cases),patch.object(run,'FIXED',FIXED):
        run.run_cases(args.root,meta,run.base.stamp(manifest),'confirmation',None)


if __name__=='__main__':
    main()
