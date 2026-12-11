"""Recompute support, validation decisions, and test changes from the saved seven pairs."""
import csv
import hashlib

import numpy as np
from scipy.stats import binomtest

from table3_auto_admm import DATASETS, GRID, OUT, PROTOCOL, cp, mc, oracle, topk


def audit(ds):
    folder=OUT/ds
    lock=mc.read(folder/'lock.json')
    result=mc.read(folder/'result.json')
    assert result['lock_sha256']==hashlib.sha256((folder/'lock.json').read_bytes()).hexdigest()
    ref=oracle.OUT/ds/'seed-0'
    inc=mc.read(ref/'selection.json')
    assert all(lock[k]==inc[k] for k in ('dataset','train_hash','k','mlp_seed','mlp_config','selector_seed'))
    k=inc['k']
    with np.load(mc.OUT/ds/'split.npz') as split:
        vy,ty=(split['labels'][split[s]] for s in ('val','test'))
    with np.load(ref/'trace.npz') as base:
        warm=base['step']<=3000
        warm_scores,warm_loss=base['scores'][warm],base['val_loss'][warm]
    np.testing.assert_allclose(lock['anchor'],cp.mf.flow.RHO*np.median(warm_scores[-1])/128,rtol=1e-7)
    opts={o['name']:o for o in lock['options']}
    trials=lock['trials']
    np.testing.assert_allclose([t['C'] for t in trials[:4]],np.array(GRID)*lock['anchor'],rtol=1e-12)
    d=2*k
    transition=next(((a,b) for a,b in zip(trials[:3],trials[1:4]) if a['active']==d and b['active']==0),None)
    needs_refine=not any(0<t['active']<d for t in trials[:4]) and transition is not None
    assert len(trials)==(6 if needs_refine else 4)
    if needs_refine:
        a,b=transition
        np.testing.assert_allclose([t['C'] for t in trials[4:]],np.geomspace(a['C'],b['C'],4)[1:3])
    for j,trial in enumerate(trials):
        assert trial['trial']==j
        with np.load(folder/f'trial-{j}.npz') as f:
            assert str(f['train_hash'])==inc['train_hash'] and float(f['C'])==trial['C']
            assert np.count_nonzero(f['z'])==trial['active'] and float(f['masked'])==trial['masked']
            scores,loss=f['scores'],f['loss']
            np.testing.assert_array_equal(scores[:len(warm_scores)],warm_scores)
            np.testing.assert_array_equal(loss[:len(warm_loss)],warm_loss)
            idx=int(np.argmin(loss))
            assert 250*idx==trial['step'] and trial['columns']==topk(scores[idx],k)
            assert topk(scores[-1],k)==trial['terminal']
            cand=opts[f'trial-{j}']
            assert all(cand[key]==trial[key] for key in ('C','step','columns'))
    eligible=[t for t in trials if 0<t['active']<d] or [t for t in trials if t['active']>0]
    native=min(eligible,key=lambda t:t['masked']) if eligible else None
    assert lock['native_trial']==(native['trial'] if native else None)
    if native:
        assert opts['auto-terminal']['columns']==native['terminal']
    with np.load(folder/'validation.npz') as val,np.load(ref/'predictions.npz') as prev:
        for name,o in opts.items():
            assert o['val_correct']==int(np.sum(val[name]==vy))
            assert o['columns']==sorted(set(o['columns'])) and len(o['columns'])==k
        np.testing.assert_array_equal(val['incumbent'],prev['flow_val'])
        assert opts['incumbent']['columns']==inc['columns']
    winner=max(opts.values(),key=lambda o:o['val_correct'])
    assert lock['winner']==winner['name']
    with np.load(folder/'test.npz') as f,np.load(ref/'predictions.npz') as prev:
        np.testing.assert_array_equal(f['baseline'],prev['flow'])
        for arm,pred in f.items():
            assert pred.shape==ty.shape and np.all((0<=pred)&(pred<=np.max(ty)))
            assert result[arm]==np.mean(pred==ty)
        assert result['baseline']==mc.read(ref/'result.json')['flow']
        if winner['columns']==inc['columns']:
            np.testing.assert_array_equal(f['baseline'],f['winner'])
        if native and opts['auto-terminal']['columns']==winner['columns']:
            np.testing.assert_array_equal(f['native'],f['winner'])
        a,b=f['winner']==ty,f['baseline']==ty
        gains,losses=int((a&~b).sum()),int((~a&b).sum())
    return dict(dataset=ds,k=k,mlp_config=inc['mlp_config'],n_val=len(vy),n_test=len(ty),trials=len(trials),
                baseline_C=inc['C'],winner=winner['name'],C=winner['C'],step=winner['step'],native_C=native['C'] if native else None,
                val_before=opts['incumbent']['val_correct']/len(vy),val_after=winner['val_correct']/len(vy),
                baseline=result['baseline'],after=result['winner'],delta_pp=100*(result['winner']-result['baseline']),
                native=result.get('native'),retained_from_original_set=len(set(winner['columns'])&set(inc['columns'])),
                gained_correct=gains,lost_correct=losses,paired_p=binomtest(gains,gains+losses).pvalue if gains+losses else 1.)


if __name__=='__main__':
    assert PROTOCOL==mc.read(OUT/'protocol.json')
    records=[audit(ds) for ds in DATASETS]
    with (OUT/'comparison.csv').open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for row in records:
        print(row['dataset'],row['winner'],*[round(row[key]*100,4) for key in ('val_before','val_after','baseline','after')],
              round(row['delta_pp'],4),row['native'],round(row['paired_p'],5))
    print('Equal-dataset means', {key:100*np.mean([r[key] for r in records]) for key in
                                ('val_before','val_after','baseline','after','native') if all(r[key] is not None for r in records)})
