"""Paired three-initialization diagnostic for the Helena selection gap."""
import argparse
from itertools import combinations
import numpy as np
import torch

from multiclass_oracle import OUT, cp, mc, fit_selector, comparison


def main():
    ds='helena'
    modules=mc.upstream(mc.REPO,mc.DATA)
    case=cp.prepare(ds,True,modules)
    old,_,y,_,_,_,_=case
    k=old['k']
    base=OUT/ds
    dest=base/'stability'
    dest.mkdir(exist_ok=True)
    scores=[]
    with np.load(base/'seed-0'/'trace.npz') as z:
        scores.append(z['scores'][np.argmin(z['val_loss'])])
    checkpoints=[mc.read(base/'seed-0'/'selection.json')['best_step']]
    # All non-initialization seeds and all hyperparameters remain paired.
    for seed in (1,2):
        model,codes,trace,j=fit_selector(ds,case,seed)
        scores.append(trace['scores'][j])
        checkpoints.append(int(trace['step'][j]))
        del model,codes,trace
    scores=np.stack(scores)
    aggregate=(scores/scores.sum(axis=1,keepdims=True)).mean(axis=0)
    keys=['seed_0','seed_1','seed_2','consensus']
    choices={}
    for key,s in zip(keys,[*scores,aggregate]):
        ordered=np.argsort(-s)
        assert s[ordered[k-1]]>s[ordered[k]]
        choices[key]=np.sort(ordered[:k])
    cp.write_json(dest/'lock.json',dict(seeds=[0,1,2],steps=checkpoints,k=k,
                    rule='Equal mean of L1-normalized effective scores. Select top k.',
                    choices={key:c.tolist() for key,c in choices.items()}))
    with np.load(base/'seed-0'/'predictions.npz') as f:
        base_pred=f['flow']
    with np.load(base/'oracle-predictions.npz') as f:
        oracle=f['test']
    cache={tuple(choices['seed_0']):base_pred,tuple(range(k)):oracle}
    predictions={}
    for key,cols in choices.items():
        ident=tuple(cols)
        if ident not in cache:
            cache[ident]=cp.test_columns(cols,case,modules)[0]
        pred=cache[ident]
        predictions[key]=pred
    mc.save(dest/'evidence.npz',scores=scores,consensus_score=aggregate,**predictions)
    summarize()


def summarize():
    base=OUT/'helena'
    dest=base/'stability'
    lock=mc.read(dest/'lock.json')
    k=lock['k']
    keys=['seed_0','seed_1','seed_2','consensus']
    choices=lock['choices']
    with np.load(mc.OUT/'helena'/'split.npz') as z:
        labels=z['labels'][z['test']]
    results={}
    with np.load(dest/'evidence.npz') as z,np.load(base/'seed-0'/'predictions.npz') as baseline:
        np.testing.assert_array_equal(z['seed_0'],baseline['flow'])
        scores=z['scores']
        aggregate=(scores/scores.sum(axis=1,keepdims=True)).mean(axis=0)
        np.testing.assert_array_equal(aggregate,z['consensus_score'])
        for key,s in zip(keys,[*scores,aggregate]):
            cols=np.sort(np.argsort(-s)[:k])
            np.testing.assert_array_equal(cols,choices[key])
            pred=z[key]
            assert pred.shape==labels.shape
            paired=comparison(pred,z['seed_0'],labels)
            results[key]=dict(noise=int((cols>=k).sum()),missing_original=np.setdiff1d(np.arange(k),cols).tolist(),
                              accuracy=float(np.mean(pred==labels)),only_this_correct=paired['only_flow_correct'],
                              only_seed_0_correct=paired['only_oracle_correct'],p_vs_seed_0=paired['paired_p'])
    overlap={}
    for a,b in combinations(keys[:3],2):
        ca,cb=set(choices[a]),set(choices[b])
        overlap[a+'_'+b]=dict(shared=len(ca&cb),jaccard=len(ca&cb)/len(ca|cb))
    cp.write_json(dest/'result.json',dict(results=results,overlap=overlap))
    print('Helena',lock['steps'],results,overlap,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-only',action='store_true')
    if parser.parse_args().verify_only:
        summarize()
    else:
        torch.set_num_threads(1)
        with torch.cuda.stream(torch.cuda.Stream()):
            main()
