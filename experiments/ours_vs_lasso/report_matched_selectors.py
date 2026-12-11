"""Evaluate a common untuned downstream MLP and audit row-wise paired outcomes."""
import argparse

import numpy as np
from scipy.stats import binomtest
import torch

import multiclass_oracle as oracle
from multiclass_flex_pair import OUT, cp, mc
from multiclass_p0 import write_csv


def labels(ds):
    with np.load(mc.OUT/ds/'split.npz') as f:
        return {p:f['labels'][f[p]] for p in ('val','test')}


def load(ds):
    base=oracle.OUT/ds
    record=mc.read(base/'seed-0'/'result.json')
    cols={'flow':np.array(record['columns']),'oracle':np.arange(record['k'])}
    with np.load(base/'seed-0'/'trace.npz') as trace:
        np.testing.assert_array_equal(trace['step'],np.arange(0,9001,250))
        np.testing.assert_array_equal(trace['scores'],np.abs(trace['gate'])*trace['column_norm'])
        best=int(np.argmin(trace['val_loss']))
        assert trace['step'][best]==record['best_step']
        ranked=torch.topk(torch.from_numpy(trace['scores'][best]),record['k']).indices.numpy()
        np.testing.assert_array_equal(np.sort(ranked),cols['flow'])
        assert np.count_nonzero(ranked>=record['k'])==record['n_noise']
    with np.load(base/'seed-0'/'predictions.npz') as f,np.load(base/'oracle-predictions.npz') as o:
        pred={'flow':f['flow'],'oracle':o['test']}
        val={'flow':f['flow_val'],'oracle':o['val']}
        assert str(o['train_hash'])==record['train_hash'] and int(o['mlp_config'])==record['mlp_config']
    for arm in ('flex','direct_ce'):
        folder=OUT/ds/arm
        if not (folder/'result.json').exists():
            if arm=='flex' or ds in oracle.DATASETS:
                raise FileNotFoundError(folder)
            continue
        lock=mc.read(folder/'selection.json')
        assert all(lock[k]==record[k] for k in ('train_hash','k','mlp_config','mlp_seed'))
        with np.load(folder/'predictions.npz') as f:
            scores=f['scores']
            cols[arm]=np.sort(torch.topk(torch.from_numpy(scores),lock['k']).indices.numpy())
            np.testing.assert_array_equal(cols[arm],lock['selected'])
            pred[arm],val[arm]=f['test'],f['val']
        assert np.count_nonzero(cols[arm]>=lock['k'])==lock['noise']
        if arm=='direct_ce':
            with np.load(folder/'trace.npz') as f:
                i=np.argmin(f['val_loss'])
                assert f['step'][i]==lock['best_step']
                np.testing.assert_array_equal(f['scores'][i],scores)
        else:
            positive=[r for r in lock['history'] if r['penalty']>0]
            assert min(positive,key=lambda r:r['val_ce'])['penalty']==lock['penalty']
            assert all(r['hierarchy_violation']<=1e-6 for r in positive)
    return record,cols,pred,val


def default_head(ds,modules):
    rec,cols,pred,val=load(ds)
    path=OUT/ds/'default-mlp.npz'
    if path.exists():
        return
    if rec['mlp_config']!=0:
        case=list(cp.prepare(ds,True,modules))
        case[5]=0
        saved={}
        for arm,idx in cols.items():
            key=tuple(idx)
            if key not in saved:
                saved[key]=cp.test_columns(idx,case,modules)[:2]
            pred[arm],val[arm]=saved[key]
    mc.save(path,**pred,**{key+'_val':p for key,p in val.items()},
            **{key+'_cols':c for key,c in cols.items()},train_hash=rec['train_hash'])
    print(ds,'common default complete',flush=True)


def paired(a,b,y):
    ac,bc=a==y,b==y
    wins=int(np.sum(ac&~bc))
    losses=int(np.sum(bc&~ac))
    return (wins,losses,binomtest(wins,wins+losses).pvalue if wins+losses else 1.)


def audit():
    rows=[]
    endpoint=[]
    stability=[]
    for ds in mc.NAMES:
        y=labels(ds)
        rec,cols,pred,val=load(ds)
        k=rec['k']
        for arm,p in pred.items():
            assert len(set(cols[arm]))==k and (len(p),len(val[arm]))==(len(y['test']),len(y['val']))
            target=mc.read(OUT/ds/arm/'result.json')['accuracy'] if arm in ('flex','direct_ce') else rec[arm]
            assert np.mean(p==y['test'])==target
            assert np.all((p>=0)&(p<=np.max(y['test'])))
        with np.load(OUT/ds/'default-mlp.npz') as f:
            assert str(f['train_hash'])==rec['train_hash']
            for arm,idx in cols.items():
                np.testing.assert_array_equal(f[arm+'_cols'],idx)
            common={a:f[a] for a in pred}
        for head,answers in [('locked',pred),('default',common)]:
            for a,idx in cols.items():
                for b in cols:
                    if np.array_equal(idx,cols[b]):
                        np.testing.assert_array_equal(answers[a],answers[b])
                wins,losses,pval=paired(answers['flow'],answers[a],y['test'])
                rows.append(dict(dataset=ds,head=head,mlp_config=0 if head=='default' else rec['mlp_config'],
                                 arm=a,k=k,noise=int((idx>=k).sum()),n=len(y['test']),
                                 accuracy=float(np.mean(answers[a]==y['test'])),flow_only_correct=wins,
                                 comparison_only_correct=losses,paired_p=float(pval)))
        if ds in ('eye','gesture','helena'):
            folder=OUT/ds/'endpoint'
            lock=mc.read(folder/'selection.json')
            assert lock['acc_step']==lock['grid'][np.argmax(lock['val_correct'])]
            assert lock['mse_step']==rec['best_step']
            with np.load(folder/'predictions.npz') as f:
                for key,p in f.items():
                    score=float(np.mean(p==y['test']))
                    assert score==mc.read(folder/'result.json')[key]
                    endpoint.append(dict(dataset=ds,criterion=key.split('_')[0],draws=int(key.split('_')[1]),
                                         step=lock['mse_step'] if key.startswith('mse') else lock['acc_step'],
                                         n=len(p),accuracy=score))
        if ds=='jannis':
            for seed in range(3):
                path=oracle.OUT/ds/f'seed-{seed}'
                r=mc.read(path/'result.json')
                with np.load(path/'predictions.npz') as f:
                    assert r['direct']==np.mean(f['direct']==y['test'])
                stability.append(dict(seed=seed,step=r['best_step'],n=r['n'],accuracy=r['direct']))
    write_csv(OUT/'selector-comparison.csv',rows)
    write_csv(OUT/'endpoint-check.csv',endpoint)
    write_csv(OUT/'jannis-seeds.csv',stability)
    for ds in mc.NAMES:
        for head in ('locked','default'):
            print(ds,head,[(r['arm'],round(100*r['accuracy'],2),r['noise'],round(r['paired_p'],4))
                    for r in rows if r['dataset']==ds and r['head']==head])
    print('endpoint',endpoint,'seeds',stability)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--default-head',nargs='+',choices=mc.NAMES)
    args=parser.parse_args()
    if args.default_head:
        torch.set_num_threads(1)
        modules=mc.upstream(mc.REPO,mc.DATA)
        for dataset in args.default_head:
            default_head(dataset,modules)
    else:
        audit()
