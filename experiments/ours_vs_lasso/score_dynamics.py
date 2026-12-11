"""Locked checkpoints only. Development and official holdout predictions are written separately."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from admm_dynamics import OUT, PLAN, FACTORS, RULES, record, decisions
from retune_real import K, train_only, data_dir, SEED
from wide_refine import ROOT, save
from real_benchmark import load_nips, digest
from wide_refine_eval import read, predict, measure


def run(base,name):
    assert read(OUT/'plan.json')==PLAN
    full = name.endswith('-full')
    ds = name.split('-')[0]
    if full:
        locked = read(OUT/f'{ds}-evaluation.json')['selected_at_6000']
        x,y,v,t = load_nips(data_dir(base,ds),ds)
        prev = next(r for r in read(ROOT/'table2.json') if r['method']=='Flow' and r['dataset']==ds)
        assert digest(t.astype(np.int64))==prev['split']
        tr,va = np.arange(len(y)),np.array([],dtype=int)
    else:
        x,y = train_only(base,ds)
        tr,va = train_test_split(np.arange(len(y)),train_size=.75,random_state=SEED,stratify=y)
        tr.sort()
        x,y,v,t = x[tr],y[tr],x[va],y[va]
    sc = StandardScaler()
    x,v = sc.fit_transform(x),sc.transform(v)
    results = []
    arrays = dict(labels=t,rows=tr,holdout=va)
    for f in FACTORS:
        tag = f'{name}-c{f:g}'
        info = read(OUT/f'{tag}.json')
        assert info['factor']==f and info['name']==name and info['rows']==len(y)
        stops = decisions(info['trace'])
        assert stops==info['stops']
        arms = {'1024':1024,'6000':6000,**stops}
        rows = {}
        with np.load(OUT/f'{tag}.npz') as z:
            assert np.array_equal(z['rows'],tr) and np.array_equal(z['holdout'],va)
            for n in sorted(set(arms.values())):
                key = f'c{f:g}_s{n}'
                idx = np.argsort(z[f's{n}'])[-K[ds]:]
                pp = np.stack([predict(x,y,v,idx,seed) for seed in PLAN['forest_seeds']])
                vals = [measure(t,p)['score'] for p in pp]
                rows[str(n)] = dict(scores=vals,mean=float(np.mean(vals)))
                arrays[key] = pp
                if full and ds=='dorothea' and f==1. and n in (1024,6000):
                    with np.load(ROOT/'retune/real/dorothea-test.npz') as old:
                        assert np.array_equal(old['original' if n==6000 else 'retuned'],pp)
                if not full and ds in ('dorothea','gisette','madelon'):
                    with np.load(ROOT/f'retune/real/{ds}-cv0.npz') as old:
                        if key in old:
                            assert np.array_equal(old[key],pp)
                print(name,key,rows[str(n)]['mean'],flush=True)
        results.append(dict(factor=f,arms=arms,values=rows))
    if not full:
        locked = max(results,key=lambda a:a['values']['6000']['mean'])['factor']
    save(OUT/f'{name}-pred.npz',**arrays)
    record(OUT/f'{name}-evaluation.json',dict(name=name,full=full,selected_at_6000=locked,results=results))


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('name')
    args = p.parse_args()
    assert np.__version__=='1.24.4' and sklearn.__version__=='1.3.2'
    run(args.base,args.name)
