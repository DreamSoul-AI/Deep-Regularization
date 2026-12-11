"""Extend Table 2 using only official training rows until a configuration is locked."""
import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
import torch

import wide_refine as w
from wide_refine_eval import measure, predict, read
from real_benchmark import SEED, digest, load_flow, load_nips
from retune_synthetic import record

OUT = w.ROOT/'retune'/'real'
K = dict(madelon=20,gisette=3500,dorothea=50000,**w.K)
SEEDS = [SEED,SEED+1,SEED+2]
DORO = 'dorothea'


def spec(name):
    wide = name in w.K
    factors = [.0625,.5] if wide else ([1.,.25] if name==DORO else [1.,.25,.0625])
    steps = [512,1024,1536,2048,3072] if wide else [256,1024,2048,3072]
    cached = ([(a,b) for a in w.PARAMS['factors'] for b in w.PARAMS['steps']] if wide else
              [(c,6000) for c in {'madelon':[1.,.25,2.],'gisette':[1.,.25],DORO:[1.]}[name]])
    grid = [dict(factor=c,steps=s,key=w.key(c,s),cached=i<len(cached))
            for i,(c,s) in enumerate(cached+[(a,b) for a in factors for b in steps])]
    return dict(dataset=name,k=K[name],factors=factors,steps=steps,grid=grid,
                batch=16 if name==DORO else 64,folds=3 if wide else 1,
                split=314159 if wide else SEED,rf_seeds=SEEDS,model_seed=0,
                trees=500,revision=w.FLOW_REV,tie='first in grid',rule='mean validation score')


def data_dir(base,name):
    return base/('.tmp/fsb-real-20261205' if name==DORO else 'data')


def train_only(base,name):
    if name in w.K:
        return w.train_data(base,name)
    folder = data_dir(base,name)/name/name.upper()
    y = (np.loadtxt(folder/(name+'_train.labels'))>0).astype(int)
    data = folder/(name+'_train.data')
    if name==DORO:
        x = np.zeros((len(y),100000),dtype=np.float64)
        with data.open() as f:
            for i,line in enumerate(f):
                x[i,np.fromstring(line,sep=' ',dtype=int)-1] = 1.
    else:
        x = np.loadtxt(data)
    with np.load(w.ROOT/'refit/evidence'/f'{name}-flow.npz') as f:
        assert digest(y.astype(np.int64))==str(f['training_hash'])
    return x,y


def splits(plan,x,y):
    if plan['folds']==3:
        yield from StratifiedKFold(3,shuffle=True,random_state=plan['split']).split(x,y)
    else:
        rows,va = train_test_split(np.arange(len(y)),train_size=.75,random_state=SEED,stratify=y)
        yield np.sort(rows),va


def doro_fit(api,x,y,factor,stops,full):
    # The model and optimizer for this task cannot be duplicated in device memory.
    # Reuse only a snapshot for precisely these rows. Keep validation and full fits separate.
    import run_wide_full as host
    assert api.flow is host.flow
    cache = Path('.tmp/binary-main')/('dorothea-full-seed0' if full else 'retune-dorothea-train')
    cache.mkdir(parents=True,exist_ok=True)
    info = dict(rows=len(y),x=digest(x),y=digest(y),batch=16,seed=0,revision=w.FLOW_REV)
    if not full:
        record(cache/'rows.json',info)
    else:
        assert len(y)==800
        with np.load(w.ROOT/'refit/evidence/dorothea-flow.npz') as old:
            assert np.array_equal(old['rows'],np.arange(len(y)))
            assert json.loads(str(old['config']))['batch_size']==16
    trace = {}
    update = api.flow.update_ratio_admm
    completed = 0
    def observe(m,z,dual,penalty):
        nonlocal completed
        update(m,z,dual,penalty)
        completed = min(completed+api.flow.PROX_INTERVAL,max(stops))
        if completed in stops:
            with torch.no_grad():
                trace[w.key(factor,completed)] = (m.gate.abs()*m.column_norm()).cpu().numpy()
            print('DOROTHEA',len(y),factor,completed,flush=True)
    with patch.multiple(host,after_x=cache/'after-x.pt',after_y=cache/'after-warmup.pt'), \
            patch.multiple(api.flow,BATCH=16,ADMM_STEPS=max(stops),pretrain_x=host.pretrain,
                           fit_y_segment=host.make_runner(True),update_ratio_admm=observe):
        fit = api.fit_current(x,y,seed=0,penalty=w.C*factor,device='cuda')
    assert np.array_equal(fit['scores'].numpy(),trace[w.key(factor,max(stops))])
    assert len(trace)==len(stops)
    return trace,fit['config']


def search(base,name,plan):
    api = load_flow(Path('.tmp/neurips23-cache').resolve())
    x,y = train_only(base,name)
    for i,(tr,va) in enumerate(splits(plan,x,y)):
        path = OUT/f'{name}-dev{i}.npz'
        if path.exists():
            with np.load(path) as r:
                assert str(r['xhash'])==digest(x) and np.array_equal(tr,r['rows'])
            continue
        z = StandardScaler().fit_transform(x[tr]).astype(np.float32)
        if name==DORO:
            trace = {}
            for factor in plan['factors']:
                partial = Path('.tmp/binary-main')/f'retune-doro-{factor}.npz'
                if not partial.exists():
                    res,_ = doro_fit(api,z,y[tr],factor,plan['steps'],False)
                    w.save(partial,rows=tr,xhash=digest(x),**res)
                    gc.collect()
                    torch.cuda.empty_cache()
                with np.load(partial) as r:
                    assert np.array_equal(tr,r['rows']) and str(r['xhash'])==digest(x)
                    trace.update({w.key(factor,s):r[w.key(factor,s)] for s in plan['steps']})
        else:
            trace = w.paths(api,z,y[tr],plan['factors'],plan['steps'],plan['batch'],path.stem)
        w.save(path,rows=tr,holdout=va,xhash=digest(x),**trace)
        print('DONE',path.stem,flush=True)


def cached_scores(name,cand,i,tr):
    if name in w.K:
        path = w.OUT/f'{name}-fold{i}.npz'
        key = cand['key']
    elif name==DORO:
        path = w.ROOT.parent/'real-benchmark/evidence/dorothea-flow.npz'
        key = 'scores'
    else:
        path = w.ROOT/'refit/evidence'/f"{name}-inner-{cand['factor']}.npz"
        key = 'scores'
    with np.load(path) as f:
        assert np.array_equal(f['rows'],tr)
        return f[key]


def validate(base,name,plan):
    x,y = train_only(base,name)
    results = {c['key']:[] for c in plan['grid']}
    for i,(tr,va) in enumerate(splits(plan,x,y)):
        sc = StandardScaler()
        z,v = sc.fit_transform(x[tr]),sc.transform(x[va])
        path = OUT/f'{name}-cv{i}.npz'
        probs = {}
        if path.exists():
            with np.load(path) as r:
                assert np.array_equal(r['rows'],tr) and np.array_equal(r['holdout'],va)
                probs = {c['key']:r[c['key']] for c in plan['grid']}
        with np.load(OUT/f'{name}-dev{i}.npz') as f:
            assert str(f['xhash'])==digest(x)
            assert np.array_equal(tr,f['rows']) and np.array_equal(va,f['holdout'])
            for cand in plan['grid']:
                tag = cand['key']
                if tag not in probs:
                    if name in w.K and cand['cached']:
                        with np.load(w.OUT/f'{name}-oof.npz') as prev:
                            assert np.array_equal(prev['y'],y)
                            probs[tag] = prev[tag][:,va]
                    else:
                        scores = cached_scores(name,cand,i,tr) if cand['cached'] else f[tag]
                        assert scores.shape==(x.shape[1],) and np.isfinite(scores).all()
                        idx = np.argsort(scores)[-plan['k']:]
                        probs[tag] = np.stack([predict(z,y[tr],v,idx,seed) for seed in SEEDS])
                vals = [measure(y[va],p)['score'] for p in probs[tag]]
                results[tag].append(vals)
                print(name,i,tag,round(np.mean(vals),6),flush=True)
        if not path.exists():
            w.save(path,rows=tr,holdout=va,labels=y[va],**probs)
    candidates = [dict(**c,values=results[c['key']],mean=float(np.mean(results[c['key']]))) for c in plan['grid']]
    if name in w.K:
        old = read(w.OUT/f'{name}-cv.json')
        assert all(abs(results_row['mean']-cand['mean'])<1e-12
                   for results_row,cand in zip(old['candidates'],candidates))
    winner = max(candidates,key=lambda c:c['mean'])
    record(OUT/f'{name}-lock.json',dict(winner=winner,grid=candidates))
    print('LOCK',name,winner['key'],winner['mean'],flush=True)


def refit(base,name,plan):
    choice = read(OUT/f'{name}-lock.json')['winner']
    x,y = train_only(base,name)
    path = OUT/f'{name}-final.npz'
    if path.exists():
        with np.load(path) as f:
            assert str(f['choice'])==choice['key'] and str(f['xhash'])==digest(x)
        return
    cached = None
    if name in w.K and read(w.OUT/f'{name}-cv.json')['winner']['key']==choice['key']:
        cached = w.OUT/f'{name}-final.npz'
    if name==DORO and choice['key']==w.key(1.,6000):
        cached = w.ROOT/'refit/evidence/dorothea-flow.npz'
    if cached:
        with np.load(cached) as r:
            scores,config = r['scores'],json.loads(str(r['config']))
    else:
        api = load_flow(Path('.tmp/neurips23-cache').resolve())
        z = StandardScaler().fit_transform(x).astype(np.float32)
        if name==DORO:
            trace,config = doro_fit(api,z,y,choice['factor'],[choice['steps']],True)
            scores = trace[choice['key']]
        else:
            with patch.multiple(api.flow,BATCH=plan['batch'],ADMM_STEPS=choice['steps']):
                fit = api.fit_current(z,y,seed=0,penalty=w.C*choice['factor'],device='cuda')
            scores,config = fit['scores'].numpy(),fit['config']
    assert config['batch_size']==plan['batch'] and config['admm_steps']==choice['steps']
    assert config['penalty']==w.C*choice['factor']
    w.save(path,choice=choice['key'],config=json.dumps(config),scores=scores,xhash=digest(x),
           training_hash=digest(y.astype(np.int64)),cached=str(cached) if cached else '')
    print('REFIT',name,choice['key'],bool(cached),flush=True)


def evaluate(base,name,plan):
    choice = read(OUT/f'{name}-lock.json')['winner']
    x,y,v,t = load_nips(data_dir(base,name),name)
    rows = [r for r in read(w.ROOT/'table2.json') if r['dataset']==name]
    prev = next(r for r in rows if r['method']=='Flow')
    others = [r for r in rows if r['method']!='Flow']
    assert {r['split'] for r in rows}=={digest(t.astype(np.int64))}
    with np.load(OUT/f'{name}-final.npz') as f:
        assert str(f['choice'])==choice['key'] and str(f['xhash'])==digest(x)
        assert str(f['training_hash'])==digest(y.astype(np.int64)) and np.isfinite(f['scores']).all()
        selected = np.argsort(f['scores'])[-plan['k']:]
    sc = StandardScaler()
    z,v = sc.fit_transform(x),sc.transform(v)
    with np.load(w.ROOT/'refit/evidence'/f'{name}-flow-pred.npz') as f:
        assert np.array_equal(t,f['y'])
        old_idx = f['selected']
        old_prob = f['prob'][:,1]
    all_prob = {}
    for label,idx in [('original',old_idx),('retuned',selected)]:
        all_prob[label] = np.stack([predict(z,y,v,idx,seed) for seed in SEEDS])
    assert np.array_equal(all_prob['original'][0],old_prob)
    scores = {tag:[measure(t,p)['official'] for p in pp] for tag,pp in all_prob.items()}
    assert abs(scores['original'][0]-prev['score'])<1e-7
    rank = 1+sum(r['score']>scores['retuned'][0] for r in others)
    result = dict(name=name,winner=choice['key'],scores=scores,previous=prev,rank=rank,
                  best=max(others,key=lambda r:r['score']),k=len(selected),seeds=SEEDS)
    w.save(OUT/f'{name}-test.npz',labels=t,selected=selected,original_idx=old_idx,**all_prob)
    record(OUT/f'{name}-test.json',result)
    print('EVAL',name,scores['retuned'][0],rank,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('job',choices=['search','cv','refit','test'])
    p.add_argument('name',choices=list(K))
    args = p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    cfg = spec(args.name)
    plan_path = OUT/f'{args.name}-plan.json'
    if args.job=='search':
        record(plan_path,cfg)
    else:
        assert read(plan_path)==cfg
    if args.job in ('cv','test'):
        assert np.__version__=='1.24.4' and sklearn.__version__=='1.3.2'
    dict(search=search,cv=validate,refit=refit,test=evaluate)[args.job](args.base,args.name,cfg)
