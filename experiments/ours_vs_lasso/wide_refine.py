"""Training-only search for ARCENE and DEXTER. Reuse an identical warm-up across C."""
import argparse
import copy
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

from real_benchmark import load_flow, digest, FLOW_REV

ROOT = Path('docs/ours-vs-lasso/binary-main')
OUT = ROOT/'wide-refine'
PARAMS = dict(revision=FLOW_REV, batch=64, seed=0, split=314159, folds=3,
              forest_seeds=[51966, 51967, 51968], trees=500, factors=[1., .25, .015625],
              steps=[256, 1024, 2048, 6000], x_steps=1500, warmup=3000, rho=.03)
K = {'arcene':7000,'dexter':10000}
C = .021935347467660904


def key(factor, step):
    return f'c{factor:g}_s{step}'


def train_data(base, name):
    # Never open the challenge valid files while tuning.
    folder = base/'data'/name/name.upper()
    y = (np.loadtxt(folder/(name+'_train.labels'))>0).astype(int)
    filename = folder/(name+'_train.data')
    if name=='arcene':
        x=np.loadtxt(filename)
    else:
        x=np.zeros((len(y),20000))
        for i,line in enumerate(filename.read_text().splitlines()):
            indices, counts = np.fromstring(line.replace(':',' '),sep=' ',dtype=int).reshape(-1,2).T
            x[i,indices-1]=counts
    assert x.shape==((100,10000) if name=='arcene' else (300,20000))
    with np.load(ROOT/'refit/evidence'/f'{name}-flow.npz') as old:
        assert str(old['training_hash'])==digest(y.astype(np.int64))
    return x,y


def paths(api, x, y, factors, stops, batch, label):
    """Run the frozen code, observing only complete proximal updates."""
    flow=api.flow
    original_segment=flow.fit_y_segment
    original_update=flow.update_ratio_admm
    results={}
    start=time.monotonic()
    def branch(model, spatial, target, opt, rng, steps, *, masks=None, penalty=None):
        if masks is not None:
            return original_segment(model,spatial,target,opt,rng,steps,masks=masks)
        assert steps==max(stops) and penalty==C*factors[0]
        state=rng.get_state()
        for fac in [*factors[1:],factors[0]]:
            if fac==factors[0]:
                net,optimizer=model,opt
            else:
                net,optimizer=copy.deepcopy((model,opt))
                assert next(net.parameters()) is optimizer.param_groups[0]['params'][0]
            rng.set_state(state)
            completed=0
            def observe(m,z,dual,pen):
                nonlocal completed
                original_update(m,z,dual,pen)
                completed=min(completed+flow.PROX_INTERVAL,steps)
                if completed in stops:
                    with torch.no_grad():
                        score=(m.gate.abs()*m.column_norm()).detach().cpu().numpy()
                        assert np.isfinite(score).all()
                        tag=key(fac,completed)
                        results[tag]=score
                        results[tag+'_active']=int(z.count_nonzero().item())
                        print(label,tag,'nonzero Z',results[tag+'_active'],
                              'elapsed',round(time.monotonic()-start,1),flush=True)
            with patch.object(flow,'update_ratio_admm',observe):
                last=original_segment(net,spatial,target,optimizer,rng,steps,penalty=C*fac)
            del optimizer,net
        return last
    with patch.multiple(flow,BATCH=batch,ADMM_STEPS=max(stops),fit_y_segment=branch):
        fit=api.fit_current(x,y,seed=0,penalty=C*factors[0],device='cuda')
    assert np.array_equal(fit['scores'].numpy(),results[key(factors[0],max(stops))])
    assert len(results)==len(factors)*len(stops)*2
    return results


def verify(api):
    x=np.random.default_rng(42).normal(size=(43,127)).astype('float32')
    y=np.arange(len(x))%2
    with patch.multiple(api.flow,X_STEPS=12,WARMUP_STEPS=21,BATCH=16):
        scores=paths(api,x,y,[1.,.25,.015625],[32,64,80],16,'check')
        for fac in PARAMS['factors']:
            for steps in [32,64,80]:
                with patch.object(api.flow,'ADMM_STEPS',steps):
                    ref=api.fit_current(x,y,seed=0,penalty=C*fac,device='cuda')
                assert np.array_equal(ref['scores'].numpy(),scores[key(fac,steps)])
                assert ref['z'].count_nonzero()==scores[key(fac,steps)+'_active']
    print('9 direct-call checks passed',flush=True)


def save(path,**arrays):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**arrays)
    tmp.replace(path)


def run(base,job):
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    plan=OUT/'plan.json'
    if plan.exists():
        assert json.loads(plan.read_bytes())==PARAMS
    else:
        plan.write_text(json.dumps(PARAMS,indent=2)+'\n',encoding='utf8')
    api=load_flow(Path('.tmp/neurips23-cache').resolve())
    assert api.flow.PENALTIES['xor']==C and api.flow.RHO==PARAMS['rho']
    assert api.flow.X_STEPS==1500 and api.flow.WARMUP_STEPS==3000
    if job=='search':
        verify(api)
    for name in K:
        x,y=train_data(base,name)
        if job=='search':
            split=StratifiedKFold(n_splits=3,shuffle=True,random_state=PARAMS['split'])
            for i,(tr,val) in enumerate(split.split(x,y)):
                path=OUT/f'{name}-fold{i}.npz'
                if path.exists():
                    with np.load(path) as r:
                        assert str(r['xhash'])==digest(x) and np.array_equal(r['rows'],tr)
                    continue
                z=StandardScaler().fit_transform(x[tr]).astype(np.float32)
                scores=paths(api,z,y[tr],PARAMS['factors'],PARAMS['steps'],64,path.stem)
                save(path, rows=tr, holdout=val, xhash=digest(x), **scores)
        else:
            choice=json.loads((OUT/f'{name}-cv.json').read_bytes())['winner']
            path=OUT/f'{name}-final.npz'
            if path.exists():
                with np.load(path) as r:
                    assert str(r['choice'])==choice['key'] and str(r['xhash'])==digest(x)
                continue
            z=StandardScaler().fit_transform(x).astype(np.float32)
            with patch.multiple(api.flow,BATCH=64,ADMM_STEPS=choice['steps']):
                fit=api.fit_current(z,y,seed=0,penalty=C*choice['factor'],device='cuda')
            save(path, choice=choice['key'],scores=fit['scores'].numpy(),z=fit['z'].numpy(),
                 gate=fit['gate'].numpy(),norm=fit['column_norm'].numpy(),config=json.dumps(fit['config']),
                 xhash=digest(x),training_hash=digest(y.astype(np.int64)))
            print('full fit',name,choice['key'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--job',choices=['search','refit'],required=True)
    args=p.parse_args()
    run(args.base,args.job)
