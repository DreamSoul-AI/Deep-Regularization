"""Instrument the frozen selector. No validation or test outcomes enter the stopping rules."""
import argparse
from collections import deque
import importlib.util
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from main_synthetic import cases, TASKS
import wide_refine as w
from retune_real import K, train_only, doro_fit, SEED, digest, record

OUT = w.ROOT/'admm-dynamics'
WORK = Path('.tmp/binary-main/admm-dynamics')
FACTORS = [1.,.25]
SYN_SEEDS = [31415,92653]
DIMS = [512,2048]
REAL = ['madelon','gisette','arcene','dexter','dorothea','dorothea-full']
CHECKS = [256,512,768,1024,1536,2048,3072,4096,4992,6000]
RULES = ['rank','residual','joint']
PLAN = dict(revision=w.FLOW_REV, model_seed=0, real=REAL, split=SEED, factors=FACTORS,
            trees=500, forest_seeds=[SEED,SEED+1,SEED+2], tasks=list(TASKS), dimensions=DIMS,
            synthetic_seeds=SYN_SEEDS, synthetic_fold=0, checks=CHECKS, steps=6000, rho=.03,
            frequency=32, lag=256, first_stop=1024, persistent_checks=3,
            rank_threshold=.90, relative_threshold=.10, min_zero_updates=3,
            rules=RULES, fallback=6000, batch_real=64, batch_dorothea=16, batch_synthetic=256)


def names():
    return REAL+[ds+'-full' for ds in REAL[:-2]]+[
        f'{task}-{d}-{seed}' for seed in SYN_SEEDS for d in DIMS for task in TASKS]


def masks(score,k):
    # Stable sort for trajectory statistics. RF evaluation separately uses its archived sort.
    order = np.argsort(-score,kind='stable')
    mask = np.zeros(len(order),dtype=bool)
    mask[order[:k]] = True
    head = np.zeros(len(order),dtype=bool)
    head[order[:min(10,k)]] = True
    return mask,head


def agreement(a,b):
    k = int(a.sum())
    return float((np.count_nonzero(a&b)/k-k/len(a))/(1-k/len(a)))


def signals(rows):
    # Evaluate at 256-step boundaries only. Use historical information only.
    last = [r for r in rows if r['step']%PLAN['lag']==0][-PLAN['persistent_checks']:]
    if len(last)<PLAN['persistent_checks'] or last[-1]['step']<PLAN['first_stop']:
        return {}
    stable = all(r['overlap'] is not None and r['overlap']>=PLAN['rank_threshold'] for r in last)
    residual = all(max(r['rel_primal'],r['rel_dual'])<=PLAN['relative_threshold'] for r in last)
    return dict(rank=stable,residual=residual,joint=stable and residual and all(r['active']>0 for r in last))


def decisions(rows):
    choices = {}
    for i,r in enumerate(rows):
        if r['step']%PLAN['lag']==0:
            for tag,ok in signals(rows[:i+1]).items():
                if ok:
                    choices.setdefault(tag,r['step'])
    return {k:choices.get(k,6000) for k in RULES}


class Monitor:
    def __init__(self,k,tag):
        self.k,self.tag = k,tag
        self.history = deque(maxlen=8)
        self.rows,self.scores,self.stops = [],{},{}
        self.start = time.monotonic()

    @torch.no_grad()
    def update(self,m,z,u,before):
        step = min((len(self.rows)+1)*32,6000)
        gate = m.gate.detach()
        norm = m.column_norm()
        score = (gate.abs()*norm).cpu().numpy()
        assert np.isfinite(score).all()
        g,zv,uv,prev = [a.detach().cpu().numpy().astype(np.float64) for a in (gate,z,u,before)]
        d = len(g)
        L = np.linalg.norm
        p,s = float(L(g-zv)),float(PLAN['rho']*L(zv-prev))
        cur = masks(score,self.k)
        row = dict(step=step,active=int(np.count_nonzero(zv)),gate_rms=float(L(g)/np.sqrt(d)),
                   gate_max=float(np.max(np.abs(g))),column_max=float(norm.max().item()),
                   peak=float(score.max()),peak_mass=float(np.max(score)/max(float(score.sum()),1.e-20)),
                   primal=p,dual=s,rel_primal=float(p/max(L(g),L(zv),1.e-12)),
                   rel_dual=float(s/max(PLAN['rho']*L(uv),1.e-12)),
                   overlap=None,head_overlap=None)
        if len(self.history)==8 and step-self.history[0][0]==256:
            row.update(overlap=agreement(cur[0],self.history[0][1]),
                       head_overlap=agreement(cur[1],self.history[0][2]))
        self.history.append((step,*cur))
        self.rows.append(row)
        if step%256==0:
            for rule,ok in signals(self.rows).items():
                if ok and rule not in self.stops:
                    self.stops[rule] = step
                    self.scores[f's{step}'] = score
        if step in CHECKS:
            self.scores[f's{step}'] = score
            print(self.tag,step,row['active'],round(row['peak'],4),self.stops,
                  round(time.monotonic()-self.start,1),flush=True)


def get_inputs(base,name):
    if name in REAL or name.endswith('-full'):
        ds = name.split('-')[0]
        x,y = train_only(base,ds)
        if name.endswith('-full'):
            tr,va = np.arange(len(y)),np.array([],dtype=int)
        else:
            tr,va = train_test_split(np.arange(len(y)),train_size=.75,random_state=SEED,stratify=y)
            tr.sort()
        z = StandardScaler().fit_transform(x[tr]).astype(np.float32)
        return z,y[tr],dict(k=K[ds],batch=16 if ds=='dorothea' else 64,base=w.C,training=digest(z),
                             rows=len(tr),fold=None),dict(rows=tr,holdout=va)
    task,d,seed = name.split('-')
    spec = importlib.util.spec_from_file_location('generator',base/'Feature-Selection-Benchmark/src/data.py')
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    meta,(x,y,_,support) = next(cases(gen,task,int(d),int(seed)))
    return x,y,dict(k=len(support),batch=256,base=.020435508340597153 if task=='ring' else w.C,
                    training=meta['sha'],rows=len(y),fold=0),dict(support=support)


def compare(name,factor,trace,idx):
    refs = []
    if name=='dorothea-full':
        if factor==1.:
            refs = [(w.ROOT/'refit/evidence/dorothea-flow.npz',6000,'scores'),
                    (w.ROOT/'retune/real/dorothea-final.npz',1024,'scores')]
    elif name.endswith('-full'):
        path = w.ROOT/f"retune/real/{name.split('-')[0]}-final.npz"
        with np.load(path) as f:
            cfg = json.loads(str(f['config']))
            if cfg['penalty']==w.C*factor and cfg['batch_size']==64:
                refs.append((path,cfg['admm_steps'],'scores'))
    elif name in REAL:
        if factor==1.:
            refs.append((w.ROOT.parent/f'real-benchmark/evidence/{name}-flow.npz',6000,'scores'))
        elif name!='dorothea':
            refs.append((w.ROOT/f'refit/evidence/{name}-inner-0.25.npz',6000,'scores'))
        if name in ('dorothea','gisette','madelon'):
            refs.extend((w.ROOT/f'retune/real/{name}-dev0.npz',n,w.key(factor,n)) for n in (256,1024,2048,3072))
    verified = []
    for path,n,key in refs:
        with np.load(path) as a:
            if 'rows' in a:
                assert np.array_equal(a['rows'],idx['rows'])
            assert np.array_equal(trace.scores[f's{n}'],a[key]),(name,n,key,path)
            verified.append(n)
    return verified


def run(base,name):
    OUT.mkdir(exist_ok=True,parents=True)
    WORK.mkdir(exist_ok=True,parents=True)
    record(OUT/'plan.json',PLAN)
    api = w.load_flow(Path('.tmp/neurips23-cache').resolve())
    assert api.flow.RHO==PLAN['rho'] and api.flow.PROX_INTERVAL==32 and api.flow.ADMM_STEPS==6000
    x,y,meta,idx = get_inputs(base,name)
    active = [f for f in FACTORS if not (OUT/f'{name}-c{f:g}.json').exists()]
    if not active:
        return
    if name.startswith('dorothea'):
        folder = 'dorothea-full-seed0' if name.endswith('full') else 'retune-dorothea-train'
        assert (WORK.parent/folder/'after-warmup.pt').exists()
    def finish(f,trace):
        tag = trace.tag
        assert len(trace.rows)==188 and trace.rows[-1]['step']==6000
        stops = decisions(trace.rows)
        assert stops=={r:trace.stops.get(r,6000) for r in RULES}
        refs = compare(name,f,trace,idx)
        w.save(OUT/f'{tag}.npz',**idx,**trace.scores)
        record(OUT/f'{tag}.json',dict(name=name,factor=f,dimension=x.shape[1],**meta,
               stops=stops,matched_steps=refs,trace=trace.rows))
        print('DONE',tag,stops,refs,flush=True)
    orig = api.flow.update_ratio_admm
    monitors = {meta['base']*f:Monitor(meta['k'],f'{name}-c{f:g}') for f in active}
    def instrument(m,z,u,pen):
        before = z.detach().clone()
        orig(m,z,u,pen)
        monitors[pen].update(m,z,u,before)
    with patch.object(api.flow,'update_ratio_admm',instrument):
        if name.startswith('dorothea'):
            for f in active:
                results,_ = doro_fit(api,x,y,f,[6000],name.endswith('full'))
                tr = monitors[w.C*f]
                assert np.array_equal(tr.scores['s6000'],results[w.key(f,6000)])
                finish(f,tr)
                import gc
                gc.collect()
                torch.cuda.empty_cache()
        else:
            with patch.object(w,'C',meta['base']):
                results = w.paths(api,x,y,active,[6000],meta['batch'],name)
            for f in active:
                tr = monitors[meta['base']*f]
                assert np.array_equal(tr.scores['s6000'],results[w.key(f,6000)])
                finish(f,tr)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('name',choices=names())
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.base,args.name)
