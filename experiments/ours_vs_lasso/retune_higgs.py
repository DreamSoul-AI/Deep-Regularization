"""Conditional selector search given the previously validation-chosen MLP on Higgs."""
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from higgs_hpo import Higgs, SEARCH_SEED, SEEDS, train, read
from higgs_hpo_data import BASE, FACTORS, K, FLOW_REV
from retune_synthetic import record
from wide_refine import ROOT, save, key, load_flow

OUT = ROOT/'retune/higgs'
STEPS = [256,1024,2048,4096,6000]
EXTRA = .125


def trace(api,data,c,steps,seed):
    update = api.flow.update_ratio_admm
    scores = {}
    done = 0
    def observe(m,z,u,pen):
        nonlocal done
        update(m,z,u,pen)
        done = min(done+api.flow.PROX_INTERVAL,max(steps))
        if done in steps:
            with torch.no_grad():
                scores[key(c,done)] = (m.gate.abs()*m.column_norm()).cpu().numpy()
    x = data.inputs(list(range(data.d)),('train',))['train']
    with patch.multiple(api.flow,ADMM_STEPS=max(steps),update_ratio_admm=observe):
        fit = api.fit_current(x,data.y['train'],seed=seed,penalty=BASE*c,device='cuda')
    assert np.array_equal(scores[key(c,max(steps))],fit['scores'].numpy())
    assert len(scores)==len(steps)
    return scores


def top(score):
    assert np.isfinite(score).all()
    return torch.topk(torch.as_tensor(score),K).indices.tolist()


def archived(data,c,seed):
    f = data.folder/f'flow-{c:g}-seed{seed}.json'
    assert f.exists()
    a = read(f)
    assert a['train_input_sha256']==data.fingerprint and a['flow_revision']==FLOW_REV
    assert a['config']['penalty']==BASE*c and a['config']['admm_steps']==6000
    assert a['seed']==seed and a['factor']==c and a['case']==data.name
    scores = np.asarray(a['scores'],dtype=np.float32)
    assert top(scores)==a['selected']
    return scores


def search(api,data,folder):
    orig = data.folder/'flow'
    lock = read(orig/'winner.json')
    file = orig/'trials.json'
    assert lock['ledger_sha256']==hashlib.sha256(file.read_bytes()).hexdigest()
    trials = read(file)['trials']
    old = max(trials,key=lambda a:a['result']['val_auroc'])
    cfg = old['config']
    assert len(trials)==100 and cfg==lock['config'] and old['result']['seed']==SEARCH_SEED
    c0 = cfg['factor']
    grid = [(c0,6000)]+[(c,6000) for c in FACTORS if c!=c0]
    grid += [(c,s) for c in (c0,EXTRA) for s in STEPS if (c,s) not in grid]
    record(folder/'plan.json',dict(grid=grid,original=cfg,validation_seed=SEARCH_SEED,
           eval_seeds=SEEDS,rule='highest validation AUROC, then grid order',input=data.fingerprint,
           original_ledger=lock['ledger_sha256'],flow_revision=FLOW_REV))
    scores = {key(c,6000):archived(data,c,SEARCH_SEED) for c in FACTORS}
    for c in (c0,EXTRA):
        path = folder/f'dev-{c:g}.npz'
        if not path.exists():
            states = trace(api,data,c,STEPS,SEARCH_SEED)
            save(path,**states)
        with np.load(path) as a:
            if c==c0:
                assert top(a[key(c,6000)])==old['selected']==top(scores[key(c,6000)])
            for s in STEPS:
                scores.setdefault(key(c,s),a[key(c,s)])
    vals = {}
    candidates = []
    for c,s in grid:
        tag = key(c,s)
        cols = top(scores[tag])
        file = folder/f'{tag}-val.json'
        if not file.exists():
            if tag==key(c0,6000):
                source = 'original validation ledger'
                res = old['result']
            elif tuple(cols) in vals:
                source,res = vals[tuple(cols)]
            else:
                res,_ = train(data,data.inputs(cols),cfg,SEARCH_SEED)
                source = tag
            record(file,dict(selected=cols,result=res,source=source))
        saved = read(file)
        assert saved['selected']==cols
        res = saved['result']
        assert res['val_auroc']==max(res['validation']) and res['seed']==SEARCH_SEED
        vals[tuple(cols)] = (saved['source'],res)
        candidates.append(dict(key=tag,factor=c,steps=s,auc=res['val_auroc'],source=saved['source']))
        print('DEV',data.name,tag,res['val_auroc'],flush=True)
    winner = max(candidates,key=lambda r:r['auc'])
    record(folder/'lock.json',dict(winner=winner,candidates=candidates))
    print('LOCK',data.name,winner,flush=True)


def evaluate(api,data,folder):
    plan = read(folder/'plan.json')
    cfg = plan['original']
    winner = read(folder/'lock.json')['winner']
    c,s = winner['factor'],winner['steps']
    cached = c==cfg['factor'] and s==6000
    rows = []
    for seed in SEEDS:
        file = folder/f'seed{seed}.json'
        archive = file.with_suffix('.npz')
        if not file.exists():
            if cached:
                ref = data.folder/'flow'/file.name
                rec = read(ref)
                assert hashlib.sha256(ref.with_suffix('.npz').read_bytes()).hexdigest()==rec['sha256']
                assert rec['config']==cfg and rec['selected']==top(archived(data,c,seed))
                result = rec['result']
                cols = rec['selected']
            else:
                if seed==SEARCH_SEED:
                    score = (archived(data,c,seed) if s==6000 and c in FACTORS else
                             np.load(folder/f'dev-{c:g}.npz')[key(c,s)])
                    assert top(score)==read(folder/f'{key(c,s)}-val.json')['selected']
                else:
                    score = trace(api,data,c,[s],seed)[key(c,s)]
                cols = top(score)
                features = data.inputs(cols,('train','val','test'))
                result,pred = train(data,features,cfg,seed,final=True)
                save(archive,selected=cols,scores=score,logits=pred,labels=data.y['test'],test=data.rows['test'])
            record(file,dict(choice=winner['key'],selected=cols,seed=seed,cached=cached,result=result))
        rec = read(file)
        assert rec['seed']==seed and rec['choice']==winner['key'] and rec['cached']==cached
        source = data.folder/'flow'/archive.name if cached else archive
        with np.load(source) as z:
            assert np.array_equal(z['labels'],data.y['test']) and np.array_equal(z['test'],data.rows['test'])
            assert np.array_equal(rec['selected'],z['selected'])
            auc = float(roc_auc_score(z['labels'],z['logits']))
            assert abs(auc-rec['result']['auroc'])<1e-12
        rows.append(auc)
        print('REFIT',data.name,seed,auc,'cached',cached,flush=True)
    record(folder/'test.json',dict(choice=winner['key'],cached=cached,by_seed=rows,
           mean=float(np.mean(rows)),sd=float(np.std(rows,ddof=1))))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('job',choices=['search','test'])
    parser.add_argument('--cases',type=int,nargs='+',choices=range(6),default=list(range(6)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    api = load_flow(Path('.tmp/neurips23-cache').resolve())
    for i in args.cases:
        data = Higgs(i)
        folder = OUT/data.name
        folder.mkdir(exist_ok=True,parents=True)
        (search if args.job=='search' else evaluate)(api,data,folder)
        del data
        torch.cuda.empty_cache()
