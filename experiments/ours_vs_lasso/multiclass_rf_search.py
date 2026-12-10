"""Small prespecified C grid on internal splits. Never choose from external scores."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import sklearn
import torch

import multiclass_fsb as fs
from higgs_hpo_data import BASE, read

ROOT = fs.OUT.parent / 'paired' / 'fsb'
NAMES = ('isolet', 'mnist', 'fashion')
FACTORS = (1., .25, 4.)
TREES = 128


def fit(path, x, y, factor):
    if not path.exists():
        start = time.monotonic()
        values = fs.fit_multiclass(x, y, penalty=BASE*factor, seed=0, device='cuda', graph=True)
        cfg = values.pop('config')
        fs.save(path, x=fs.digest(x), y=fs.digest(y), config=json.dumps(cfg),
                seconds=time.monotonic()-start, **{k:v.numpy() for k,v in values.items()})
    with np.load(path) as v:
        assert str(v['x']) == fs.digest(x) and str(v['y']) == fs.digest(y)
        assert json.loads(str(v['config']))['penalty'] == BASE*factor
        assert np.array_equal(v['scores'], np.abs(v['gate'])*v['column_norm'])
        print('fit', path, float(v['seconds']), flush=True)


def score(path, x, y, v, t, trees):
    assert (np.__version__, sklearn.__version__) == ('1.24.4','1.3.2')
    with np.load(path) as q:
        if 'x' in q:
            assert fs.digest(x) == str(q['x']) and fs.digest(y) == str(q['y'])
        idx = np.argsort(q['scores'])[-round(.5*x.shape[1]):]
    clf = fs.RandomForestClassifier(n_estimators=trees, n_jobs=6, random_state=fs.SEED)
    p = clf.fit(x[:,idx], y).predict_proba(v[:,idx])
    return fs.measure(t,p), p, idx


def stage(base, ds, phase):
    out = ROOT / ds
    out.mkdir(exist_ok=True, parents=True)
    x, y, test_x, test_y, _ = fs.data(base,ds)
    plan = dict(dataset=ds, factors=list(FACTORS), seed=fs.SEED, tr_y=fs.digest(y), val_trees=TREES,
                trees=500, k=round(.5*x.shape[1]), selector_seed=0, steps=[1500,3000,6000])
    if not (out/'plan.json').exists():
        fs.put_json(out/'plan.json',plan)
    assert read(out/'plan.json') == plan
    if phase in ('train','select'):
        del test_x, test_y
        tr, va = fs.train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=fs.SEED)
        transform = fs.StandardScaler().fit(x[tr])
        a, b = transform.transform(x[tr]), transform.transform(x[va])
        if phase == 'train':
            fs.save(out/'split.npz', train=tr, val=va, labels=y)
            for i, f in enumerate(FACTORS):
                fit(out/f'fit-{i}.npz', a, y[tr], f)
            return
        with np.load(out/'split.npz') as q:
            assert np.array_equal(tr,q['train']) and np.array_equal(va,q['val'])
        results = []
        for i,f in enumerate(FACTORS):
            cache = out/f'val-{i}.npz'
            if not cache.exists():
                metrics, p, idx = score(out/f'fit-{i}.npz',a,y[tr],b,y[va],TREES)
                fs.save(cache,selected=idx,pred=p,labels=y[va])
            with np.load(cache) as q:
                assert np.array_equal(q['labels'], y[va])
                results.append(dict(factor=f,**fs.measure(y[va],q['pred'])))
            print(ds,'validation',results[-1],flush=True)
        choice = max(results, key=lambda row:row['score'])['factor']
        fs.put_json(out/'choice.json',dict(results=results, factor=choice))
        return
    choice = read(out/'choice.json')['factor']
    raw = read(fs.OUT/f'{ds}.json')
    if choice == 1.:
        if phase == 'test':
            fs.put_json(out/'result.json',dict(factor=choice, reuse=True, result=raw))
            print(ds,'reused original',raw['score'],flush=True)
        return
    std = fs.StandardScaler()
    x = std.fit_transform(x)
    assert fs.digest(x) == raw['training'] and fs.digest(y) == raw['training_y']
    if phase == 'refit':
        fit(out/'refit.npz', x, y, choice)
        return
    v = std.transform(test_x)
    assert fs.digest(v)==raw['evaluation'] and fs.digest(test_y)==raw['split']
    metrics, p, idx = score(out/'refit.npz',x,y,v,test_y,500)
    fs.save(out/'test.npz',selected=idx,labels=test_y,pred=p)
    board = [r for r in read(fs.ORIG) if r['dataset']==ds]
    result = dict(dataset=ds,rank=1+sum(r['score']>metrics['score'] for r in board),
                  n=len(board)+1, best=max(r['score'] for r in board), **metrics)
    fs.put_json(out/'result.json',dict(factor=choice, reuse=False, result=result))
    print(ds,'test',result,flush=True)


def command(base,ds,phase):
    env = os.environ.copy()
    if phase in ('select','test'):
        env['PYTHONPATH'] = str(base/'.tmp/fsb-real-20261205/rf-replay-env')
    print(time.strftime('%H:%M:%S'),ds,phase,flush=True)
    subprocess.run([sys.executable,'-u',__file__,'--base',str(base),'--phase',phase,'--dataset',ds],
                   env=env, check=True)


def queue(base):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        jobs = {}
        for ds in NAMES:
            out = ROOT/ds
            if (out/'result.json').exists():
                continue
            if not (out/'choice.json').exists():
                command(base,ds,'train')
                jobs[ds] = pool.submit(command,base,ds,'select')
        scores = []
        for ds in NAMES:
            out = ROOT/ds
            if (out/'result.json').exists():
                continue
            if ds in jobs:
                jobs[ds].result()
            if read(out/'choice.json')['factor'] != 1.:
                command(base,ds,'refit')
            scores.append(pool.submit(command,base,ds,'test'))
        for job in scores:
            job.result()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--dataset',choices=NAMES)
    parser.add_argument('--phase',choices=('train','select','refit','test'))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.phase:
        stage(args.base,args.dataset,args.phase)
    else:
        queue(args.base)
