"""Additional development sets for the four non-leading synthetic cells of Table 1."""
import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from main_synthetic import cases, metrics, load_flow
import wide_refine as wide

OUT = wide.ROOT/'retune'/'synthetic'
TARGETS = [('ring',2048),('ring+xor',2048),('ring+xor+sum',128),('ring+xor+sum',512)]
DEV = [1729,2718]
FAC = [1.,.25,.0625,2.]
STEPS = [256,1024,2048,4000,6000]


def record(path, obj):
    body = json.dumps(obj,indent=2,allow_nan=False)+'\n'
    if path.exists():
        assert json.loads(path.read_bytes())==json.loads(body)
    else:
        tmp = path.with_suffix('.partial')
        tmp.write_text(body,encoding='utf8')
        tmp.replace(path)


def run(api, gen, task, d):
    label = f'{task}-{d}'
    recipe = 'ring' if task=='ring' else 'xor'
    base = api.flow.PENALTIES[recipe]
    results = []
    for seed in DEV:
        meta,(x,y,_,truth) = next(cases(gen,task,d,seed))
        path = OUT/f'{label}-dev{seed}.npz'
        if not path.exists():
            with patch.object(wide,'C',base):
                states = wide.paths(api,x,y,FAC,STEPS,256,path.stem)
            wide.save(path,sha=meta['sha'],support=truth,**states)
        with np.load(path) as f:
            assert str(f['sha'])==meta['sha'] and np.array_equal(f['support'],truth)
            results.append({wide.key(c,s):metrics(f[wide.key(c,s)],truth,d) for c in FAC for s in STEPS})
    trials = []
    for c in FAC:
        for step in STEPS:
            tag = wide.key(c,step)
            vals = [r[tag] for r in results]
            trials.append(dict(factor=c,steps=step,key=tag,
                               recall=float(np.mean([v['recall_at_k'] for v in vals])),
                               ap=float(np.mean([v['average_precision'] for v in vals])),dev=vals))
    best = max(trials,key=lambda r:(r['recall'],r['ap'],-r['steps']))
    record(OUT/f'{label}-choice.json',dict(seeds=DEV,fold=0,base=base,grid=trials,winner=best))
    print('LOCK',label,best['key'],best['recall'],flush=True)
    rows = []
    for meta,(x,y,_,truth) in cases(gen,task,d,0):
        path = OUT/f"{label}-fold{meta['fold']}.npz"
        if not path.exists():
            with patch.object(api.flow,'ADMM_STEPS',best['steps']):
                fit = api.fit_current(x,y,seed=0,task=recipe,penalty=base*best['factor'],device='cuda')
            wide.save(path,sha=meta['sha'],scores=fit['scores'].numpy(),support=truth,
                      config=json.dumps(fit['config']),choice=best['key'])
            del fit
        with np.load(path) as f:
            assert str(f['sha'])==meta['sha'] and str(f['choice'])==best['key']
            m = metrics(f['scores'],truth,d)
        rows.append(dict(**meta,**m))
        print('EVAL',label,meta['fold'],m['recall_at_k'],flush=True)
    record(OUT/f'{label}-eval.json',dict(choice=best['key'],folds=rows))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--base',type=Path,required=True)
    args = p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    api = load_flow(Path('.tmp/neurips23-cache').resolve())
    spec = importlib.util.spec_from_file_location('generator',args.base/'Feature-Selection-Benchmark/src/data.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    record(OUT/'plan.json',dict(targets=TARGETS,development=DEV,factors=FAC,steps=STEPS,
          rule='mean Recall@k, then mean AP, then shorter training, then grid order',
          revision=wide.FLOW_REV,batch=256,model_seed=0,eval_seed=0))
    for t,dim in TARGETS:
        run(api,module,t,dim)
