"""Run from project root with a clean paper checkout supplied as the second argument."""
import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/studies/fm_generative_20261216'
CACHE = ROOT/'.tmp/fsb-real-20261205'
HERE = Path(__file__).resolve().parent
REV = '539f79741b4cacfbe11a5ac8a570f89c74b2d1a4'
REF = Path(sys.argv[2]).resolve()
SRC = REF/'experiments/ours_vs_lasso'
DOC = REF/'docs/ours-vs-lasso'
MODE = sys.argv[1]
sys.path.insert(0, str(SRC))
if MODE.endswith('rf'):
    sys.path.insert(0, str(CACHE/'rf-replay-env'))
for var in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[var] = '1'

import numpy as np
import sklearn
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import multiclass_fsb as fsb
import real_benchmark as real
from generative_selectors import marker, fsns

torch.set_num_threads(1)
METHODS = {'MarkerMap-K':marker, 'FSNS-K':fsns}
TASKS = {'xor':2,'ring':2,'ring+xor':4,'ring+xor+sum':6}
REAL = ('fashion','mnist','isolet','har',*real.NIPS,*fsb.EXTRA)
read = lambda f: json.loads(f.read_bytes())
hash_file = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()


def save(path, obj):
    with path.open('x', encoding='utf8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def reference():
    import subprocess
    assert subprocess.check_output(['git','rev-parse','HEAD'], cwd=REF).decode().strip()==REV
    paths = [Path(__file__), HERE/'generative_selectors.py', ROOT/'docs/plans/PLAN_20261216_GENERATIVE.md',
             ROOT/'Feature-Selection-Benchmark/src/data.py', DOC/'binary-main/folds.json',
             DOC/'binary-main/table2.json', *sorted(SRC.glob('*.py'))]
    return {str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else Path('paper')/p.relative_to(REF)):
            hash_file(p) for p in paths}


def synthetic():
    sys.path.insert(0, str(ROOT/'Feature-Selection-Benchmark'))
    from src import data
    refs = {(r['task'],r['d'],r['fold']):r for r in read(DOC/'binary-main/folds.json') if r['method']=='chosen'}
    for task,k in TASKS.items():
        for d in (128,256,512,1024,2048):
            np.random.seed(0)
            with contextlib.redirect_stdout(io.StringIO()):
                a, _, y = data.generate_dataset(task,1000,d)
            x = 2*a-1
            perms = [np.random.permutation(d) for _ in range(6)]
            for i,(tr,te) in enumerate(KFold(6).split(x)):
                perm = perms[i]
                h = hashlib.sha256()
                for name,v in sorted(dict(x=x,y=y,train=tr,test=te,permutation=perm).items()):
                    h.update(repr((name,v.shape,v.dtype.str)).encode('ascii'))
                    h.update(np.ascontiguousarray(v).tobytes())
                old = refs[task,d,i]
                assert h.hexdigest()==old['case'], (task,d,i,h.hexdigest(),old['case'])
                z = x[tr][:,perm]
                z = (z-z.mean(0))/(z.std(0)+1e-8)
                yield f'{task}-{d}-{i}', z, y[tr], k, dict(case=old['case'],fold=i,task=task), None


def rf():
    assert (np.__version__,sklearn.__version__)==('1.24.4','1.3.2')
    board = read(DOC/'binary-main/table2.json')
    for ds in REAL:
        if ds in real.NIPS:
            x,y,v,t = real.load_nips(CACHE if ds=='dorothea' else ROOT/'data',ds)
        else:
            x,y,v,t,_ = fsb.data(ROOT,ds)
        s = StandardScaler(copy=False)
        x,v = s.fit_transform(x),s.transform(v)
        split = real.digest(t.astype(np.int64))
        if ds in fsb.EXTRA:
            assert split == read(DOC/f'multiclass/fsb/{ds}.json')['split']
        else:
            assert {r['split'] for r in board if r['dataset']==ds}=={split}
        k = round(x.shape[1]*(.7 if ds in ('gisette','arcene') else .04 if ds=='madelon' else .5))
        yield ds,x,y,k,dict(split=split,evaluation=real.digest(v)),(v,t)


def noise():
    import multiclass_p0 as p
    from higgs_hpo_data import Higgs, CASES, RUN, case_name
    from main_higgs import DEFAULT
    os.chdir(REF)
    m = p.mc
    modules = m.upstream(m.REPO,m.DATA)
    for name in m.NAMES:
        assert (m.OUT/name/'split.npz').is_file()
        old,x,y,info,norm,_ = p.data_for(name,p.CASE,modules)
        i = m.read(p.SEARCH/name/p.TAG/'lock.json')['winners']['flow']
        z = m.preprocess(modules[0], x,y,info,norm)['train'].numpy()
        yield name,z,y['train'],old['k'],dict(config=i,train=old['train'],normalization=norm,
                                             split=real.digest(y['test'])),(modules,x,y,info,norm)
    for j,case in enumerate(CASES):
        assert (RUN/case_name(*case)).is_dir()
        h = Higgs(j)
        z = h.inputs(list(range(h.d)))['train'].numpy()
        yield 'higgs-'+h.name,z,h.y['train'],28,dict(train=h.fingerprint,config=DEFAULT,
                                                      split=real.digest(h.y['test'])),h


def evaluate(suite, info, x, y, other, idx):
    if suite=='rf':
        v,t = other
        forest = RandomForestClassifier(n_estimators=500,random_state=51966,n_jobs=6)
        prob = forest.fit(x[:,idx],y).predict_proba(v[:,idx])
        if prob.shape[1]>2:
            metrics = fsb.measure(t,prob)
        else:
            auc,ap = roc_auc_score(t,prob[:,1]),average_precision_score(t,prob[:,1])
            metrics = dict(auc=auc,ap=ap,score=float(np.sqrt(np.float32(auc)*np.float32(ap))))
        return metrics,dict(target=t,pred=prob)
    import multiclass_p0 as p
    if isinstance(other,tuple):
        modules,raw,labels,meta,norm = other
        z = p.mc.preprocess(modules[0],raw,labels,meta,norm,idx)
        i,c = info['config'],meta['n_classes']
        m,val,state = p.validation_fit(z,labels,modules,c,i)
        pred = p.predict(state,z['test'],modules,c,i)
        t = labels['test']
        return dict(accuracy=float(np.mean(pred==t)),best_epoch=m['best_epoch'],seed=1),dict(target=t,pred=pred,val=val)
    # Only import the archived fixed MLP routines. No Optuna search or dependency.
    tree = ast.parse((SRC/'higgs_hpo.py').read_bytes())
    tree.body = [f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in ('rates','auc','train')]
    ns = dict(torch=torch, np=np, roc_auc_score=roc_auc_score, SEARCH_SEED=1)
    exec(compile(tree,'higgs_hpo.py','exec'),ns)
    z = other.inputs(idx.tolist(),('train','val','test'))
    with torch.cuda.stream(torch.cuda.Stream()):
        results,pred = zip(*(ns['train'](other,z,info['config'],s,final=True) for s in (0,1,2)))
    return dict(auroc=float(np.mean([r['auroc'] for r in results])),runs=results),dict(target=other.y['test'],pred=np.stack(pred))


def run():
    action,suite = MODE.split('-')
    assert action in ('freeze','select','score')
    assert not (action=='score' and suite=='syn')
    out = OUT/suite
    out.mkdir(parents=True,exist_ok=True)
    lock = out/'freeze.json'
    sources = reference()
    fingerprint = dict(numpy=np.__version__,torch=str(torch.__version__),sklearn=sklearn.__version__,
                       revision=REV,source=sources)
    if action!='freeze':
        frozen = read(lock)
        assert frozen['config']==fingerprint
        save(out/(action+'.start.json'),dict(start=time.time(),pid=os.getpid(),freeze=hash_file(lock)))
    rows = {}
    for name,x,y,k,info,other in {'rf':rf,'syn':synthetic,'noise':noise}[suite]():
        y = np.asarray(y,dtype=np.int64).ravel()
        assert len(x)==len(y) and np.isfinite(x).all() and 0<k<x.shape[1]
        assert np.array_equal(np.unique(y),np.arange(y.max()+1))
        seed = 51966 if suite!='noise' else int(name.startswith('higgs-'))
        rec = dict(name=name,n=len(y),d=int(x.shape[1]),k=int(k),seed=seed,
                   x=real.digest(x),y=real.digest(y),**info)
        rows[name] = rec
        if action=='freeze':
            if suite!='syn': print('input', name,x.shape,k,flush=True)
            continue
        assert rec==frozen['inputs'][name]
        for method,fn in METHODS.items():
            stem = out/(name+'-'+method)
            start = time.time()
            dest = Path(str(stem)+'-'+action)
            save(dest.with_suffix('.start'), dict(start=start))
            if action=='select':
                idx,extra = fn(np.asarray(x,dtype='f',order='C'),y,k,seed)
                assert len(np.unique(idx))==len(idx)==k and idx.min()>=0 and idx.max()<x.shape[1]
                data = dict(method=method,**rec)
            else:
                sel = Path(str(stem)+'-select')
                assert read(sel.with_suffix('.json'))['sha256']==hash_file(sel.with_suffix('.npz'))
                with np.load(sel.with_suffix('.npz')) as a:
                    idx = a['idx']
                if suite=='rf':
                    idx = idx[::-1].copy() if method=='MarkerMap-K' else idx
                metrics,extra = evaluate(suite,info,x,y,other,idx)
                data = dict(method=method,name=name,**metrics)
            np.savez_compressed(dest.with_suffix('.npz'),idx=idx,**extra)
            save(dest.with_suffix('.json'),dict(**data,seconds=time.time()-start,
                                               sha256=hash_file(dest.with_suffix('.npz'))))
            print(action,name,method,round(time.time()-start,2),flush=True)
    assert len(rows)==dict(syn=120,rf=11,noise=13)[suite]
    if action=='freeze':
        save(lock,dict(config=fingerprint,inputs=rows))
    else:
        assert rows==frozen['inputs'] and reference()==sources
        save(out/(action+'.done.json'),dict(end=time.time(),count=2*len(rows)))


if __name__=='__main__':
    run()
