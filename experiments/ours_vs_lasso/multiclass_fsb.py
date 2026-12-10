"""Multiclass Flow on the Feature-Selection-Benchmark original RF protocol."""
import argparse
import io
import json
from pathlib import Path
import struct
import time

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch

from real_benchmark import SEED, digest
from multiclass_flow import fit_multiclass
from wide_refine import save
from higgs_claim_runs import put_json

OUT = Path('docs/ours-vs-lasso/multiclass/fsb')
ORIG = OUT.parents[1]/'binary-main/table2.json'
FIXED = ('har','isolet','fashion','mnist')
EXTRA = ('mice','coil20')


def data(base, ds):
    root = base/'data'
    if ds=='har':
        p = root/'UCI HAR Dataset'
        def pair(s):
            return np.loadtxt(p/s/f'X_{s}.txt'),np.loadtxt(p/s/f'y_{s}.txt').astype(np.int64)-1
    elif ds=='isolet':
        def pair(s):
            f = 'isolet1+2+3+4.data' if s=='train' else 'isolet5.data'
            raw = (root/'isolet'/f).read_bytes()
            if raw[:2]==b'\x1f\x9d':
                from unlzw3 import unlzw
                raw = unlzw(raw)
            a = np.loadtxt(io.BytesIO(raw),delimiter=',')
            return a[:,:-1].copy(),a[:,-1].astype(np.int64)-1
    elif ds in ('fashion','mnist'):
        p = root/('fashion' if ds=='fashion' else 'MNIST/raw')
        def pair(s):
            prefix = 'train' if s=='train' else 't10k'
            with (p/f'{prefix}-images-idx3-ubyte').open('rb') as f:
                magic,n,w,h = struct.unpack('>IIII',f.read(16))
                assert magic==2051 and w==h==28
                x = np.fromfile(f,dtype=np.uint8).reshape(n,-1)
            with (p/f'{prefix}-labels-idx1-ubyte').open('rb') as f:
                assert struct.unpack('>II',f.read(8))==(2049,n)
                y = np.fromfile(f,dtype=np.uint8).astype(np.int64)
            return x.astype(float)/255.,y
    elif ds in EXTRA:
        if ds=='mice':
            import pandas as pd
            df = pd.read_excel(root/'mice+protein+expression/Data_Cortex_Nuclear.xls')
            y = np.unique(df['class'],return_inverse=True)[1].astype(np.int64)
            x = df.drop(columns=['MouseID','Genotype','Treatment','Behavior','class']).to_numpy(float)
        else:
            from PIL import Image
            files = sorted((root/'coil-20-proc').glob('obj*__*.png'))
            assert len(files)==1440
            y = np.array([int(f.name.split('__')[0][3:])-1 for f in files],dtype=np.int64)
            x = np.stack([np.array(Image.open(f).convert('L')).ravel() for f in files])/255.
        tr,te = train_test_split(np.arange(len(y)),test_size=.3,random_state=SEED)
        if ds=='mice':
            x = np.where(np.isnan(x),np.nanmedian(x[tr],axis=0),x)
        return x[tr],y[tr],x[te],y[te],dict(train=tr,test=te)
    else:
        raise ValueError(ds)
    return (*pair('train'),*pair('test'),{})


def measure(y,p):
    assert np.isfinite(p).all() and np.allclose(p.sum(1),1)
    auc = roc_auc_score(y,p,multi_class='ovr')
    ap = np.mean([average_precision_score(y==j,p[:,j]) for j in range(p.shape[1])])
    score = float(np.sqrt(np.float32(auc)*np.float32(ap)))
    return dict(score=score,auc=float(auc),ap=float(ap))


def run(base,ds,stage):
    if stage=='score':
        assert np.__version__=='1.24.4' and sklearn.__version__=='1.3.2'
    OUT.mkdir(parents=True,exist_ok=True)
    done = OUT/f'{ds}.json'
    if done.exists():
        assert (OUT/f'{ds}.npz').is_file()
        print('Complete',ds,flush=True)
        return
    start = time.monotonic()
    x,y,v,t,ids = data(base,ds)
    cls = np.unique(y)
    assert np.array_equal(cls,np.arange(len(cls))) and np.array_equal(np.unique(t),cls)
    d = x.shape[1]
    k = round(.5*d)
    sha = digest(t.astype(np.int64))
    board = [r for r in json.loads(ORIG.read_bytes()) if r['dataset']==ds]
    if ds in FIXED:
        assert board and all(r['split']==sha for r in board)
    sc = StandardScaler()
    x,v = sc.fit_transform(x),sc.transform(v)
    meta = dict(dataset=ds, rows=[len(y),len(t)], classes=len(cls), dimension=d, k=k,
                split=sha, training=digest(x), training_y=digest(y), evaluation=digest(v),
                original=ds in FIXED, rf_seed=SEED, trees=500)
    print('Training',meta,flush=True)
    snapshot = OUT/f'{ds}-selector.npz'
    if not snapshot.exists():
        assert stage=='fit'
        fit = fit_multiclass(x,y,device='cuda',batch=256)
        cfg = fit.pop('config')
        assert cfg['steps']==[1500,3000,6000] and len(cfg['classes'])==len(cls)
        save(snapshot,meta=json.dumps(meta),config=json.dumps(cfg),
             seconds=time.monotonic()-start,**{k:a.numpy() for k,a in fit.items()})
    with np.load(snapshot) as z:
        assert json.loads(str(z['meta']))==meta
        cfg,scores = json.loads(str(z['config'])),z['scores']
        assert np.array_equal(scores,np.abs(z['gate'])*z['column_norm'])
        seconds = float(z['seconds'])
    assert scores.shape==(d,) and np.isfinite(scores).all() and np.ptp(scores)>0
    if stage=='fit':
        print('Selector ready',ds,seconds,flush=True)
        return
    idx = np.argsort(scores)[-k:]
    print('RF',ds,len(idx),round(seconds,2),flush=True)
    stamp = time.monotonic()
    pred = RandomForestClassifier(n_estimators=500,n_jobs=6,random_state=SEED).fit(x[:,idx],y).predict_proba(v[:,idx])
    metrics = measure(t,pred)
    save(OUT/f'{ds}.npz',labels=t,pred=pred,selected=idx,**ids)
    ranking = {}
    if ds in FIXED:
        best = max(board,key=lambda r:r['score'])
        ranking = dict(rank=1+sum(r['score']>metrics['score'] for r in board),n=len(board)+1,
                       leader=best['method'],best=best['score'])
    result = dict(**meta,**metrics,**ranking,selector=cfg,fit_seconds=seconds,
                  numpy=np.__version__,sklearn=sklearn.__version__,
                  rf_seconds=time.monotonic()-stamp)
    put_json(done,result)
    print('DONE',ds,metrics,ranking,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--stage',choices=['fit','score'],required=True)
    parser.add_argument('names',nargs='+',choices=FIXED+EXTRA)
    args=parser.parse_args()
    torch.set_num_threads(1)
    for name in args.names:
        run(args.base,name,args.stage)
