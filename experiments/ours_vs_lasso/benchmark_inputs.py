"""Materialize the previously locked train matrices, with validation rows for Table 3A only."""
import sys
from pathlib import Path
import optree  # Before legacy numpy on the RF path
import generative_bench as b
import numpy as np

OUT=b.ROOT/'results/studies/benchmark_completion_20261218'
DATA=b.ROOT/'.tmp/benchmark_completion_20261218'

def verify(name,x,y,k,info,rec):
    assert x.shape==(rec['n'],rec['d']) and k==rec['k']
    assert rec['x']==b.real.digest(x) and rec['y']==b.real.digest(np.asarray(y,dtype=np.int64).ravel())
    assert all(rec[key]==value for key,value in info.items())
    assert name==rec['name'] and np.isfinite(x).all()

def prepare(suite):
    orig=b.OUT/suite/'freeze.json'
    freeze=b.read(orig)
    assert b.reference()==freeze['config']['source']
    assert b.REV==freeze['config']['revision']
    assert b.sklearn.__version__==freeze['config']['sklearn']
    cases=b.rf() if suite=='rf' else b.noise()
    DATA.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    inputs={}
    for name,x,y,k,info,other in cases:
        rec=freeze['inputs'][name]
        verify(name,x,y,k,info,rec)
        arrays=dict(x=x.astype('f',copy=False),y=np.asarray(y,dtype=np.int64).ravel())
        local=suite=='rf' and name in b.fsb.EXTRA
        if suite=='noise' and not name.startswith('higgs-'):
            modules,raw,labels,meta,norm=other
            import multiclass_p0 as m
            features=m.mc.preprocess(modules[0],raw,labels,meta,norm,np.arange(x.shape[1]))
            assert np.array_equal(features['train'].numpy(),arrays['x'])
            arrays.update(xv=features['val'].numpy(),yv=labels['val'].astype(np.int64))
            lock=b.read(b.DOC/f'multiclass/p0/auto-admm/{name}/lock.json')
            assert (lock['train_hash'],lock['mlp_config'],lock['mlp_seed'])==(rec['train'],rec['config'],1)
        path=DATA/(name+'.npz')
        if path.exists():
            with np.load(path) as f:
                assert set(arrays)==set(f.files) and all(np.array_equal(f[key],v) for key,v in arrays.items())
        else:
            with path.open('xb') as f:
                np.savez(f,**arrays)
        assert np.array_equal(np.unique(arrays['y']),np.arange(arrays['y'].max()+1))
        inputs[name]=dict(info=rec,sha=b.hash_file(path),classes=int(arrays['y'].max()+1),suite=suite,local=local)
        print(name,x.shape,k,inputs[name]['classes'],flush=True)
    assert set(inputs)==set(freeze['inputs'])
    b.save(OUT/(suite+'.json'),dict(inputs=inputs,source=b.hash_file(orig),script=b.hash_file(Path(__file__))))

if __name__=='__main__':
    assert __debug__ and b.MODE in ('prepare-noise','prepare-rf')
    prepare(b.MODE.split('-')[1])
