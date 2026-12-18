"""Native MarkerMap paper controls. Use MODE PAPER_CHECKOUT MARKERMAP_CHECKOUT."""
import os
import sys
import io
import time
import gc
import json
import hashlib
import contextlib
import subprocess
import tempfile
import traceback
from pathlib import Path

if sys.argv[1].endswith('rf'):
    import optree  # preload before legacy scikit-learn / NumPy
import generative_bench as b
import numpy as np
import torch

ROOT=b.ROOT
SRC=Path(sys.argv[3]).resolve()
OUT=ROOT/'results/studies/fm_author_20261216'
OLD=b.OUT
PLAN=ROOT/'docs/plans/PLAN_20261216_AUTHOR.md'
SUBSETS={'rf':['madelon','mice'],'noise':['gesture','eye']}
VAE=['MarkerMap','GlobalGate','ConcreteVAE']
HASH=b.hash_file
WORKERS=5


def pin():
    upstream=['src/markermap/'+s+'.py' for s in ['vae_models','other_models','utils','__init__']]+['scripts/benchmark_k.py']
    files=[Path(__file__),Path(b.__file__),Path(__file__).with_name('author_vae.py'),PLAN]
    import author_vae as v
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=SRC).decode().strip()==v.REV
    assert not subprocess.check_output(['git','diff','HEAD','--',*upstream],cwd=SRC)
    return dict(revision=v.REV,paper=b.REV,files={p.name:HASH(p) for p in files},
                upstream={p:HASH(SRC/p) for p in upstream},workers=WORKERS)


def identity(x,y,rec):
    assert b.real.digest(x)==rec['x'] and b.real.digest(np.asarray(y,dtype=np.int64).ravel())==rec['y']
    assert x.shape==(rec['n'],rec['d'])


def prepare(suite):
    frozen=b.read(OLD/suite/'freeze.json')
    data=OUT/'data'
    data.mkdir(exist_ok=True,parents=True)
    records={}
    cases=dict(syn=b.synthetic,rf=b.rf,noise=b.noise)[suite]
    if suite=='rf':
        b.REAL=tuple(SUBSETS[suite])
    for name,x,y,k,info,other in cases():
        rec=frozen['inputs'][name]
        identity(x,y,rec)
        assert rec['k']==k and all(rec[key]==val for key,val in info.items())
        if suite!='syn' and name not in SUBSETS[suite]:
            raise ValueError(name)
        dest=data/(name+'.npz')
        with dest.open('xb') as stream:
            np.savez(stream,x=x.astype('f'),y=y.astype(np.int64).ravel())
        records[name]=dict(info=rec,sha=HASH(dest),suite=suite)
        if suite=='noise' and len(records)==len(SUBSETS[suite]):
            break
    assert len(records)==(120 if suite=='syn' else 2)
    b.save(OUT/(suite+'.json'),records)
    print(suite,len(records),flush=True)


def design():
    import author_vae as v
    import pytorch_lightning as pl
    assert not torch.cuda.is_available()
    inputs={}
    for suite in ('syn','rf','noise'):
        inputs.update(b.read(OUT/(suite+'.json')))
    assert len(inputs)==124
    for name,row in inputs.items():
        assert row['sha']==HASH(OUT/'data'/(name+'.npz'))
        a=row['info']
        tr,va=v.split(a['n'],a['seed'])
        assert set(tr).isdisjoint(va) and sorted(np.r_[tr,va])==list(range(a['n']))
        row['split']=b.real.digest(np.r_[tr,va])
    return dict(**pin(),inputs=inputs,methods=VAE,torch=str(torch.__version__),numpy=np.__version__,
                lightning=pl.__version__,limit=10800)


def worker(slot):
    import author_vae as v
    torch.set_num_threads(1)
    frozen=b.read(OUT/'design.json')
    assert not torch.cuda.is_available() and all(frozen[k]==x for k,x in pin().items())
    lock=b.read(OUT/'start.json')
    assert lock['design']==HASH(OUT/'design.json')
    vae=v.load(SRC)
    state=dict(pid=os.getpid(),slot=slot,success=0,failed=0)
    # Interleave sizes and methods across processes without sharing RNG or LR files.
    jobs=[(name,m) for name in frozen['inputs'] for m in VAE]
    for name,m in jobs[slot::WORKERS]:
        if time.time()-lock['time']>frozen['limit']:
            raise TimeoutError()
        task=name+'-'+m
        bed=OUT/'raw'/task
        rec=frozen['inputs'][name]
        a=rec['info']
        source=OUT/'data'/(name+'.npz')
        assert HASH(source)==rec['sha']
        with np.load(source) as z:
            x,y=z['x'],z['y']
        b.save(bed.with_suffix('.start'),dict(start=time.time(),slot=slot))
        here=Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                os.chdir(tmp)
                try:
                    with contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO()):
                        ix,record=v.fit(SRC,vae,m,x,y,a['k'],a['seed'])
                finally:
                    os.chdir(here)
            assert 25<=record['epochs']<=100 and record['steps']==record['epochs']*((record['train_rows']+63)//64)
            b.save(bed.with_suffix('.json'),dict(**record,name=name,chosen=ix.tolist(),input=rec['sha']))
            state['success']+=1
            print(slot,task,record['epochs'],record['seconds'],flush=True)
        except Exception as ex:
            b.save(bed.with_suffix('.error'),dict(error=repr(ex),trace=traceback.format_exc(),input=rec['sha']))
            state['failed']+=1
            print(slot,task,'error',repr(ex),flush=True)
            if state['failed']>=3:
                raise
        gc.collect()
    b.save(OUT/f'worker{slot}.json',state)


def launch():
    assert b.read(OUT/'design.json')==design()
    (OUT/'raw').mkdir()
    b.save(OUT/'start.json',dict(time=time.time(),design=HASH(OUT/'design.json')))
    args=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker',str(b.REF),str(SRC)]
    procs=[subprocess.Popen(args+[str(i)]) for i in range(WORKERS)]
    rc=[p.wait() for p in procs]
    assert rc==[0]*WORKERS,rc
    outcomes=[b.read(OUT/f'worker{i}.json') for i in range(WORKERS)]
    assert sum(x['success']+x['failed'] for x in outcomes)==372
    b.save(OUT/'done.json',dict(workers=outcomes,end=time.time()))


def evaluate(suite):
    assert (OUT/'done.json').is_file()
    if suite=='rf':
        b.REAL=tuple(SUBSETS[suite])
    b.save(OUT/f'{suite}.start.json',dict(start=time.time()))
    for name,x,y,k,info,other in dict(rf=b.rf,noise=b.noise)[suite]():
        rec=b.read(OUT/'design.json')['inputs'][name]
        identity(x,y,rec['info'])
        for m in VAE:
            pre=OUT/'raw'/(name+'-'+m+'.json')
            if not pre.is_file():
                assert pre.with_suffix('.error').is_file()
                continue
            idx=np.array(b.read(pre)['chosen'])
            if suite=='noise':
                idx=np.sort(idx)
            out=OUT/'raw'/(name+'-'+m+'-score')
            result,arrays=b.evaluate(suite,info,x,y,other,idx)
            with out.with_suffix('.npz').open('xb') as stream:
                np.savez_compressed(stream,idx=idx,**arrays)
            b.save(out.with_suffix('.json'),dict(result,subset=HASH(pre),saved=HASH(out.with_suffix('.npz'))))
            print(name,m,'scored',flush=True)
        if name==SUBSETS[suite][-1]:
            break
    b.save(OUT/f'{suite}.done.json',dict(end=time.time()))


if __name__=='__main__':
    mode=b.MODE
    if mode.startswith('prepare-'):
        prepare(mode.split('-')[1])
    elif mode.startswith('score-'):
        evaluate(mode.split('-')[1])
    elif mode=='freeze':
        b.save(OUT/'design.json',design())
        print('Frozen',HASH(OUT/'design.json'),flush=True)
    elif mode=='run':
        launch()
    elif mode=='worker':
        worker(int(sys.argv[4]))
    else:
        raise ValueError(mode)
