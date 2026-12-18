"""Read the frozen FSB fitting folds. No true support or held-out labels."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
STUDIES=ROOT/'results/studies'
PARENT=STUDIES/'fm_author_20261216'
PRIOR=ROOT/'results/analyses/fm_native_20261216'
TASKS={'xor':2,'ring':2,'ring+xor':4,'ring+xor+sum':6}
WIDTHS=(128,256,512,1024,2048)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p,x):
    with p.open('x',encoding='utf8') as out:
        json.dump(x,out,indent=2,allow_nan=False)


def version(repo,revision,paths):
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo).decode().strip()==revision
    assert not subprocess.check_output(['git','diff','HEAD','--',*paths],cwd=repo)
    return {path:sha(repo/path) for path in paths}


def panel():
    assert sha(PARENT/'design.json')==read(PARENT/'start.json')['design']
    old=read(PARENT/'design.json')
    folds={n:m for n,m in old['inputs'].items() if m['suite']=='syn'}
    assert set(folds)=={f'{t}-{d}-{i}' for t in TASKS for d in WIDTHS for i in range(6)}
    assert sha(PRIOR/'coverage.csv')==read(PRIOR/'verified.json')['files']['coverage.csv']
    for name,m in folds.items():
        info=m['info']
        assert info['k']==TASKS[info['task']] and info['seed']==51966
        assert name==f"{info['task']}-{info['d']}-{info['fold']}"
        assert sha(PARENT/'data'/(name+'.npz'))==m['sha']
    return folds


def unpack(name,m):
    p=PARENT/'data'/(name+'.npz')
    assert sha(p)==m['sha']
    with np.load(p) as data:
        x,y=data['x'],data['y']
    info=m['info']
    assert x.shape==(info['n'],info['d']) and np.isfinite(x).all()
    assert y.shape==(len(x),) and set(np.unique(y))=={0,1}
    return x,y


def jobs():
    with (PRIOR/'coverage.csv').open(encoding='utf8') as file:
        rows={r['name']:r for r in csv.DictReader(file) if r['suite']=='syn' and r['method']=='ConcreteVAE'}
    assert len(rows)==120 and read(PARENT/'remaining/closed.json')['omitted']==0
    done={k for k,r in rows.items() if r['status']!='unstarted'}
    assert len(done)==21 and sum(r['status']=='accepted' for r in rows.values())==6
    sources=[PARENT,PARENT/'unstarted',PARENT/'remaining']
    started=[p.name.removesuffix('-ConcreteVAE.start') for folder in sources
             for p in (folder/'raw').glob('*-ConcreteVAE.start') if p.name.removesuffix('-ConcreteVAE.start') in rows]
    assert len(started)==21 and set(started)==done
    for name in done:
        r=rows[name]
        assert sha(PARENT/r['record'])==r['digest']
    for name in rows.keys()-done:
        assert not any(list((folder/'raw').glob(name+'-ConcreteVAE.*')) for folder in sources)
    return [name for name in rows if name not in done]


def subset(idx,info):
    return (np.issubdtype(idx.dtype,np.integer) and idx.shape==(info['k'],)
            and len(np.unique(idx))==info['k'] and bool((idx>=0).all() and (idx<info['d']).all()))
