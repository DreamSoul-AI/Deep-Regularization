"""Run untouched FSB folds with the author's native ConcreteVAE implementation."""
import contextlib
import gc
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
import torch

import fsb_panel as p
import author_vae as v

OUT=p.STUDIES/'fsb_cvae_20261216'
LOCK=OUT/'design.json'
SRC=Path(sys.argv[2]).resolve()
PLAN=p.ROOT/'docs/plans/PLAN_20261216_FSB_CVAE.md'


def design():
    import pytorch_lightning as pl
    old=p.read(p.PARENT/'design.json')
    assert (str(torch.__version__),np.__version__,pl.__version__)==(old['torch'],old['numpy'],old['lightning'])
    assert not torch.cuda.is_available()
    assert p.version(SRC,v.REV,list(old['upstream']))==old['upstream']
    assert p.sha(Path(v.__file__))==old['files']['author_vae.py']
    inputs=p.panel()
    names=p.jobs()
    assert len(names)==99
    sources=[Path(__file__),Path(p.__file__),Path(v.__file__),PLAN,p.PARENT/'design.json',p.PRIOR/'coverage.csv']
    return dict(inputs={name:inputs[name] for name in names},revision=v.REV,upstream=old['upstream'],
                sources={str(f.relative_to(p.ROOT)):p.sha(f) for f in sources},workers=5,seconds=5400)


def fit(vae,name,m,raw):
    x,y=p.unpack(name,m)
    info=m['info']
    seed=info['seed']
    np.random.seed(seed)
    torch.manual_seed(seed)
    tr,va=v.split(len(x),seed)
    assert p.hashlib.sha256(np.r_[tr,va].tobytes()).hexdigest()==m['split']
    model,create,kw=v.config(SRC,'ConcreteVAE',x.shape[1],info['k'],len(np.unique(y)))
    net=getattr(vae,model)(**create)
    train=vae.utils.get_dataloader(x[tr],y[tr],64,True)
    valid=vae.utils.get_dataloader(x[va],y[va],64,False)
    trainer=vae.train_model(net,train,valid,**kw)
    ix=net.markers().detach().cpu().numpy()
    with raw.with_suffix('.npz').open('xb') as stream:
        np.savez_compressed(stream,idx=ix)
    val=float(trainer.callback_metrics['val_loss'])
    params=all(bool(torch.isfinite(t).all()) for t in net.parameters())
    epochs,steps=int(trainer.current_epoch),int(trainer.global_step)
    assert 25<=epochs<=100 and steps==epochs*((len(tr)+63)//64)
    status=('invalid_selection' if not p.subset(ix,info) else 'nonfinite_parameters' if not params
            else 'nonfinite_validation' if not np.isfinite(val) else 'accepted')
    return dict(name=name,method='ConcreteVAE',model=model,constructor=create,training=kw,epochs=epochs,
                steps=steps,seed=seed,lr=repr(float(net.lr)),validation=repr(val),finite_parameters=params,
                status=status,chosen=ix.tolist(),input=m['sha'],sha=p.sha(raw.with_suffix('.npz')))


def worker(i):
    fixed=p.read(LOCK)
    start=p.read(OUT/'start.json')
    assert start['design']==p.sha(LOCK) and fixed==design()
    vae=v.load(SRC)
    for name in list(fixed['inputs'])[i::fixed['workers']]:
        assert time.time()-start['time']<fixed['seconds']
        rec=fixed['inputs'][name]
        raw=OUT/'raw'/name
        then=time.time()
        p.save(raw.with_suffix('.start'),dict(time=then,slot=i))
        cwd=Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as folder, raw.with_suffix('.log').open('x',encoding='utf8') as logfile:
                os.chdir(folder)
                try:
                    with contextlib.redirect_stderr(logfile), contextlib.redirect_stdout(logfile):
                        item=fit(vae,name,rec,raw)
                finally:
                    os.chdir(cwd)
        except Exception as ex:
            item=dict(name=name,input=rec['sha'],error=repr(ex),trace=traceback.format_exc(),status='error')
            if 'nan loss during training' not in str(ex):
                p.save(raw.with_suffix('.json'),item)
                raise
        p.save(raw.with_suffix('.json'),dict(**item,elapsed=time.time()-then))
        print(i,name,item['status'],round(time.time()-then,1),flush=True)
        gc.collect()


def launch():
    fixed=p.read(LOCK)
    assert fixed==design()
    (OUT/'raw').mkdir()
    p.save(OUT/'start.json',dict(design=p.sha(LOCK),time=time.time()))
    cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker',str(SRC)]
    children=[subprocess.Popen(cmd+[str(i)]) for i in range(fixed['workers'])]
    codes=[c.wait() for c in children]
    assert codes==[0]*fixed['workers'],codes
    assert fixed==design()
    records={}
    for name,rec in fixed['inputs'].items():
        path=OUT/'raw'/(name+'.json')
        data=p.read(path)
        assert data['name']==name and data['input']==rec['sha']
        if 'sha' in data:
            assert data['sha']==p.sha(path.with_suffix('.npz'))
        records[name]=p.sha(path)
    p.save(OUT/'done.json',dict(end=time.time(),records=records,codes=codes))


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='freeze':
        fixed=design()
        OUT.mkdir()
        p.save(LOCK,fixed)
        print(p.sha(LOCK),len(fixed['inputs']))
    elif sys.argv[1]=='run':
        launch()
    elif sys.argv[1]=='worker':
        worker(int(sys.argv[3]))
    elif sys.argv[1]=='check':
        assert not OUT.exists()
        for key,m in design()['inputs'].items():
            p.unpack(key,m)
            assert p.subset(np.arange(m['info']['k']),m['info'])
            assert not p.subset(np.zeros(m['info']['k'],int),m['info'])
        vae=v.load(SRC)
        assert hasattr(vae,'ConcreteVAE_NMSL')
        print('verified independent 99 identities, inputs and original constructors')
    else:
        raise ValueError(sys.argv[1])
