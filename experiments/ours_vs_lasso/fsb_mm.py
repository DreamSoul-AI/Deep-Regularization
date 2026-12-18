"""Two native MarkerMap selectors, matched FSB folds. Main script: check/freeze/run."""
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

OUT=p.STUDIES/'fsb_mm_20261216'
PLAN=p.ROOT/'docs/plans/PLAN_20261216_FSB_MM.md'
LOCK=OUT/'design.json'
SRC=Path(sys.argv[2]).resolve()
METHODS={'MM-S':'supervised_mm','MM-U':'unsupervised_mm'}
v.NAMES.update(METHODS)


def design():
    import pytorch_lightning as pl
    old=p.read(p.PARENT/'design.json')
    assert (str(torch.__version__),np.__version__,pl.__version__)==(old['torch'],old['numpy'],old['lightning'])
    assert not torch.cuda.is_available()
    assert p.version(SRC,v.REV,list(old['upstream']))==old['upstream']
    assert p.sha(Path(v.__file__))==old['files']['author_vae.py']
    inputs=p.panel()
    groups={}
    for name,rec in inputs.items():
        for method in METHODS:
            link=name
            if method=='MM-U' and name.startswith('ring-'):
                link=name.replace('ring-','xor-')
                assert inputs[link]['info']['k']==rec['info']['k']
                assert inputs[link]['split']==rec['split']
                assert p.unpack(link,inputs[link])[0].tobytes()==p.unpack(name,rec)[0].tobytes()
            key=link+'-'+method
            groups.setdefault(key,dict(name=link,method=method,assess=[]))['assess'].append(name)
    assert len(groups)==210 and sum(len(g['assess']) for g in groups.values())==240
    # Fixed permutation of jobs to spread the large matrices over all CPU workers.
    order=np.random.default_rng(1216).permutation(list(groups)).tolist()
    sources=[Path(__file__),Path(p.__file__),Path(v.__file__),PLAN,p.PARENT/'design.json']
    return dict(inputs=inputs,groups=groups,order=order,revision=v.REV,upstream=old['upstream'],
                sources={str(f.relative_to(p.ROOT)):p.sha(f) for f in sources},workers=4,seconds=7200)


def fit(vae,method,x,y,k,seed,raw):
    np.random.seed(seed)
    torch.manual_seed(seed)
    tr,va=v.split(len(x),seed)
    model,cfg,kw=v.config(SRC,method,x.shape[1],k,len(np.unique(y)))
    assert model=='MarkerMap'
    assert cfg['loss_tradeoff']==(1 if method=='MM-U' else 0)
    assert cfg['num_classes']==(None if method=='MM-U' else 2)
    net=getattr(vae,model)(**cfg)
    train=vae.utils.get_dataloader(x[tr],y[tr],64,True)
    valid=vae.utils.get_dataloader(x[va],y[va],64,False)
    trainer=vae.train_model(net,train,valid,**kw)
    idx=net.markers().detach().cpu().numpy()
    scores=net.logit_enc.detach().cpu().numpy().ravel()
    with raw.with_suffix('.npz').open('xb') as stream:
        np.savez_compressed(stream,idx=idx,scores=scores)
    finite=all(bool(torch.isfinite(t).all()) for t in net.parameters())
    val=float(trainer.callback_metrics['val_loss'])
    epochs,steps=int(trainer.current_epoch),int(trainer.global_step)
    assert 25<=epochs<=100 and steps==epochs*((len(tr)+63)//64)
    assert scores.shape==(x.shape[1],)
    status='accepted'
    if not p.subset(idx,dict(k=k,d=x.shape[1])):
        status='invalid_selection'
    elif not finite or not np.isfinite(scores).all():
        status='nonfinite_parameters'
    elif not np.isfinite(val):
        status='nonfinite_validation'
    if status in ('accepted','nonfinite_validation'):
        assert np.array_equal(np.sort(scores[idx]),np.sort(scores)[-k:])
    return dict(model=model,constructor=cfg,training=kw,epochs=epochs,steps=steps,seed=seed,
                lr=repr(float(net.lr)),validation=repr(val),finite_parameters=finite,
                status=status,chosen=idx.tolist(),sha=p.sha(raw.with_suffix('.npz')))


def worker(i):
    fixed=p.read(LOCK)
    start=p.read(OUT/'start.json')
    assert start['design']==p.sha(LOCK) and fixed==design()
    vae=v.load(SRC)
    for key in fixed['order'][i::fixed['workers']]:
        then=time.time()
        assert then-start['time']<fixed['seconds']
        group=fixed['groups'][key]
        name=group['name']
        rec=fixed['inputs'][name]
        info=rec['info']
        x,y=p.unpack(name,rec)
        assert p.hashlib.sha256(np.concatenate(v.split(len(x),info['seed'])).tobytes()).hexdigest()==rec['split']
        raw=OUT/'raw'/key
        p.save(raw.with_suffix('.start'),dict(time=then,slot=i))
        cwd=Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as folder, raw.with_suffix('.log').open('x',encoding='utf8') as logfile:
                os.chdir(folder)
                try:
                    with contextlib.redirect_stderr(logfile), contextlib.redirect_stdout(logfile):
                        item=fit(vae,group['method'],x,y,info['k'],info['seed'],raw)
                finally:
                    os.chdir(cwd)
        except Exception as ex:
            item=dict(error=repr(ex),trace=traceback.format_exc(),status='error')
            if 'nan loss during training' not in str(ex):
                p.save(raw.with_suffix('.json'),item)
                raise
        p.save(raw.with_suffix('.json'),dict(**item,**group,input=rec['sha'],elapsed=time.time()-then))
        print(i,key,item['status'],round(time.time()-then,1),flush=True)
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
    for key,group in fixed['groups'].items():
        path=OUT/'raw'/(key+'.json')
        data=p.read(path)
        assert all(data[k]==v for k,v in group.items())
        if 'sha' in data:
            assert data['sha']==p.sha(path.with_suffix('.npz'))
        records[key]=p.sha(path)
    p.save(OUT/'done.json',dict(end=time.time(),records=records,codes=codes))


def check():
    assert not OUT.exists()
    data=design()
    vae=v.load(SRC)
    rng=np.random.default_rng(21)
    x,y=rng.normal(size=(190,32)).astype('f4'),rng.integers(0,2,190)
    cwd=Path.cwd()
    with tempfile.TemporaryDirectory() as folder:
        try:
            os.chdir(folder)
            for method in METHODS:
                with open(os.devnull,'w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                    rec=fit(vae,method,x,y,3,27,Path(folder)/method)
                assert rec['status']=='accepted'
                print(method,rec['epochs'],rec['training']['auto_lr'])
        finally:
            os.chdir(cwd)
    print(len(data['groups']),'jobs verified')


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='check':
        check()
    elif sys.argv[1]=='freeze':
        fixed=design()
        OUT.mkdir()
        p.save(LOCK,fixed)
        print(p.sha(LOCK),len(fixed['groups']))
    elif sys.argv[1]=='run':
        launch()
    elif sys.argv[1]=='worker':
        worker(int(sys.argv[3]))
    else:
        raise ValueError(sys.argv[1])
