"""Original Concrete Autoencoders on the frozen 128-column FSB panel."""
import contextlib
import gc
import io
from importlib import metadata
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import fsb_panel as p

SRC=Path(sys.argv[2]).resolve()
UP='concrete_autoencoder/concrete_autoencoder/__init__.py'
REV='cc9ba622ac30f4c21f96cdbf2f450d591817e08b'
OUT=p.STUDIES/'fsb_cae_20261216'
LOCK=OUT/'design.json'
PLAN=p.ROOT/'docs/plans/PLAN_20261216_FSB_CAE.md'


def design():
    assert os.environ['TF_USE_LEGACY_KERAS']=='1' and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    versions={x:metadata.version(x) for x in ('tensorflow','tf_keras','numpy')}
    upstream=p.version(SRC,REV,[UP,'README.md'])
    folds={k:v for k,v in p.panel().items() if v['info']['d']==128}
    groups={}
    for i in range(6):
        a,b=f'xor-128-{i}',f'ring-128-{i}'
        assert folds[a]['info']['k']==folds[b]['info']['k']==2
        assert folds[a]['info']['x']==folds[b]['info']['x']
        x,y=[p.unpack(key,folds[key])[0] for key in (a,b)]
        assert x.tobytes()==y.tobytes()
        groups[a]=[a,b]
    for task in ('ring+xor','ring+xor+sum'):
        for i in range(6):
            name=f'{task}-128-{i}'
            groups[name]=[name]
    assert len(groups)==18 and len(folds)==24
    assert sorted(sum(groups.values(),[]))==sorted(folds)
    sources=[PLAN,Path(__file__),Path(p.__file__),p.PARENT/'design.json']
    return dict(groups=groups,inputs=folds,versions=versions,revision=REV,workers=6,seconds=5400,
                upstream=upstream,sources={str(s.relative_to(p.ROOT)):p.sha(s) for s in sources})


def libraries():
    sys.path.insert(0,str(SRC/'concrete_autoencoder'))
    import concrete_autoencoder as cae
    import tensorflow as tf
    assert Path(cae.__file__).resolve()==(SRC/UP).resolve()
    assert not tf.config.list_physical_devices('GPU')
    return cae,tf


class Progress(io.TextIOBase):
    def __init__(self,stream):
        self.stream=stream
        self.count=0
        self.trials=[]
        self.reading=False
    def write(self,s):
        if s.startswith('mean max of probabilities:'):
            self.reading=True
            self.count+=1
        elif self.reading and s.strip():
            self.reading=False
            self.stream.write(f'{self.count},{s.strip()}\n')
            if self.count%20==0:
                self.stream.flush()
        elif s.startswith('Model:'):
            self.trials.append(self.count)
        return len(s)


def estimator(cae,tf,k,d):
    model=cae.ConcreteAutoencoderFeatureSelector(K=k,output_function=lambda z:tf.keras.layers.Dense(d)(z))
    assert (model.num_epochs,model.tryout_limit,model.learning_rate,model.start_temp,model.min_temp)==(300,5,.001,10.,.1)
    return model


def worker(slot):
    fixed=p.read(LOCK)
    lock=p.read(OUT/'start.json')
    assert fixed==design() and lock['design']==p.sha(LOCK)
    cae,tf=libraries()
    for name in list(fixed['groups'])[slot::fixed['workers']]:
        then=time.time()
        assert then-lock['time']<fixed['seconds']
        rec=fixed['inputs'][name]
        info=rec['info']
        x=p.unpack(name,rec)[0]
        path=OUT/'raw'/name
        p.save(path.with_suffix('.start'),dict(slot=slot,start=then,input=rec['sha']))
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(info['seed'])
        model=estimator(cae,tf,info['k'],info['d'])
        with path.with_suffix('.csv').open('x') as log:
            out=Progress(log)
            with contextlib.redirect_stdout(out):
                model.fit(x,x)
        idx=model.get_support(indices=True)
        prob=model.probabilities
        logits=model.concrete_select.logits.numpy()
        target=cae.StopperCallback().mean_max_target
        assert target==.998 and np.isfinite(prob).all() and np.isfinite(logits).all()
        assert idx.shape==(info['k'],) and np.array_equal(idx,logits.argmax(1))
        assert np.allclose(prob.sum(1),1,atol=2e-6)
        assert all(np.isfinite(a).all() for a in model.model.get_weights())
        assert 0<out.count<=9300 and model.batch_size==16
        status='accepted' if p.subset(idx,info) else 'duplicate'
        if (np.sum(logits==logits.max(1,keepdims=True),axis=1)>1).any():
            status='tie'
        with path.with_suffix('.npz').open('xb') as file:
            np.savez_compressed(file,idx=idx,prob=prob,logits=logits)
        mean=float(prob.max(1).mean())
        p.save(path.with_suffix('.json'),dict(name=name,method='CAE-linear',chosen=idx.tolist(),
               names=fixed['groups'][name],status=status,sha=p.sha(path.with_suffix('.npz')),
               input=rec['sha'],log=p.sha(path.with_suffix('.csv')),epochs=out.count,
               trial_starts=out.trials,seed=info['seed'],elapsed=time.time()-then,
               mean_max=mean,threshold=target,converged=mean>=target))
        print(slot,name,out.count,status,round(time.time()-then),flush=True)
        del model
        gc.collect()


def launch():
    fixed=p.read(LOCK)
    assert fixed==design()
    (OUT/'raw').mkdir()
    p.save(OUT/'start.json',dict(design=p.sha(LOCK),time=time.time()))
    cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker',str(SRC)]
    workers=[subprocess.Popen(cmd+[str(i)]) for i in range(fixed['workers'])]
    codes=[w.wait() for w in workers]
    assert not any(codes),codes
    assert design()==fixed
    records={}
    for name in fixed['groups']:
        file=OUT/'raw'/(name+'.json')
        item=p.read(file)
        assert p.sha(file.with_suffix('.npz'))==item['sha']
        assert p.sha(file.with_suffix('.csv'))==item['log']
        records[name]=p.sha(file)
    p.save(OUT/'done.json',dict(end=time.time(),records=records,codes=codes))


if __name__=='__main__':
    if sys.argv[1]=='check':
        data=design()
        assert not OUT.exists()
        cae,tf=libraries()
        assert cae.StopperCallback().mean_max_target==.998
        tf.keras.utils.set_random_seed(29)
        obj=estimator(cae,tf,4,32)
        obj.num_epochs=2
        obj.tryout_limit=1
        x=np.random.default_rng(9).normal(size=(52,32)).astype('f4')
        log=io.StringIO()
        redirect=Progress(log)
        with contextlib.redirect_stdout(redirect):
            obj.fit(x,x)
        assert redirect.count==2 and len(log.getvalue().splitlines())==2
        np.testing.assert_array_equal(obj.get_support(indices=True),obj.concrete_select.logits.numpy().argmax(1))
        print('smoke passed',data['versions'],redirect.trials)
    elif sys.argv[1]=='freeze':
        fixed=design()
        OUT.mkdir()
        p.save(LOCK,fixed)
        print('frozen',p.sha(LOCK))
    elif sys.argv[1]=='run':
        launch()
    elif sys.argv[1]=='worker':
        worker(int(sys.argv[3]))
    else:
        raise ValueError(sys.argv[1])
