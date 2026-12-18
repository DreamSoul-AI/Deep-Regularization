"""Unmodified CGDFS selection with FSB data and no downstream evaluation."""
import gc
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch
import sklearn
import scipy
import fsb_panel as p

SRC=Path(sys.argv[2]).resolve()
sys.path.insert(0,str(SRC/'src'))
from cgdfs import config as cfg
from cgdfs.experiments import runner as r, data_pipeline as dp

REV='b7b02131c6ca1e3241bdcca8775baa468cef7e75'
OUT=p.STUDIES/'fsb_cgdfs_20261216'
LOCK=OUT/'design.json'
PLAN=p.ROOT/'docs/plans/PLAN_20261216_FSB_CGDFS.md'
YAMLS=['configs/datasets/'+key+'.yaml' for key in ['ionosphere','uci_credit_card']]


def settings(k,path=YAMLS[0]):
    c=cfg.load_config(SRC/path)
    c.dataset={'kind':'fsb','task':'classification'}
    c.environment.apply_shift=False
    c.budget_k=c.pool.k=k
    c.seed=c.outer_split_seed=51966
    c.output_dir='temporary'
    return c


def design():
    assert not torch.cuda.is_available() and torch.get_num_threads()==1
    assert Path(r.__file__).resolve().is_relative_to(SRC/'src')
    sources=[PLAN,Path(__file__),Path(p.__file__),p.PARENT/'design.json']
    upstream=p.version(SRC,REV,sorted(q.relative_to(SRC).as_posix()
                       for q in (SRC/'src/cgdfs').rglob('*.py'))+YAMLS)
    data={k:v for k,v in p.panel().items() if v['info']['d']==128}
    assert len(data)==24
    configs={}
    for k in sorted(set(p.TASKS.values())):
        a,b=[settings(k,path) for path in YAMLS]
        assert a==b and a.pool.invariance_fraction==.15 and a.invariance_guidance.bootstrap_repetitions==100
        configs[str(k)]=cfg.config_to_dict(a)
    return dict(inputs=data,revision=REV,configs=configs,upstream=upstream,
                sources={str(s.relative_to(p.ROOT)):p.sha(s) for s in sources},
                versions=[sys.version,str(torch.__version__),np.__version__,scipy.__version__,sklearn.__version__],
                workers=4,seconds=7200)


class SelectionComplete(Exception):
    pass


def select(x,y,c,smoke=False):
    # The same outer train, validation roles and split code used for HDF.
    state={}
    def prepare(config):
        fit=np.arange(len(x))
        empty=fit[:0]
        constructor=dp._fit_environment_constructor(config).fit(x,y)
        env=constructor.transform(x)
        assert np.array_equal(x,constructor.transform_features(x,env))
        a,b=dp.make_train_val_split(fit,config.val_size,config.seed+1)
        assert np.array_equal(np.sort(np.r_[a,b]),fit)
        data=dp.DatasetBundle(x,y,[str(j) for j in range(x.shape[1])],'classification')
        state.update(env=env,train=a,val=b)
        return dp.PreparedData(data,env,fit,b,empty,a,2,dp.SplitGuard(fit,empty),constructor)
    pool,aggregate=r.build_candidate_pool,r.inclusion_frequencies
    def capture_pool(*args,**kwargs):
        obj,counts,icp=pool(*args,**kwargs)
        assert icp is not None and len(icp.replication_diagnostics)==c.invariance_guidance.bootstrap_repetitions
        state.update(pool=obj.as_binary_matrix(),rho=icp.rho,replicates=len(icp.replication_diagnostics))
        print('candidate pool ready',flush=True)
        return obj,counts,icp
    def capture_masks(masks):
        scores=aggregate(masks)
        state.update(masks=masks,scores=scores)
        return scores
    def stop(X,Y,xt,yt,selected,*args):
        assert not xt and not yt
        state['idx']=selected.copy()
        raise SelectionComplete
    with tempfile.TemporaryDirectory() as temp, patch.object(r,'prepare_dataset',prepare), \
            patch.object(r,'build_candidate_pool',capture_pool),patch.object(r,'inclusion_frequencies',capture_masks), \
            patch.object(r,'evaluate_selected_features',stop):
        try:
            r.run_experiment(c,temp)
        except SelectionComplete:
            pass
        else:
            raise AssertionError('expected selection before evaluation')
    assert all(np.isfinite(t).all() for t in state.values())
    for key,n in [('masks',c.search.chains),('pool',c.pool.size)]:
        matrix=state[key]
        assert matrix.shape==(n,x.shape[1]) and np.isin(matrix,[0,1]).all()
        assert np.all(matrix.sum(axis=1)==c.budget_k)
    assert np.array_equal(state['scores'],state['masks'].mean(axis=0))
    assert np.array_equal(state['idx'],np.argsort(-state['scores'],kind='stable')[:c.budget_k])
    return state


def worker(slot):
    s=p.read(OUT/'start.json')
    fixed=p.read(LOCK)
    assert p.sha(LOCK)==s['design'] and design()==fixed
    for name in list(fixed['inputs'])[slot::fixed['workers']]:
        then=time.time()
        assert then-s['time']<fixed['seconds']
        m=fixed['inputs'][name]
        x,y=p.unpack(name,m)
        c=settings(m['info']['k'])
        raw=OUT/'raw'/name
        p.save(raw.with_suffix('.start'),dict(time=then,slot=slot))
        result=select(x,y.astype(np.int64),c)
        assert p.subset(result['idx'],m['info'])
        with raw.with_suffix('.npz').open('xb') as handle:
            np.savez_compressed(handle,**result)
        p.save(raw.with_suffix('.json'),dict(name=name,method='CGDFS',input=m['sha'],
               chosen=result['idx'].tolist(),status='accepted',elapsed=time.time()-then,sha=p.sha(raw.with_suffix('.npz'))))
        print(slot,name,round(time.time()-then,2),flush=True)
        gc.collect()


def run():
    fixed=p.read(LOCK)
    assert fixed==design()
    (OUT/'raw').mkdir()
    p.save(OUT/'start.json',dict(design=p.sha(LOCK),time=time.time()))
    cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker',str(SRC)]
    jobs=[subprocess.Popen(cmd+[str(i)]) for i in range(fixed['workers'])]
    deadline=p.read(OUT/'start.json')['time']+fixed['seconds']
    try:
        codes=[job.wait(timeout=max(0,deadline-time.time())) for job in jobs]
    finally:
        for job in jobs:
            if job.poll() is None:
                job.kill()
                job.wait()
    assert codes==[0]*len(jobs) and design()==fixed
    records={}
    for name in fixed['inputs']:
        path=OUT/'raw'/(name+'.json')
        assert p.read(path)['sha']==p.sha(path.with_suffix('.npz'))
        records[name]=p.sha(path)
    p.save(OUT/'done.json',dict(end=time.time(),records=records,codes=codes))


if __name__=='__main__':
    torch.set_num_threads(1)
    action=sys.argv[1]
    if action=='check':
        assert not OUT.exists()
        print(len(design()['inputs']),'cases')
        rng=np.random.default_rng(8)
        c=settings(2)
        # Tiny software fixture, random non-study arrays only.
        c.pool.size=12
        c.invariance_guidance.bootstrap_repetitions=2
        state=select(rng.normal(size=(150,8)).astype('f4'),rng.integers(0,2,150),c)
        print('smoke passed',state['masks'].shape)
    elif action=='freeze':
        fixed=design()
        OUT.mkdir()
        p.save(LOCK,fixed)
        print(p.sha(LOCK))
    elif action=='worker':
        worker(int(sys.argv[3]))
    elif action=='run':
        run()
    else:
        raise ValueError(action)
