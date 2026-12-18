"""Append-only M5 extension. Run freeze then run from repository root."""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import fm_factors as f, fm_basis_balance as bench, report_fm_factors as check

ROOT=f.ROOT
OUT=ROOT/'results/studies/fm_synthetic_grid_20261216'
PLAN=ROOT/'docs/plans/PLAN_20261216_FM_SYNTHETIC_GRID.md'
GEN=ROOT/'Feature-Selection-Benchmark/src/data.py'
FLOW=f.flow
util=f.util
LABELS=['FM-PQI','FM-L1','Direct-PQI','Direct-L1']
D,N=256,512
TASKS=[('ring',2),('ring+xor+sum',6)]+[(t,k) for t,_,k in bench.DEV+bench.CHECK]
CASES={str(26121621+10*i+j):(t,k) for i,(t,k) in enumerate(TASKS) for j in range(4 if i<2 else 2)}
BUDGET=5400


def inputs(key):
    task,k=CASES[key]
    if task in ('ring','ring+xor+sum'):
        spec=importlib.util.spec_from_file_location('fsb_data',GEN)
        data=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(data)
        np.random.seed(int(key))
        gen=data.generate_ring_dataset if task=='ring' else data.generate_ring_xor_sum_dataset
        x,y=gen(N,D)
        perm=np.random.permutation(D)
        x=np.ascontiguousarray(2*x[:,perm]-1,dtype=np.float32)
        y=(2*y[:,None]-1).astype(np.float32)
    else:
        raw=bench.data(task,int(key),D)
        x,y,perm=raw['x'][:N],raw['y'][:N],raw['cols']
    assert x.shape==(N,D) and y.shape==(N,1) and np.isfinite(x).all()
    assert set(np.unique(y))=={-1.,1.} and sorted(perm)==list(range(D)) and 0<k<D
    return dict(x=x,y=y,perm=perm)


def design():
    old=f.read(f.OUT/'design.json')
    assert old==f.design()
    assert len(CASES)==24 and len(TASKS)==10 and not set(CASES).intersection(f.CASES)
    sources=[Path(__file__),PLAN,GEN,Path(bench.__file__),Path(bench.train.__file__)]
    return dict(source={p.relative_to(ROOT).as_posix():util.sha(p) for p in sources},
                previous=util.sha(f.OUT/'design.json'),previous_state=util.sha(f.OUT/'state.json'),
                labels=LABELS,initial=old['initial'],draws=old['draws']['512'],seconds=BUDGET,
                tasks={k:list(v) for k,v in CASES.items()},data={key:util.digest(inputs(key)) for key in CASES})


def run():
    lock=OUT/'design.json'
    fixed=f.read(lock)
    assert fixed==design()
    start=time.monotonic()
    with (OUT/'run.lock').open('x') as io:
        io.write(util.sha(lock))
    raw=OUT/'raw'
    raw.mkdir()
    state=dict(status='running',started=time.time(),design=util.sha(lock),fits={},prefixes={})

    def status():
        state['elapsed']=round(time.monotonic()-start,3)
        util.save(OUT/'state.json',state)
        if state['elapsed']>BUDGET:
            raise TimeoutError()
    try:
        status()
        with torch.cuda.stream(torch.cuda.Stream()):
            draws,draw_hash=f.path.schedule(N,D,'cuda')
            assert draw_hash==fixed['draws']
            for key,(task,k) in CASES.items():
                state['current']=key
                status()
                data=inputs(key)
                assert util.digest(data)==fixed['data'][key]
                x,y=[torch.from_numpy(data[name]).cuda() for name in ('x','y')]
                a=f.arrays(x,y,draws)
                base=f.init().cuda()
                assert util.digest(base.state_dict())==fixed['initial']
                FLOW.pretrain_x(base,x)
                assert base.gate.requires_grad and torch.all(base.gate==1)
                sha=util.digest(base.state_dict())
                if task in ('ring','ring+xor+sum'):
                    p=raw/f'{key}.pt'
                    with p.open('xb') as io:
                        torch.save(base.state_dict(),io)
                    state['prefixes'][key]=util.sha(p)
                for family in ('FM','Direct'):
                    pre=f.warm(base,a,family)
                    warm=util.digest(pre[0].state_dict())
                    for rule in ('PQI','L1'):
                        name=f'{key}-{family}-{rule}'
                        assert name not in state['fits']
                        state['current']=name
                        status()
                        arrays,digest=f.sparse(pre,a,rule)
                        assert util.digest(pre[0].state_dict())==warm
                        dest=raw/f'{name}.npz'
                        with dest.open('xb') as io:
                            np.savez_compressed(io,**arrays)
                        np.testing.assert_array_equal(check.audit(arrays['track'],rule),arrays['scores'])
                        state['fits'][name]=dict(x=sha,warm=warm,model=digest,sha=util.sha(dest))
                        status()
                        print(len(state['fits']),task,name,state['elapsed'],flush=True)
        assert len(state['fits'])==96 and fixed==design()
        state['status']='done'
        status()
    except BaseException as ex:
        state.update(status='stopped',error=repr(ex))
        util.save(OUT/'state.json',state)
        raise


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='freeze':
        OUT.mkdir(parents=True,exist_ok=True)
        config=design()
        with (OUT/'design.json').open('x') as io:
            json.dump(config,io,indent=2)
        print('freeze',util.sha(OUT/'design.json'))
    elif sys.argv[1]=='run':
        run()
    else:
        raise ValueError(sys.argv[1])
