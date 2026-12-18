"""Paired FM data and objective ablations. python -B -m experiments.ours_vs_lasso.fm_factors freeze|run."""
import copy
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import conditional_flow as flow, fm_label_path as path, xor_adaln as util
from . import xor_label_objective as direct, flow_dimension_dag as dag

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT/'docs/plans/PLAN_20261216_FM_FACTORS.md'
OUT = ROOT/'results/studies/fm_factors_20261216'
M6 = OUT.parent/'fm_generative_20261216'
CASES = {str(26121600+i+j):('xor' if i==0 else 'ring+xor') for i in (0,10) for j in range(1,5)}
D = 256
CELLS = [(64,64),(64,512),(512,512),(64,4096),(512,4096)]
M5 = ['FM-L1','Direct-PQI','Direct-L1']
C = .021935347467660904
H = flow.WARMUP_STEPS
read = lambda p: json.loads(p.read_bytes())


def data_for(key):
    rng=np.random.RandomState(int(key))
    raw=rng.rand(4096,D)
    u=raw[:512]-.5
    if CASES[key]=='xor':
        y=u[:,0]*(-u[:,1])>=0
    else:
        ring=np.abs(np.sqrt(np.square(u[:,0])+np.square(u[:,1]))-.35)<=.0704
        y=ring | (u[:,2]*(-u[:,3])>=.0337)
    perm=rng.permutation(D)
    return dict(x=np.ascontiguousarray(2*raw[:,perm]-1,dtype=np.float32),
                y=(2*y[:,None].astype(np.float32)-1),perm=perm)


def init():
    torch.default_generator.manual_seed(0)
    return flow.ConditionalLabelEndpoint(D)


def design():
    paths=[Path(__file__), PLAN, ROOT/'tests/ours_vs_lasso/test_fm_factors.py',
           Path(__file__).with_name('report_fm_factors.py')]+[Path(m.__file__) for m in (flow,path,util,direct,dag)]
    assert (flow.X_STEPS,H,flow.ADMM_STEPS,flow.BATCH,flow.PROX_INTERVAL)==(1500,3000,6000,256,32)
    assert flow.RHO==.03 and flow.PENALTIES['xor']==C
    source={f.relative_to(ROOT).as_posix():util.sha(f) for f in paths}
    inputs={key:util.digest(data_for(key)) for key in CASES}
    draws={str(n):path.schedule(n,D,'cpu')[1] for n in (64,512)}
    return dict(inputs=inputs,cases=CASES,source=source,draws=draws,initial=util.digest(init().state_dict()),
                cells=[list(v) for v in CELLS],m5=M5,d=D,init=0,penalty=C,torch=str(torch.__version__),
                numpy=np.__version__,budget=4800)


@torch.no_grad()
def l1(model,z,dual,penalty):
    center=model.gate+dual
    z.copy_(center.sign()*(center.abs()-penalty/flow.RHO).clamp_min(0))
    dual.add_(model.gate-z)


def adam(model):
    return torch.optim.AdamW(model.parameters(),lr=model.gate.new_tensor(.001),
                             weight_decay=.0001,fused=True,capturable=True)


def warm(base,a,kind):
    model=copy.deepcopy(base)
    if kind=='Direct':
        model=direct.DirectEndpoint(D).cuda()
        model.load_state_dict(base.state_dict())
    assert util.digest(model.state_dict())==util.digest(base.state_dict())
    opt=adam(model)
    space,clean,t,noisy,rows,masks=a
    path.train_segment(model,space,clean[:H],t[:H],noisy[:H],rows[:H],opt,masks,lambda:None)
    assert all(int(opt.state[p]['step'])==H for p in model.parameters())
    return model,opt


def arrays(x,y,draws):
    t,rows=draws['uniform'],draws['rows']
    clean=y[rows]
    return flow.spatial_basis(x),clean,t,torch.lerp(draws['noise'],clean,t),rows,draws['masks']


def sparse(start,a,rule):
    model=copy.deepcopy(start[0])
    opt=adam(model)
    opt.load_state_dict(copy.deepcopy(start[1].state_dict()))
    space,clean,t,noisy,rows,_=a
    trace=[]
    original = flow.update_ratio_admm if rule=='PQI' else l1

    @torch.no_grad()
    def step(m,z,dual,penalty):
        assert penalty==C
        original(m,z,dual,penalty)
        trace.append(torch.stack([m.gate.detach(),m.column_norm(),z,dual]))

    with patch.object(flow,'update_ratio_admm',step):
        path.train_segment(model,space,clean[H:],t[H:],noisy[H:],rows[H:],opt,None,lambda:None)
    assert all(int(opt.state[p]['step'])==9000 for p in model.parameters())
    assert all(int(start[1].state[p]['step'])==3000 for p in start[0].parameters())
    assert len(trace)==188
    with torch.no_grad():
        track=torch.stack(trace)
        assert all(torch.isfinite(p).all() for p in model.parameters())
        assert torch.isfinite(track).all()
        gate,norm=track[-1,:2]
        scores=gate.abs()*norm
        dense=model.endpoint[0].weight[:,:32*D].reshape(128,D,32)
        np.testing.assert_allclose(dense.double().norm(dim=(0,2)).cpu(),norm.cpu(),rtol=2e-5,atol=1e-6)
        return dict(track=track.cpu().numpy(),scores=scores.cpu().numpy()),util.digest(model.state_dict())


def verify_baselines():
    receipt=read(M6/'verified.json')
    assert (receipt['selections'],receipt['downstream_fits'],receipt['order_diagnostics'])==(288,72,14)
    for name,h in receipt['files'].items():
        assert util.sha(M6/name)==h,name
    return util.sha(M6/'verified.json')


def run():
    lock=OUT/'design.json'
    fixed=read(lock)
    assert fixed==design()
    m6=verify_baselines()
    with (OUT/'run.lock').open('x') as f:
        f.write(util.sha(lock)+'\n')
    start=time.monotonic()
    state=dict(design=util.sha(lock),m6=m6,start=time.time(),stage='M4',fits={},prefixes={})
    raw=OUT/'raw'
    raw.mkdir()

    def status():
        state['elapsed']=round(time.monotonic()-start,3)
        util.save(OUT/'state.json',state)
        if state['elapsed']>fixed['budget']:
            raise TimeoutError()

    def case(key):
        data=data_for(key)
        assert util.digest(data)==fixed['inputs'][key]
        return torch.from_numpy(data['x']).cuda(),torch.from_numpy(data['y']).cuda()

    def record(key,ny,nx,label,base,pre,a):
        name=f'{key}-{ny}-{nx}-{label}'
        assert name not in state['fits']
        status()
        payload,digest=sparse(pre,a,label.split('-')[1])
        dest=raw/(name+'.npz')
        with dest.open('xb') as f:
            np.savez_compressed(f,**payload)
        state['fits'][name]=dict(key=key,ny=ny,nx=nx,label=label,model=digest,sha=util.sha(dest),
            x=util.digest(base.state_dict()),warm=util.digest(pre[0].state_dict()),stage=state['stage'])
        status()
        print(state['stage'],len(state['fits']),name,state['elapsed'],flush=True)

    try:
        status()
        draws={}
        with torch.cuda.stream(torch.cuda.Stream()):
            for ny in (64,512):
                draws[ny],sha=path.schedule(ny,D,'cuda')
                assert sha==fixed['draws'][str(ny)]
            for key in CASES:
                x,y=case(key)
                ypaths={n:arrays(x[:n],y[:n],draws[n]) for n in draws}
                for nx in (64,512,4096):
                    base=init().cuda()
                    assert util.digest(base.state_dict())==fixed['initial']
                    flow.pretrain_x(base,x[:nx])
                    assert base.gate.requires_grad and torch.all(base.gate==1)
                    for ny,amount in CELLS:
                        if amount!=nx:
                            continue
                        pre=warm(base,ypaths[ny],'FM')
                        if nx==ny==512:
                            dest=raw/(key+'.pt')
                            with dest.open('xb') as stream:
                                torch.save((base.state_dict(),pre[0].state_dict(),pre[1].state_dict()),stream)
                            state['prefixes'][key]=util.sha(dest)
                        record(key,ny,nx,'FM-PQI',base,pre,ypaths[ny])
            assert len(state['fits'])==40
            state['stage']='M5'
            status()
            for key in CASES:
                dest=raw/(key+'.pt')
                assert util.sha(dest)==state['prefixes'][key]
                x,y=case(key)
                a=arrays(x[:512],y,draws[512])
                x_state,fm_state,adam_state=torch.load(dest,weights_only=True,map_location='cuda')
                base=init().cuda()
                base.load_state_dict(x_state)
                fm=init().cuda()
                fm.load_state_dict(fm_state)
                opt=adam(fm)
                opt.load_state_dict(adam_state)
                shared=state['fits'][key+'-512-512-FM-PQI']
                assert shared['x']==util.digest(base.state_dict()) and shared['warm']==util.digest(fm.state_dict())
                record(key,512,512,'FM-L1',base,(fm,opt),a)
                pre=warm(base,a,'Direct')
                for label in M5[1:]:
                    record(key,512,512,label,base,pre,a)
        assert len(state['fits'])==64 and fixed==design()
        state['stage']='done'
        status()
    except BaseException as ex:
        state.update(stage='stopped',error=repr(ex))
        util.save(OUT/'state.json',state)
        raise


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='freeze':
        OUT.mkdir(parents=True,exist_ok=True)
        fixed=design()
        with (OUT/'design.json').open('x') as f:
            json.dump(fixed,f,indent=2)
        print('Frozen',util.sha(OUT/'design.json'))
    elif sys.argv[1]=='run':
        run()
    else:
        raise ValueError(sys.argv[1])
