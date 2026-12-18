"""M3. Exact paired interventions on saved X states. No truth is read by fit()."""
import copy
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from . import fm_synthetic_grid as grid
from . import fm_factors as f

flow=f.flow
util=f.util
ROOT=f.ROOT
OUT=ROOT/'results/studies/fm_warm_mechanisms_20261216'
PLAN=ROOT/'docs/plans/PLAN_20261216_WARM_MECHANISMS.md'
ARMS=['Early-masked','Early-clean','Freeze-first','Freeze-trunk','Noisy-X','Joint-XY']
CASES={k:(t,2 if t=='xor' else 4) for k,t in f.CASES.items()}
CASES.update({k:v for k,v in grid.CASES.items() if v[0] in ('ring','ring+xor+sum')})
LIMIT=5400
TOTAL=9000


def data_for(key):
    if key in f.CASES:
        raw=f.data_for(key)
        return dict(x=raw['x'][:512],y=raw['y'],perm=raw['perm'])
    return grid.inputs(key)


def reference(key,check=False):
    old=key in f.CASES
    folder=f.OUT if old else grid.OUT
    state=f.read(folder/'state.json')
    if old:
        assert state['stage']=='done'
    else:
        assert state['status']=='done'
    name=key+('-512-512' if old else '')+'-FM-PQI'
    rec=state['fits'][name]
    prefix=folder/f'raw/{key}.pt'
    dest=folder/f'raw/{name}.npz'
    assert util.sha(dest)==rec['sha'] and util.sha(prefix)==state['prefixes'][key]
    if check:
        return dict(model=rec['model'],start=rec['x'],prefix=state['prefixes'][key],ref=rec['sha'],
                    input=util.digest(data_for(key)))
    return prefix,dest,rec


def design():
    assert len(CASES)==16 and grid.design()==f.read(grid.OUT/'design.json')
    data={key:reference(key,True) for key in CASES}
    parents=[f.OUT/'state.json',grid.OUT/'state.json',grid.OUT/'design.json']
    files=parents+[PLAN,Path(__file__),ROOT/'tests/ours_vs_lasso/test_warm_mechanisms.py']
    return dict(files={p.relative_to(ROOT).as_posix():util.sha(p) for p in files},cases=data,
                arms=ARMS,limit=LIMIT,draws=f.read(f.OUT/'design.json')['draws']['512'])


def restored(key):
    p,_,meta=reference(key)
    base=f.init().cuda()
    obj=torch.load(p,weights_only=True,map_location='cpu')
    base.load_state_dict(obj[0] if key in f.CASES else obj)
    assert util.digest(base.state_dict())==meta['x']
    assert torch.all(base.gate==1)
    return base


def centers(x):
    return x.new_tensor([-2.5,-1.5,-.65,0.,.65,1.5,2.5]),x.new_tensor([0.,1/3,2/3,1.])


def xy_loss(model,head,x,rows,t,yt,target,mask,noise,variance,knots=None):
    x0=x.index_select(0,rows)
    xt=torch.lerp(noise,x0,t)
    space,time_grid=centers(x) if knots is None else knots
    bumps=(-(xt.unsqueeze(-1)-space).square()/.65).exp()
    spatial=torch.cat((bumps,xt.unsqueeze(-1)),dim=-1)
    temporal=(-(t-time_grid).square()/.10).exp()
    basis=(spatial.unsqueeze(-1)*temporal[:,None,None,:]).flatten(-2)*mask[:,None]
    scale=(t.square()+(1-t).square()).sqrt()
    h=model.endpoint[:-1](torch.cat([(model.gate[:,None]*basis).flatten(1),model.time(t),yt/scale],dim=1))
    estimate=t*yt/scale.square()+(1-t)*model.endpoint[-1](h)/scale
    loss=(estimate-target).square().mean()
    if head is not None:
        std=(variance*t.square()+(1-t).square()).sqrt()
        predicted=variance*t*xt/std.square()+(1-t)*head(h)/std
        loss=loss+(predicted-x0).square().mean()
    return loss


def captured_update(model,optimizer,inputs,tick,n,after):
    buffers=[torch.empty_like(v[0]) for v in inputs]
    graph=torch.cuda.CUDAGraph()

    def update():
        optimizer.zero_grad(set_to_none=True)
        loss=tick(*buffers)
        loss.backward()
        optimizer.step()
        return loss.detach()
    losses=torch.empty(n,device=model.gate.device)
    for i in range(n):
        for src,buf in zip(inputs,buffers):
            buf.copy_(src[i])
        if i<3:
            loss=update()
        else:
            if i==3:
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                    loss=update()
            graph.replay()
        losses[i].copy_(loss)
        if after is not None:
            after(i+1)
    if not torch.isfinite(losses).all():
        raise FloatingPointError('nonfinite segment')


def warm_xy(model,opt,x,arrays,joint):
    _,target,t,noisy,rows,masks=arrays
    head=None
    if joint:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(30)
            head=nn.Linear(128,x.shape[1]).to(x.device)
        opt.add_param_group(dict(params=list(head.parameters())))
    variance=x.var(unbiased=False)
    knots=centers(x)  # CPU-to-device constants cannot be allocated inside a captured step.
    random=torch.Generator(device=x.device).manual_seed(121630)
    # Generate one full row-noise batch at a time on-device. Capture uses the
    # default CUDA generator, seeded independently of all precomputed Y draws.
    torch.cuda.set_rng_state(random.get_state(),device=x.device)
    def tick(idx,tt,yt,clean,mask):
        noise=torch.randn(len(idx),x.shape[1],device=x.device)
        return xy_loss(model,head,x,idx,tt,yt,clean,mask,noise,variance,knots)
    captured_update(model,opt,[rows,t,noisy,target,masks],tick,f.H,None)
    if joint:
        assert all(int(opt.state[p]['step'])==f.H for p in head.parameters())
        for p in head.parameters():
            del opt.state[p]
        opt.param_groups.pop()


def early(model,opt,a,masked,update):
    space,clean,t,yt,rows,masks=a
    z=model.gate.detach().clone()
    dual=torch.zeros_like(z)
    full=torch.ones(len(rows),space.shape[1],device=space.device)
    if masked:
        full[:len(masks)]=masks
    knots=t.new_tensor([0.,1/3,2/3,1.])
    def tick(idx,tt,noisy,target,mask):
        temporal=(-(tt-knots).square()/.10).exp()
        b=(space.index_select(0,idx).unsqueeze(-1)*temporal[:,None,None,:]).flatten(-2)
        pred=model.predict_from_basis(b*mask[:,None],noisy,tt)
        return (pred-target).square().mean()+.5*flow.RHO*(model.gate-z+dual).square().sum()
    def after(i):
        if i%flow.PROX_INTERVAL==0 or i==len(rows):
            update(model,z,dual,f.C)
    captured_update(model,opt,[rows,t,yt,clean,full],tick,len(rows),after)


def freeze(model,opt,a,depth):
    space,clean,t,noisy,rows,masks=a
    held=list(model.endpoint[:depth].parameters())
    assert len(held)==(2 if depth==1 else 8)
    saved=[p.detach().clone() for p in held]
    for p in held:
        p.requires_grad_(False)
    f.path.train_segment(model,space,clean[:f.H],t[:f.H],noisy[:f.H],rows[:f.H],opt,masks,lambda:None)
    for p,v in zip(held,saved):
        assert torch.equal(p,v) and p not in opt.state and p.grad is None
        p.requires_grad_(True)
    return {id(p) for p in held}


def fit(base,x,a,arm):
    model=copy.deepcopy(base)
    opt=f.adam(model)
    trace=[]
    held=set()
    original=flow.update_ratio_admm
    @torch.no_grad()
    def save_step(m,z,u,penalty):
        assert penalty==f.C
        original(m,z,u,penalty)
        trace.append(torch.stack([m.gate.detach(),m.column_norm(),z,u]))
    if arm.startswith('Early'):
        early(model,opt,a,arm=='Early-masked',save_step)
        warm_hash=None
    else:
        if arm.startswith('Freeze'):
            held=freeze(model,opt,a,1 if arm=='Freeze-first' else 8)
        else:
            assert arm in ('Noisy-X','Joint-XY')
            warm_xy(model,opt,x,a,arm=='Joint-XY')
        warm_hash=util.digest(model.state_dict())
        space,clean,t,noisy,rows,_=a
        with patch.object(flow,'update_ratio_admm',save_step):
            f.path.train_segment(model,space,clean[f.H:],t[f.H:],noisy[f.H:],rows[f.H:],opt,None,lambda:None)
    assert len(trace)==(282 if arm.startswith('Early') else 188)
    assert all(int(opt.state[p]['step'])==(6000 if id(p) in held else TOTAL) for p in model.parameters())
    assert all(torch.isfinite(p).all() for p in model.parameters())
    raw=torch.stack(trace)
    assert torch.isfinite(raw).all()
    with torch.no_grad():
        w=model.endpoint[0].weight[:,:32*f.D].reshape(128,f.D,32)
        torch.testing.assert_close(raw[-1,1],w.double().norm(dim=(0,2)).float(),rtol=2e-5,atol=1e-6)
    return dict(track=raw.cpu().numpy(),scores=(raw[-1,0].abs()*raw[-1,1]).cpu().numpy()),warm_hash,util.digest(model.state_dict())


def run():
    start=time.monotonic()
    fixed=f.read(OUT/'design.json')
    assert design()==fixed
    with (OUT/'run.lock').open('x') as io:
        io.write(util.sha(OUT/'design.json'))
    raw=OUT/'raw'
    raw.mkdir()
    state=dict(status='running',started=time.time(),design=util.sha(OUT/'design.json'),fits={})
    def save():
        state['elapsed']=round(time.monotonic()-start,3)
        util.save(OUT/'state.json',state)
        if state['elapsed']>LIMIT:
            raise TimeoutError()
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            draws,h=f.path.schedule(512,f.D,'cuda')
            assert h==fixed['draws']
            for key,(task,k) in CASES.items():
                data=data_for(key)
                assert util.digest(data)==fixed['cases'][key]['input']
                x,y=[torch.from_numpy(data[n]).cuda() for n in ('x','y')]
                a=f.arrays(x,y,draws)
                model=restored(key)
                for arm in ARMS:
                    name=key+'-'+arm
                    state['current']=name
                    save()
                    values,warm,digest=fit(model,x,a,arm)
                    assert util.digest(model.state_dict())==fixed['cases'][key]['start']
                    dest=raw/(name+'.npz')
                    with dest.open('xb') as file:
                        np.savez_compressed(file,**values)
                    state['fits'][name]=dict(model=digest,warm=warm,sha=util.sha(dest))
                    save()
                    print(len(state['fits']),task,name,state['elapsed'],flush=True)
        assert len(state['fits'])==96 and design()==fixed
        state['status']='done'
        save()
    except BaseException as ex:
        state.update(status='stopped',error=repr(ex))
        util.save(OUT/'state.json',state)
        raise


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='freeze':
        fixed=design()
        OUT.mkdir(exist_ok=False)
        with (OUT/'design.json').open('x') as file:
            json.dump(fixed,file,indent=2)
        print('Frozen',util.sha(OUT/'design.json'))
    elif sys.argv[1]=='run':
        run()
    else:
        raise ValueError(sys.argv[1])
