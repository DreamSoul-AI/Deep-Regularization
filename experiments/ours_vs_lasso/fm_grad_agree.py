"""First-layer gradient agreement at the end of X training. One locked pilot."""
import argparse
import copy
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from . import fm_basis_balance as bench
from . import fm_gate_energy as prior

ref, flow, train = bench.ref, bench.flow, bench.train
ROOT = ref.ROOT
OUT = ROOT/'results/studies/fm_grad_agree_20261214'
PLAN = ROOT/'docs/plans/PLAN_20261214_FM_GRAD_AGREE.md'
LIMIT = 1200


def cases():
    for group, settings, first, d, init in [('known',bench.DEV,122201,256,0),
                                             ('transfer',bench.CHECK,122301,512,1)]:
        for i,(task,_,k) in enumerate(settings):
            for s in range(first+10*i,first+10*i+2):
                yield group, task, s, k, d, init


def agreement(spatial, derivatives):
    x = spatial.astype('f8')
    u = (x-x.mean(0)).transpose(1,0,2)
    cov = u.transpose(0,2,1)@u / len(x)
    ridge = np.maximum(.01*np.trace(cov,axis1=1,axis2=2),1e-12)
    metric = np.linalg.inv(cov+ridge[:,None,None]*np.eye(8))
    blocks = []
    for offset in (0,1):
        a = u[:,offset::2,:]
        g = derivatives[offset::2].astype('f8')
        blocks.append((a-a.mean(1,keepdims=True)).transpose(0,2,1)@(g-g.mean(0))/len(g))
    return ((metric@blocks[0])*blocks[1]).sum((1,2))


def probe(model, spatial, y):
    t = torch.zeros_like(y)
    with torch.no_grad():
        b = (flow.basis32(spatial,t)*model.gate[:,None]).flatten(1)
        h = model.endpoint[0](torch.cat([b,model.time(t),t],dim=1))
    h.requires_grad_(True)
    loss = (model.endpoint[1:](h)-y).square().sum()
    grad = torch.autograd.grad(loss,h)[0].detach().cpu().numpy()
    q = agreement(spatial.cpu().numpy(),grad)
    return q, grad


def test():
    rng=np.random.default_rng(681)
    z=rng.normal(size=(71,13,8)).astype('f4')
    a=rng.normal(size=(71,10)).astype('f4')
    q=agreement(z,a)
    direct=[]
    for f in z.astype('f8').transpose(1,0,2):
        cov=np.cov(f.T,bias=True)
        vals,vec=np.linalg.eigh(cov)
        v=f@vec/np.sqrt(vals+.01*np.trace(cov))
        b=[]
        for i in (0,1):
            g=a[i::2].astype('f8')
            b.append(v[i::2].T@(g-g.mean(0))/len(g))
        direct.append(np.sum(b[0]*b[1]))
    np.testing.assert_allclose(q,direct,rtol=1e-9,atol=1e-12)
    rev=rng.permutation(13)
    np.testing.assert_allclose(q[rev],agreement(z[:,rev],-a),atol=1e-12)
    model=bench.build(13,3)
    raw=torch.tensor(z)
    y=torch.tensor(np.sign(a[:,:1]))
    q,g=probe(model,raw,y)
    assert all(p.grad is None for p in model.parameters())
    t=torch.zeros_like(y)
    prediction=model.predict_from_basis(flow.basis32(raw,t),t,t)
    grad=torch.autograd.grad((prediction-y).square().sum(),model.endpoint[0].weight)[0]
    torch.testing.assert_close(grad[:,:13*32],torch.tensor(g).T@flow.basis32(raw,t).flatten(1))
    assert np.isfinite(q).all() and np.all((prior.gates(q)>=1)&(prior.gates(q)<=3))
    print('Validated covariance, permutation, gradient and gate bounds.',flush=True)


def design():
    src = [PLAN,Path(__file__)]+[Path(m.__file__) for m in (prior,bench,train,flow,ref)]
    assert (flow.X_STEPS,flow.WARMUP_STEPS,flow.ADMM_STEPS,flow.PROX_INTERVAL,
            flow.RHO,flow.BATCH,flow.PENALTIES['xor'])==(1500,3000,6000,32,.03,256,.021935347467660904)
    cfg = dict(sources={p.relative_to(ROOT).as_posix():ref.sha(p) for p in src},
               inputs={}, starts={}, streams={}, budget=LIMIT, steps=312000,
               torch=str(torch.__version__),numpy=np.__version__,gpu=torch.cuda.get_device_name())
    for group,task,s,k,d,init in cases():
        x=bench.data(task,s,d)
        cfg['inputs'][str(s)]=dict(group=group,task=task,k=k,d=d,init=init,digest=ref.digest(x))
        if str(d) not in cfg['starts']:
            cfg['starts'][str(d)]=ref.digest(bench.build(d,init).state_dict())
            cfg['streams'][str(d)]=ref.digest(bench.schedule(d))
    assert len(cfg['inputs'])==16
    return cfg


def run():
    cfg=ref.read(OUT/'design.json')
    assert cfg==design()
    lock=ref.sha(OUT/'design.json')
    with (OUT/'run.lock').open('x') as f:
        f.write(lock+'\n')
    begin=time.monotonic()
    state=dict(design=lock,status='running',shared={},count=0,steps=0,files={},picks={})

    def tick(tag):
        state.update(current=tag,elapsed=round(time.monotonic()-begin,3))
        ref.save(OUT/'state.json',state)
        print(tag,state['elapsed'],flush=True)
        if state['elapsed']>LIMIT:
            raise TimeoutError(tag)

    def save_np(name,**fields):
        with (OUT/name).open('xb') as f:
            np.savez(f,**fields)
        state['files'][name]=ref.sha(OUT/name)

    def pair(task,s,k,d,init,raw):
        key=str(s)
        data=bench.data(task,s,d)
        assert ref.digest(data)==cfg['inputs'][key]['digest']
        assert ref.digest(raw)==cfg['streams'][str(d)]
        x,y=(torch.from_numpy(data[v]).cuda() for v in ('x','y'))
        masks=ref.mask(raw['u'],3000,'fixed').cuda()
        draws={name:value.cuda() for name,value in raw.items()}
        shared=bench.build(d,init)
        assert ref.digest(shared.state_dict())==cfg['starts'][str(d)]
        shared.cuda()
        space=flow.spatial_basis(x)
        tick(key+'/x')
        flow.pretrain_x(shared,x)
        state['steps']+=1500
        assert shared.gate.eq(1).all()
        state['shared'][key]=ref.digest(shared.state_dict())
        q,grad=probe(shared,space,y)
        g=prior.gates(q)
        assert ref.digest(shared.state_dict())==state['shared'][key]
        state['picks'][key]={'probe':bench.rank(q,(k,))}
        save_np(key+'_probe.npz',scores=q,gate=g,grad=grad,space=space.cpu().numpy())
        for arm in ('base','agree'):
            tag=key+'_'+arm
            model=copy.deepcopy(shared)
            if arm=='agree':
                with torch.no_grad():
                    model.gate.copy_(torch.from_numpy(g))
            def snapshot(point,net):
                if point=='final':
                    gate=net.gate.detach().cpu().numpy()
                    norm=net.column_norm().detach().cpu().numpy()
                    state['picks'][key][arm]=bench.rank(abs(gate)*norm,(k,))
                    save_np(tag+'.npz',gate=gate,norm=norm)
            trained=train.fit(model,space,y,draws,masks,'fixed',snapshot)
            assert state['shared'][key]==ref.digest(shared.state_dict())
            tensors={n:w.cpu() for n,w in trained.state_dict().items()}
            assert all(torch.isfinite(t).all() for t in tensors.values())
            with (OUT/(tag+'.pt')).open('xb') as f:
                torch.save(tensors,f)
            state['files'][tag+'.pt']=ref.sha(OUT/(tag+'.pt'))
            state['steps']+=9000
            state['count']+=1
            del model,trained,tensors
            tick(tag+'/locked')
    try:
        last=None
        with torch.cuda.stream(torch.cuda.Stream()):
            for group,task,s,k,d,init in cases():
                if d!=last:
                    raw=bench.schedule(d)
                    last=d
                pair(task,s,k,d,init,raw)
        assert state['steps']==312000 and state['count']==32
        ref.save(OUT/'locked.json',state['picks'])
        state['files']['locked.json']=ref.sha(OUT/'locked.json')
        assert all(ref.sha(OUT/n)==h for n,h in state['files'].items())
        assert cfg==design() and ref.sha(OUT/'design.json')==lock
        scores={}
        delta={}
        for group,task,s,k,d,init in cases():
            cols=bench.data(task,s,d)['cols']
            vals={arm:int((cols[idx]<k).sum()) for arm,idx in state['picks'][str(s)].items()}
            scores[str(s)]=vals
            delta[task]=delta.get(task,Fraction(0))+Fraction(vals['agree']-vals['base'],2*k)
        changes=list(delta.values())
        passing=min(changes)>=0 and sum(v>0 for v in changes)>=3 and min(sum(changes[:4]),sum(changes[4:]))>0
        state.update(scores=scores,delta={k:str(v) for k,v in delta.items()},advance=passing)
        tick('verified')
        state['status']='done'
    except BaseException as exc:
        state.update(status='failed',error=repr(exc))
        raise
    finally:
        ref.save(OUT/'state.json',state)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Checks required')
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','run'])
    if parser.parse_args().action=='freeze':
        test()
        cfg=design()
        OUT.mkdir()
        ref.save(OUT/'design.json',cfg)
        print(ref.sha(OUT/'design.json'),flush=True)
    else:
        run()
