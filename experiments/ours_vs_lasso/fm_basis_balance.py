"""Small, paired mlp_50 pilot. No task identity or support enters the transform."""
import argparse
import time
from pathlib import Path
from fractions import Fraction

import numpy as np
import torch
from scipy.special import ndtr

from . import fm_xor_p2 as train

ref, flow = train.ref, train.flow
ROOT = ref.ROOT
OUT = ROOT/'results/studies/fm_basis_balance_20261214'
PLAN = ROOT/'docs/plans/PLAN_20261214_FM_BASIS_BALANCE.md'
DAG = ROOT/'Feature-Selection-Benchmark/data/dag.npz'
DAG_SHA = 'ac259bc3f0941d4c490ba420e31ff7ab443d9a3d5ef983d6d5f541da19858427'
DEV = [('linear',122001,6),('additive',122011,6),('triple',122021,3),('mixed',122031,6)]
CHECK = [('switch',1221011,5),('proxy',1221021,6),('teacher',1221031,8),('products',1221041,6)]
LIMIT = 1500


def cases(stage):
    for name, first, k in (DEV if stage=='dev' else CHECK):
        for seed in (first, first+1):
            yield name, seed, (k,), (256 if stage=='dev' else 512)
    if stage=='check':
        yield 'dag', 208610319, (7,81), 2000


def data(name, seed, d):
    fit = np.random.default_rng(15).permutation(np.arange(167,1000,dtype=np.int64))[128:]
    if name=='dag':
        with np.load(DAG, allow_pickle=False) as a:
            x = 2*a['X'].astype('f4')[fit]-1
            y = a['y'][fit]
        cols = np.random.default_rng(seed).permutation(d)
    else:
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1.,1.,size=(1000,d))[fit]
        eps = rng.standard_normal(len(x))
        u = x.T
        if name=='linear':
            score = u[:6].T @ [1.,-.9,.8,.7,-.5,.35]+.45*eps
        elif name=='additive':
            score = (np.sin(4*u[0])+np.cos(5*u[1])+np.tanh(3*u[2])+
                     2*(u[3]**2-1/3)+np.sin(7*u[4])+abs(u[5])*2-1+.3*eps)
        elif name=='triple':
            score = u[0]*u[1]*u[2]
        elif name=='mixed':
            score = u[0]-.7*u[1]+2*u[2]*u[3]+np.sin(4*u[4])+1.6*(u[5]**2-1/3)+.25*eps
        elif name=='switch':
            score = np.where(u[0]>0, u[1]-.7*u[2], u[3]+.7*u[4])+.2*eps
        elif name=='proxy':
            h = rng.standard_normal((len(x),6))
            x[:,:6] = 2*ndtr(h)-1
            for start in (6,12,18):
                x[:,start:start+6] = 2*ndtr(.85*h+np.sqrt(1-.85**2)*rng.standard_normal(h.shape))-1
            score = u[0]+u[1]-.75*u[2]+np.sin(3*u[3])+np.cos(4*u[4])+u[5]+.35*eps
        elif name=='teacher':
            w = rng.normal(size=(8,12))/np.sqrt(8)
            score = np.tanh(2*x[:,:8]@w) @ rng.normal(size=12)/np.sqrt(12)+.08*eps
        elif name=='products':
            score = u[0]*u[1] - u[2]*u[3] + u[4]*u[5]+.08*eps
        else:
            raise ValueError(name)
        y = score>0
        cols = np.random.default_rng([seed,179]).permutation(d)
    assert len(np.unique(y))==2 and x.shape==(705,d)
    return dict(x=np.ascontiguousarray(x[:,cols],dtype='f4'),y=(2*y.reshape(-1,1).astype('f4')-1),
                fit=fit,cols=cols)


def transform(spatial, arm):
    """Per-column fit over rows. Returns representation and replay parameters."""
    assert spatial.ndim==3 and spatial.shape[2]==8 and arm in ('base','center','balance')
    f = np.asarray(spatial,dtype='f8')
    eye = np.broadcast_to(np.eye(8),(f.shape[1],8,8)).copy()
    if arm=='base':
        return spatial, np.zeros_like(f[0]), eye
    mu = f.mean(0)
    a = (f-mu).transpose(1,0,2)
    m = eye
    if arm=='balance':
        cov = a.transpose(0,2,1)@a/len(f)
        val, vec = np.linalg.eigh(cov)
        ridge = .01*np.trace(cov,axis1=1,axis2=2)
        inv = 1/np.sqrt(np.maximum(val,0)+np.maximum(ridge[:,None],1e-12))
        m = (vec*inv[:,None,:]) @ vec.transpose(0,2,1)
    v = a@m
    total = np.square(f).sum((0,2))
    new = np.square(v).sum((1,2))
    scale = np.sqrt(np.divide(total,new,out=np.zeros_like(total),where=new>1e-12))
    m *= scale[:,None,None]
    out = np.ascontiguousarray((a@m).transpose(1,0,2),dtype='f4')
    assert np.isfinite(out).all()
    return out, mu, m


def build(d, init):
    torch.default_generator.manual_seed(init)
    return flow.ConditionalLabelEndpoint(d)


def schedule(d):
    return ref.schedule(705,d,3000,6000,256)


def design():
    assert ref.sha(DAG)==DAG_SHA
    assert (flow.X_STEPS,flow.WARMUP_STEPS,flow.ADMM_STEPS,flow.BATCH,flow.RHO,
            flow.PROX_INTERVAL,flow.PENALTIES['xor'])==(1500,3000,6000,256,.03,32,.021935347467660904)
    sources = [Path(__file__), PLAN, *(Path(v.__file__) for v in (flow,train,ref))]
    records, draws, init = {}, {}, {}
    for stage in ('dev','check'):
        for name,seed,ks,d in cases(stage):
            raw = data(name,seed,d)
            records[str(seed)] = dict(task=name,stage=stage,d=d,ks=list(ks),digest=ref.digest(raw))
            if str(d) not in draws:
                draws[str(d)] = ref.digest(schedule(d))
                init[str(d)] = ref.digest(build(d,int(stage=='check')).state_dict())
    return dict(sources={p.relative_to(ROOT).as_posix():ref.sha(p) for p in sources},cases=records,
                draws=draws,initial=init,seconds=LIMIT,dag=DAG_SHA,torch=str(torch.__version__),
                numpy=np.__version__,gpu=torch.cuda.get_device_name(),max_updates=403500)


def rank(scores, ks):
    assert np.isfinite(scores).all()
    ids=np.argsort(-scores,kind='stable')
    for k in ks:
        assert scores[ids[k-1]] > scores[ids[k]],'Top-K boundary tie'
    return ids[:max(ks)].tolist()


def choose(rows, arms, stage):
    result={}
    for arm in arms:
        changes=[]
        for name,first,k in (DEV if stage=='dev' else CHECK):
            r = [rows[str(i)][str(k)] for i in (first,first+1)]
            changes.append(Fraction(sum(v[arm]-v['base'] for v in r),2*k))
        up = sum(v>0 for v in changes)
        down = sum(v<0 for v in changes)
        avg = sum(changes)/len(changes)
        ok = avg>0 and up>=2 and (up>down if stage=='dev' else down==0)
        result[arm]=dict(delta=str(avg),by_family=list(map(str,changes)),passes=ok)
    eligible=[arm for arm in arms if result[arm]['passes']]
    winner=max(eligible,key=lambda arm:Fraction(result[arm]['delta']),default=None)
    return dict(summary=result,selected=winner)


def selftest():
    rng=np.random.default_rng(61)
    spatial=rng.normal(size=(64,16,8)).astype('f4')
    x=spatial.copy()
    x[:,0,:]=1
    for arm in ('center','balance'):
        a,mu,m=transform(spatial,arm)
        np.testing.assert_allclose(a.mean(0),0,atol=2e-6)
        np.testing.assert_allclose((a*a).sum((0,2)),(spatial**2).sum((0,2)),rtol=2e-6)
        np.testing.assert_allclose(a,np.einsum('ndk,dkj->ndj',spatial-mu,m),atol=1e-6)
        p=rng.permutation(16)
        np.testing.assert_allclose(a[:,p],transform(spatial[:,p],arm)[0],atol=1e-6)
        assert np.all(transform(x,arm)[0][:,0,:]==0)
    assert transform(spatial,'base')[0] is spatial
    assert rank(np.array([2.,4.,1.]),(2,))==[1,0]
    rows={str(s):{str(ks[0]):dict(base=0,center=1,balance=1)} for _,s,ks,d in cases('dev')}
    assert choose(rows,('center','balance'),'dev')['selected']=='center'
    print('Validated feature order, scale, replay, constant inputs and selection.',flush=True)

def run():
    cfg=ref.read(OUT/'design.json')
    assert cfg==design()
    lock=ref.sha(OUT/'design.json')
    with (OUT/'run.lock').open('x') as f:
        f.write(lock+'\n')
    start=time.monotonic()
    state=dict(status='running',design=lock,files={},shared={},picks={},steps=0,count=0)

    def tick(label):
        state.update(elapsed=round(time.monotonic()-start,3),current=label)
        ref.save(OUT/'state.json',state)
        print(label,state['elapsed'],flush=True)
        if state['elapsed']>LIMIT:
            raise TimeoutError(label)

    def record(name, **payload):
        with (OUT/name).open('xb') as f:
            np.savez(f, **payload)
        state['files'][name]=ref.sha(OUT/name)

    def paired(task,seed,ks,d,stage,arms,cpu):
        key=str(seed)
        a=data(task,seed,d)
        assert ref.digest(a)==cfg['cases'][key]['digest']
        assert ref.digest(cpu)==cfg['draws'][str(d)]
        mask=ref.mask(cpu['u'],3000,'fixed').cuda()
        draws={k:v.cuda() for k,v in cpu.items()}
        x,y=(torch.from_numpy(a[k]).cuda() for k in ('x','y'))
        original=flow.spatial_basis(x)
        basis=original.cpu().numpy()
        model=build(d,int(stage=='check'))
        assert ref.digest(model.state_dict())==cfg['initial'][str(d)]
        model.cuda()
        tick(key+'/pretrain')
        flow.pretrain_x(model,x)
        assert model.gate.eq(1).all()
        state['shared'][key]=ref.digest(model.state_dict())
        state['steps']+=1500
        state['picks'][key]={}
        for arm in arms:
            tag=key+'_'+arm
            values,mu,m=transform(basis,arm)
            space=original if arm=='base' else torch.from_numpy(values).cuda()
            assert space.is_contiguous()
            def snapshot(point, net):
                if point=='final':
                    gate=net.gate.detach().cpu().numpy()
                    norm=net.column_norm().detach().cpu().numpy()
                    picks=rank(abs(gate)*norm,ks)
                    record(tag+'.npz',gate=gate,norm=norm,mu=mu,m=m)
                    state['picks'][key][arm]=picks
            net=train.fit(model,space,y,draws,mask,'fixed',snapshot)
            assert state['shared'][key]==ref.digest(model.state_dict())
            weights={name:t.cpu() for name,t in net.state_dict().items()}
            assert all(torch.isfinite(w).all() for w in weights.values())
            with (OUT/(tag+'.pt')).open('xb') as f:
                torch.save(weights,f)
            state['files'][tag+'.pt']=ref.sha(OUT/(tag+'.pt'))
            state['steps']+=9000
            state['count']+=1
            del net,weights
            tick(tag+'/locked')

    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            arms=['base','center','balance']
            for stage in ('dev','check'):
                current=list(cases(stage))
                last=None
                for task,seed,ks,d in current:
                    if d!=last:
                        cpu=schedule(d)
                        last=d
                    paired(task,seed,ks,d,stage,arms,cpu)
                path=OUT/(stage+'_locked.json')
                locked={str(s):state['picks'][str(s)] for _,s,_,_ in current}
                ref.save(path,locked)
                state['files'][path.name]=ref.sha(path)
                scores={}
                for task,seed,ks,d in current:
                    key=str(seed)
                    cols=data(task,seed,d)['cols']
                    scores[key]={str(k):{arm:int((cols[locked[key][arm][:k]]<k).sum())
                                        for arm in arms} for k in ks}
                state[stage]=dict(scores=scores,**choose(scores,arms[1:],stage))
                tick(stage+'/scored')
                if stage=='dev':
                    selected=state[stage]['selected']
                    if selected is None:
                        break
                    arms=['base',selected]
        assert state['steps']==(403500 if state['dev']['selected'] else 228000)
        assert state['count']==(42 if state['dev']['selected'] else 24)
        assert all(ref.sha(OUT/n)==v for n,v in state['files'].items())
        assert design()==cfg and ref.sha(OUT/'design.json')==lock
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
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['freeze','run'])
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.action=='freeze':
        selftest()
        cfg=design()
        OUT.mkdir()
        ref.save(OUT/'design.json',cfg)
        print(ref.sha(OUT/'design.json'),flush=True)
    else:
        run()
