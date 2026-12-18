"""Verify the cross-task mlp_50 study without executing training."""
import csv
import hashlib
import io
import json
from fractions import Fraction

import numpy as np
import torch

from . import fm_basis_balance as run

P = run.OUT
LOCK = '11289404cbf450b22e1101f66376c4309c3028076b42d7fc922215a9fd9b5884'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((P/name).read_bytes())


def verify_endpoint(tag, d, arm, x):
    net = torch.load(P/(tag+'.pt'),weights_only=True,map_location='cpu')
    assert all(torch.isfinite(t).all() for t in net.values())
    gate = net['gate'].numpy()
    weight = net['endpoint.0.weight'].double().numpy()
    assert weight.shape == (128,32*d+17) and gate.shape == (d,)
    norm = np.linalg.norm(weight[:,:32*d].reshape(128,d,32),axis=(0,2))
    with np.load(P/(tag+'.npz'),allow_pickle=False) as a:
        np.testing.assert_array_equal(a['gate'],gate)
        np.testing.assert_allclose(a['norm'],norm,rtol=1e-5,atol=1e-8)
        mu,mat = a['mu'], a['m']
        indices = np.arange(d)
        # The original columns are transformed separately. No cross-feature matrix.
        assert mu.shape == (d,8) and mat.shape==(d,8,8)
        assert np.isfinite(mu).all() and np.isfinite(mat).all()
        if arm=='base':
            assert not mu.any() and np.array_equal(mat,np.broadcast_to(np.eye(8),mat.shape))
        else:
            # Recreate the float32 CUDA spatial responses on CPU for a scale check.
            for offset in range(0,d,64):
                where=indices[offset:offset+64]
                vals=x[:,where]
                knots=np.array([-2.5,-1.5,-.65,0,.65,1.5,2.5],dtype=np.float32)
                a8=np.concatenate((np.exp(-np.square(vals[:,:,None]-knots)/.65),vals[:,:,None]),axis=2)
                f=a8.astype('f8').transpose(1,0,2)
                np.testing.assert_allclose(f.mean(1),mu[where],atol=1e-6)
                b=(f-mu[where,None,:])@mat[where]
                np.testing.assert_allclose((f*f).sum((1,2)),(b*b).sum((1,2)),rtol=1e-5)
                if arm=='center':
                    np.testing.assert_allclose(mat[where],mat[where,0,0][:,None,None]*np.eye(8))
                else:
                    c=f-f.mean(1,keepdims=True)
                    cov=c.transpose(0,2,1)@c/len(x)
                    ridge=.01*np.trace(cov,axis1=1,axis2=2)
                    v=mat[where]@(cov+ridge[:,None,None]*np.eye(8))@mat[where]
                    v/=np.trace(v,axis1=1,axis2=2)[:,None,None]/8
                    np.testing.assert_allclose(v,np.broadcast_to(np.eye(8),v.shape),atol=1e-5)
    return norm*abs(gate)


def audit():
    cfg, state=read('design.json'),read('state.json')
    assert state['status']=='done' and 0 < state['elapsed']<=1500
    assert (P/'run.lock').read_text().strip()==LOCK==state['design']==sha(P/'design.json')
    for root, hashes in [(run.ROOT,cfg['sources']),(P,state['files'])]:
        for filename,h in hashes.items():
            assert sha(root/filename)==h
    chosen=state['dev']['selected']
    stages=['dev','check'] if chosen else ['dev']
    assert state['count']==(42 if chosen else 24)
    assert len(state['files'])==2*state['count']+len(stages)
    assert 9000*state['count']+1500*len(state['shared'])==state['steps']
    rows=[]
    for stage in stages:
        locked=read(stage+'_locked.json')
        arms=['base','center','balance'] if stage=='dev' else ['base',chosen]
        assert set(locked)=={s for s,cfgcase in cfg['cases'].items() if cfgcase['stage']==stage}
        for tag in locked:
            case=cfg['cases'][tag]
            d,task=case['d'],case['task']
            a=run.data(task,int(tag),d)
            assert run.ref.digest(a)==case['digest']
            assert np.array_equal(np.sort(a['cols']),np.arange(d))
            assert (a['fit']>=167).all() and len(set(a['fit']))==705
            assert set(locked[tag])==set(arms)
            scores={arm:verify_endpoint(tag+'_'+arm,d,arm,a['x']) for arm in arms}
            for k in case['ks']:
                row=dict(stage=stage,task=task,d=d,seed=tag,k=k)
                for arm,score in scores.items():
                    rank=np.argsort(-score,kind='stable')
                    assert score[rank[k-1]]>score[rank[k]]
                    selected=set(rank[:k])
                    assert selected==set(locked[tag][arm][:k])==set(state['picks'][tag][arm][:k])
                    mapped=a['cols'][rank]
                    ranks=np.argsort(mapped)[:k]+1
                    hits=int(np.sum(ranks<=k))
                    assert hits==state[stage]['scores'][tag][str(k)][arm]
                    row[arm]=hits
                    row[arm+'_ranks']=' '.join(map(str,ranks))
                    row[arm+'_cols']=' '.join(map(str,mapped[:k]))
                rows.append(row)
        summary=state[stage]['summary']
        qualifying={}
        for arm in arms[1:]:
            families={}
            for row in rows:
                if row['stage']!=stage or row['task']=='dag':
                    continue
                families.setdefault(row['task'],[]).append(Fraction(row[arm]-row['base'],row['k']))
            assert len(families)==4 and all(len(v)==2 for v in families.values())
            delta=[sum(p)/2 for p in families.values()]
            mean=sum(delta)/4
            up,down=sum(v>0 for v in delta),sum(v<0 for v in delta)
            ok=mean>0 and up>=2 and (down<up if stage=='dev' else down==0)
            assert summary[arm]==dict(delta=str(mean),by_family=list(map(str,delta)),passes=ok)
            if ok:
                qualifying[arm]=mean
        assert max(qualifying,key=qualifying.get,default=None)==state[stage]['selected']
    return rows


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Checks required')
    torch.set_num_threads(1)
    rows=audit()
    buf=io.StringIO(newline='')
    writer=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    target=P/'paired.csv'
    csvdata=buf.getvalue().encode('utf-8')
    if not target.exists():
        with target.open('xb') as f:
            f.write(csvdata)
    assert target.read_bytes()==csvdata
    for r in rows:
        print(*(r.get(k,'-') for k in ('stage','task','seed','k','base','center','balance')))
    print('Verified',read('state.json')['count'],'models and paired table',sha(target))
