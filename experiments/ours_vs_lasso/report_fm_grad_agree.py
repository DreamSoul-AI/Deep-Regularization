"""Offline integrity checks and paired Top-K report for the single gradient pilot."""
import csv
from fractions import Fraction
import hashlib
import io
import json

import numpy as np
import torch

from . import fm_grad_agree as run

P=run.OUT
LOCK='77e39b12a17721ebb86ec94c588ac01a5035fc89341ba82edb3865b0eb1ee8fa'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((P/name).read_bytes())


def probe(tag,x):
    """Rebuild the two whitened blocks by eigendecomposition, independent of inverse code."""
    with np.load(P/(tag+'_probe.npz'),allow_pickle=False) as f:
        z,grad,q,g=f['space'],f['grad'].astype('f8'),f['scores'],f['gate']
    assert grad.shape==(len(x),128) and z.shape==(*x.shape,8)
    assert np.isfinite(grad).all()
    knots=np.array([-2.5,-1.5,-.65,0,.65,1.5,2.5],dtype='f4')
    np.testing.assert_allclose(z[:,:,:7],np.exp(-np.square(x[:,:,None]-knots)/.65),atol=1e-6)
    np.testing.assert_array_equal(z[:,:,7],x)
    v=z.transpose(1,0,2).astype('f8')
    v-=v.mean(1,keepdims=True)
    vals,vec=np.linalg.eigh(v.transpose(0,2,1)@v/len(x))
    w=(v@vec)/np.sqrt(vals+.01*vals.sum(1)[:,None])[:,None,:]
    halves=[]
    for side in (0,1):
        part=grad[side::2]
        halves.append(w[:,side::2].transpose(0,2,1)@(part-part.mean(0))/len(part))
    signal=(halves[0]*halves[1]).sum((1,2))
    np.testing.assert_allclose(signal,q,rtol=1e-8,atol=1e-13)
    delta=signal-np.median(signal)
    std=delta/max(1e-10,np.median(abs(delta))*1.4826)
    expected=np.minimum(3.,np.maximum(1.,(std-3.)*2/3+1)).astype('f4')
    np.testing.assert_array_equal(expected,g)
    return signal,g


def weight(tag,k):
    net=torch.load(P/(tag+'.pt'),weights_only=True,map_location='cpu')
    assert all(torch.isfinite(t).all() for t in net.values())
    gate=net['gate'].numpy()
    w=net['endpoint.0.weight'].numpy().astype('f8')
    d=len(gate)
    assert w.shape==(128,32*d+17)
    norm=np.linalg.norm(w[:,:d*32].reshape(128,d,32),axis=(0,2))
    with np.load(P/(tag+'.npz'),allow_pickle=False) as z:
        np.testing.assert_allclose(norm,z['norm'],rtol=1e-5,atol=1e-8)
        np.testing.assert_array_equal(gate,z['gate'])
    return abs(gate)*norm


def table(name,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    path=P/name
    if not path.exists():
        with path.open('xb') as f:
            f.write(buf.getvalue().encode('utf8'))
    assert path.read_bytes()==buf.getvalue().encode('utf8')
    print(name,sha(path))


def audit():
    state,cfg,locked=read('state.json'),read('design.json'),read('locked.json')
    assert state['status']=='done' and state['count']==32 and state['steps']==312000
    assert state['elapsed']<=1200 and len(state['files'])==81
    assert LOCK==sha(P/'design.json')==state['design']==(P/'run.lock').read_text().strip()
    assert set(cfg['inputs'])==set(state['shared'])==set(locked) and len(locked)==16
    for root,files in [(run.ROOT,cfg['sources']),(P,state['files'])]:
        for f,h in files.items():
            assert sha(root/f)==h,f
    rows=[]
    by_task={}
    for tag,c in cfg['inputs'].items():
        task,d,k=c['task'],c['d'],c['k']
        a=run.bench.data(task,int(tag),d)
        assert run.ref.digest(a)==c['digest']
        assert np.array_equal(np.sort(a['cols']),np.arange(d))
        assert len(set(a['fit']))==705 and min(a['fit'])>=167
        direct,g=probe(tag,a['x'])
        row=dict(group=c['group'],task=task,d=d,seed=tag,init=c['init'],k=k,
                 raised=int((g>1).sum()),raised_true=int(((a['cols']<k)&(g>1)).sum()))
        for arm in ('base','agree','probe'):
            scores=direct if arm=='probe' else weight(tag+'_'+arm,k)
            assert len(scores)==d
            idx=np.argsort(-scores,kind='stable')
            assert scores[idx[k-1]]>scores[idx[k]]
            assert set(idx[:k])==set(locked[tag][arm])==set(state['picks'][tag][arm])
            positions=a['cols'][idx]
            ranks=np.argsort(positions)[:k]+1
            row[arm]=int((ranks<=k).sum())
            assert state['scores'][tag][arm]==row[arm]
            row[arm+'_ranks']=' '.join(map(str,ranks))
            row[arm+'_cols']=' '.join(map(str,positions[:k]))
        rows.append(row)
        by_task.setdefault(task,[]).append(row)
    assert len(by_task)==8
    summary=[]
    effects=[]
    for task,pair in by_task.items():
        assert len(pair)==2
        total=sum(r['k'] for r in pair)
        line=dict(group=pair[0]['group'],task=task,total=total)
        for arm in ('base','agree','probe'):
            line[arm]=sum(r[arm] for r in pair)
        diff=Fraction(line['agree']-line['base'], total)
        assert diff==Fraction(state['delta'][task])
        effects.append(diff)
        line['change_pp']=round(float(diff*100),3)
        line['per_seed']=' '.join(str(r['agree']-r['base']) for r in pair)
        summary.append(line)
    ok=(sum(effects[:4])>0 and sum(effects[4:])>0 and min(effects)>=0 and sum(d>0 for d in effects)>=3)
    assert state['advance']==ok
    for r in summary:
        print(*r.values())
    for group in [summary[:4],summary[4:],summary]:
        print('mean %:',[round(100*np.mean([r[h]/r['total'] for r in group]),4)
                         for h in ('base','agree','probe')])
    print('advance',ok,'paired wins, ties, losses',
          [sum(np.sign(r['agree']-r['base'])==v for r in rows) for v in [1,0,-1]])
    table('paired.csv',rows)
    table('summary.csv',summary)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Checks required')
    torch.set_num_threads(1)
    audit()
