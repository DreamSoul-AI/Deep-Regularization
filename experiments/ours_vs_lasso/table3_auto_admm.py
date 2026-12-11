"""Auto ADMM transfer to the seven fixed-MLP multiclass pairs, 50% Gaussian columns."""
import argparse
import copy
import hashlib
import json

import numpy as np
import torch

import multiclass_oracle as oracle
from multiclass_oracle import cp, mc
from multiclass_mlp_search import predict, validation_fit

OUT=cp.OUT.parent/'auto-admm'
DATASETS=('eye','gesture','helena','jannis','otto','aloi','covtype')
GRID=(1,8,32,128)
PROTOCOL=dict(source='f0f4db575b922a1297301bc160eaaa5e69d5bd5d',
              datasets=list(DATASETS),case='random_feats-50',grid=list(GRID),anchor='rho * median(A*abs(g)) / 128',
              refinement='two logarithmic thirds of an adjacent full-to-empty support gap if no partial',
              seed=0,mlp_seed=1,steps=[1500,3000,6000],preprocessing='internal_train_standard',
              calibration='all original validation rows; four seeded t/noise probes, t<=0.5; hard Z support',
              author_choice='lowest masked endpoint MSE among partial supports; else nonempty',
              benchmark_choice='highest fixed-MLP validation correct count; ties keep first',
              options='incumbent; each C at earliest validation MSE minimum; calibration-selected terminal',
              calibration_checkpoint=9000,checkpoint_grid=list(range(0,9001,250)))


def write(path,obj):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')
    tmp.replace(path)


def partial_candidates(trials,d):
    partial=[t for t in trials if 0<t['active']<d]
    return partial or [t for t in trials if t['active']>0]


def refine(trials,d):
    if any(0<t['active']<d for t in trials):
        return []
    for a,b in zip(trials,trials[1:]):
        if (a['active'],b['active'])==(d,0):
            return list(np.geomspace(a['C'],b['C'],4)[1:3])
    return []


def topk(scores,k):
    return np.sort(torch.topk(torch.from_numpy(scores),k).indices.numpy()).tolist()


@torch.no_grad()
def early_masked_loss(model,val,codes,z):
    space,labels,times,noisy=val
    ids=torch.where(times.flatten()<=.5)[0]
    mask=(z!=0)[:,None]
    total=0.
    for idx in ids.split(512):
        t=times[idx]
        basis=cp.mf.flow.basis32(space[idx%len(space)],t)
        output=model.predict_from_basis(basis*mask,noisy[idx],t)
        total+=float((output-codes[labels[idx]]).square().mean(1).sum())
    return total/len(ids)


def selectors(ds,case,folder,*,replay_incumbent=False):
    old,_,y,_,_,_,matrices=case
    k=old['k']
    train=matrices['train'].cuda()
    codes=cp.mf.simplex(old['classes']).cuda()
    encoded=codes[torch.as_tensor(y['train'],device='cuda',dtype=torch.long)]
    torch.default_generator.manual_seed(0)
    warm=cp.mf.VectorEndpoint(2*k,codes.shape[1]).cuda()
    cp.mf.pretrain(warm,train,256,1500)
    space=train.new_empty((*train.shape,8))
    for start in range(0,len(train),4096):
        idx=slice(start,start+4096)
        space[idx]=cp.mf.flow.spatial_basis(train[idx])
    val=oracle.large_val_probe(matrices,y,codes)
    masks=(torch.rand(3000,2*k,generator=torch.Generator().manual_seed(19))>.5).to(train).div_(.5+1e-8)
    opt=cp.optimizer(warm)
    rng=torch.Generator().manual_seed(17)
    cp.mf.segment(warm,space,encoded,opt,rng,3000,256,masks=masks,graph=True)
    state=copy.deepcopy(opt.state_dict())
    rng_state=rng.get_state()
    with np.load(oracle.OUT/ds/'seed-0/trace.npz') as ref:
        frozen=ref['step']<=3000
        warm_scores=ref['scores'][frozen]
        warm_loss=ref['val_loss'][frozen]
        np.testing.assert_array_equal(warm_scores[-1],(warm.column_norm()*warm.gate.abs()).detach().cpu().numpy())
        np.testing.assert_allclose(oracle.validation_loss(warm,val,codes,'denoise'),warm_loss[-1],rtol=1e-6)
    median=float(np.median(warm_scores[-1]))
    anchor=cp.mf.flow.RHO*median/max(GRID)
    assert anchor>0
    def trial(number,c):
        path=folder/f'trial-{number}.npz'
        if not path.exists():
            model=copy.deepcopy(warm)
            optimizer=cp.optimizer(model)
            optimizer.load_state_dict(copy.deepcopy(state))
            generator=torch.Generator().set_state(rng_state)
            scores=list(warm_scores)
            losses=list(warm_loss)
            @torch.no_grad()
            def observe(step):
                scores.append((model.gate.abs()*model.column_norm()).cpu().numpy().copy())
                losses.append(oracle.validation_loss(model,val,codes,'denoise'))
            z,_,_=cp.mf.segment(model,space,encoded,optimizer,generator,6000,256,penalty=c,graph=True,observe=observe)
            masked=early_masked_loss(model,val,codes,z)
            mc.save(path,scores=np.asarray(scores),loss=np.asarray(losses),z=z.detach().cpu().numpy(),
                    C=c,masked=masked,train_hash=old['train'])
        with np.load(path) as a:
            assert float(a['C'])==c and str(a['train_hash'])==old['train']
            scores,loss=a['scores'],a['loss']
            assert scores.shape==(37,2*k) and loss.shape==(37,)
            assert all(np.isfinite(a[v]).all() for v in ('scores','loss','z','masked'))
            j=int(np.argmin(loss))
            row=dict(trial=number,C=c,active=int(np.count_nonzero(a['z'])),masked=float(a['masked']),
                     step=250*j,columns=topk(scores[j],k),terminal=topk(scores[-1],k))
        print(ds,'trial',number,'C',round(c,7),'active',row['active'],'step',row['step'],flush=True)
        return row
    if replay_incumbent:
        baseline=mc.read(oracle.OUT/ds/'seed-0/selection.json')
        reproduced=trial('control',baseline['C'])
        with np.load(folder/'trial-control.npz') as new,np.load(oracle.OUT/ds/'seed-0/trace.npz') as ref:
            np.testing.assert_array_equal(new['scores'],ref['scores'])
            np.testing.assert_allclose(new['loss'],ref['val_loss'],rtol=1e-6)
        assert reproduced['columns']==baseline['columns'] and reproduced['step']==baseline['best_step']
        print(ds,'original C reproduced all 37 score vectors and the original selection',flush=True)
        return
    rows=[trial(i,c*anchor) for i,c in enumerate(GRID)]
    for c in refine(rows,2*k):
        rows.append(trial(len(rows),float(c)))
    return median,anchor,rows


def mlp_inputs(case,modules,cols,parts):
    old,x,y,info,norm,i,_=case
    subset={p:x[p][:,cols] for p in parts}
    labels={p:y[p] for p in parts}
    loader=modules[0]['TabularDataset'](subset,None,labels,dict(info,n_num_features=len(cols)),
                                        norm,'indices',0,None)
    return {p:v.contiguous().float() for p,v in loader.preprocess_data()[0].items()}


def search(ds,modules):
    folder=OUT/ds
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'lock.json').exists():
        return
    case=cp.prepare(ds,True,modules)
    old,_,y,_,_,i,_=case
    k=old['k']
    parent=oracle.OUT/ds/'seed-0'
    inc=mc.read(parent/'selection.json')
    assert (inc['train_hash'],inc['mlp_config'],inc['k'],inc['selector_seed'],inc['mlp_seed'])==(old['train'],i,k,0,1)
    median,anchor,rows=selectors(ds,case,folder)
    eligible=partial_candidates(rows,2*k)
    native=min(eligible,key=lambda r:r['masked']) if eligible else None
    options=[dict(name='incumbent',C=inc['C'],step=inc['best_step'],columns=inc['columns'])]
    for row in rows:
        options.append(dict(name=f"trial-{row['trial']}",C=row['C'],step=row['step'],columns=row['columns']))
    if native is not None:
        options.append(dict(name='auto-terminal',C=native['C'],step=9000,columns=native['terminal']))
    with np.load(parent/'predictions.npz') as prev:
        incumbent_val=prev['flow_val']
    cache={tuple(inc['columns']):incumbent_val}
    valpred={}
    for option in options:
        cols=tuple(option['columns'])
        if cols not in cache:
            feats=mlp_inputs(case,modules,list(cols),('train','val'))
            metrics,vpred,_=validation_fit(feats,{p:y[p] for p in feats},modules,old['classes'],i)
            assert metrics['val_acc']==np.mean(vpred==y['val'])
            cache[cols]=vpred
        valpred[option['name']]=cache[cols]
        option['val_correct']=int(np.sum(cache[cols]==y['val']))
    winner=max(options,key=lambda r:r['val_correct'])
    mc.save(folder/'validation.npz',**valpred)
    write(folder/'lock.json',dict(dataset=ds,train_hash=old['train'],k=k,mlp_config=i,mlp_seed=1,
          selector_seed=0,anchor=anchor,warm_median=median,trials=rows,n_val=len(y['val']),options=options,
          native_trial=native['trial'] if native else None,winner=winner['name']))
    print(ds,'locked',winner['name'],winner['val_correct'],'/',len(y['val']),flush=True)


def score(ds,modules):
    folder=OUT/ds
    lock=mc.read(folder/'lock.json')
    if (folder/'result.json').exists():
        return
    case=cp.prepare(ds,True,modules)
    old,_,y,_,_,i,_=case
    assert (old['train'],old['k'],i)==(lock['train_hash'],lock['k'],lock['mlp_config'])
    opts={o['name']:o for o in lock['options']}
    with np.load(oracle.OUT/ds/'seed-0/predictions.npz') as f:
        baseline=f['flow']
    cache={tuple(opts['incumbent']['columns']):baseline}
    outputs={'baseline':baseline}
    for method,name in [('winner',lock['winner']),('native','auto-terminal')]:
        if name not in opts:
            continue
        opt=opts[name]
        key=tuple(opt['columns'])
        if key not in cache:
            features=mlp_inputs(case,modules,list(key),('train','val','test'))
            _,v,weights=validation_fit(features,y,modules,old['classes'],i)
            with np.load(folder/'validation.npz') as f:
                np.testing.assert_array_equal(v,f[name])
            cache[key]=predict(weights,features['test'],modules,old['classes'],i)
        outputs[method]=cache[key]
    mc.save(folder/'test.npz',**outputs)
    results={k:float(np.mean(pred==y['test'])) for k,pred in outputs.items()}
    write(folder/'result.json',dict(n=len(y['test']),lock_sha256=hashlib.sha256((folder/'lock.json').read_bytes()).hexdigest(),
          **results))
    print(ds,results,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('search','score','replay-incumbent'))
    parser.add_argument('datasets',nargs='+',choices=DATASETS)
    args=parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=OUT/'protocol.json'
    if protocol.exists():
        assert mc.read(protocol)==PROTOCOL
    else:
        write(protocol,PROTOCOL)
    if args.stage=='score':
        assert all((OUT/d/'lock.json').is_file() for d in DATASETS)
    modules=mc.upstream(mc.REPO,mc.DATA)
    for ds in args.datasets:
        with torch.cuda.stream(torch.cuda.Stream()):
            if args.stage=='replay-incumbent':
                folder=OUT/ds
                folder.mkdir(exist_ok=True)
                selectors(ds,cp.prepare(ds,True,modules),folder,replay_incumbent=True)
            else:
                (search if args.stage=='search' else score)(ds,modules)
        torch.cuda.empty_cache()
