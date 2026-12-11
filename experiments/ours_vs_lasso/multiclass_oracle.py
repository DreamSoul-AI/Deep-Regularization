"""Matched original-column reference and direct inference from a validation-selected Flow endpoint."""
import argparse
import copy

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.preprocessing import StandardScaler

import multiclass_checkpoints as cp
from multiclass_p0 import mc
from multiclass_p0_eye import direct_logits

OUT = cp.OUT.parent/'oracle'
DATASETS = ('eye','gesture','helena','jannis')


def large_val_probe(matrices, labels, codes):
    """Same four CPU random draws as probes(), retaining only a single validation basis per row."""
    generator=torch.Generator().manual_seed(413)
    n=len(labels['val'])
    train_rows=len(labels['train'])
    torch.randperm(train_rows,generator=generator)
    # Advance past the train probe using exactly the draws made by probes().
    train_draws=4*min(train_rows,n)
    torch.rand((train_draws,1),generator=generator)
    torch.randn((train_draws,codes.shape[1]),generator=generator)
    times=torch.rand((4*n,1),generator=generator)
    eps=torch.randn((4*n,codes.shape[1]),generator=generator)
    val_y=torch.as_tensor(labels['val'],device='cuda',dtype=torch.long).repeat(4)
    t=times.cuda()
    noisy=torch.lerp(eps.cuda(),codes[val_y],t)
    x=matrices['val']
    space=torch.empty((len(x),x.shape[1],8),device='cuda')
    for start in range(0,len(x),4096):
        segment=slice(start,start+4096)
        space[segment]=cp.mf.flow.spatial_basis(x[segment].cuda())
    return space,val_y,t,noisy


@torch.no_grad()
def validation_loss(model, val, codes, objective):
    space,labels,times,noisy=val
    total=0.
    for start in range(0,len(labels),512):
        batch=slice(start,start+512)
        if len(space)==len(labels):
            spatial=space[batch]
        else:
            ids=torch.arange(start,min(start+512,len(labels)),device=space.device)%len(space)
            spatial=space[ids]
        t=times[batch]
        basis=cp.mf.flow.basis32(spatial,t)
        if objective=='direct_ce':
            loss=torch.nn.functional.cross_entropy(direct_logits(model,basis,t,codes),labels[batch],reduction='sum')
        else:
            error=model.predict_from_basis(basis,noisy[batch],t)-codes[labels[batch]]
            loss=error.square().mean(1).sum()
        total+=float(loss)
    return total/len(labels)


def direct_loss(model,basis,t,clean,codes):
    logits=direct_logits(model,basis,t,codes)
    return torch.nn.functional.cross_entropy(logits,(clean @ codes.T).argmax(1))


def fit_selector(ds, case, seed, *, objective='denoise', on_checkpoint=None):
    old,_,y,_,_,i,matrices = case
    train=matrices['train'].cuda()
    codes=cp.mf.simplex(old['classes']).cuda()
    encoded=codes[torch.as_tensor(y['train'],device='cuda',dtype=torch.long)]
    torch.default_generator.manual_seed(seed)
    model=cp.mf.VectorEndpoint(train.shape[1],codes.shape[1]).cuda()
    cp.mf.pretrain(model,train,256,1500)
    if ds in ('covtype','aloi'):
        space=train.new_empty((len(train),train.shape[1],8))
        for start in range(0,len(train),4096):
            subset=slice(start,start+4096)
            space[subset]=cp.mf.flow.spatial_basis(train[subset])
        val=large_val_probe(matrices,y,codes)
    else:
        val=cp.probes(matrices,y,codes)['val']
        space=cp.mf.flow.spatial_basis(train)
    if objective not in ('denoise','direct_ce'):
        raise ValueError(objective)
    loss_fn=None if objective=='denoise' else lambda m,b,t,y:direct_loss(m,b,t,y,codes)
    gen=torch.Generator().manual_seed(19)
    masks=(torch.rand((3000,train.shape[1]),generator=gen)>.5).to(train).div_(.5+1e-8)
    opt=cp.optimizer(model)
    rng=torch.Generator().manual_seed(17)
    rows=[]
    best_weights=None
    best_loss=float('inf')

    @torch.no_grad()
    def record(step):
        nonlocal best_weights,best_loss
        entry=(step,validation_loss(model,val,codes,objective),model.gate.detach().cpu().numpy().copy(),
               model.column_norm().cpu().numpy().copy())
        rows.append(entry)
        if on_checkpoint is not None:
            on_checkpoint(model,step,codes)
        if entry[1]<best_loss:
            best_loss=entry[1]
            best_weights=copy.deepcopy(model.state_dict())

    record(0)
    cp.mf.segment(model,space,encoded,opt,rng,3000,256,masks=masks,graph=True,observe=record,objective=loss_fn)
    cp.mf.segment(model,space,encoded,opt,rng,6000,256,penalty=cp.BASE*cp.GRID[i][-1],graph=True,
                  observe=lambda s:record(3000+s),objective=loss_fn)
    trace=cp.score_columns(rows,old['k'])
    assert np.array_equal(trace['step'],np.arange(0,9001,250))
    if ds=='gesture' and seed==0 and objective=='denoise':
        with np.load(cp.OUT/ds/'standard'/'drop_off_admm_on'/'trace.npz') as ref:
            np.testing.assert_array_equal(trace['selected'],ref['selected'])
            np.testing.assert_allclose(trace['val_loss'],ref['val_loss'],rtol=1e-6)
    best=int(np.argmin(trace['val_loss']))
    model.load_state_dict(best_weights)
    np.testing.assert_array_equal((model.gate.abs()*model.column_norm()).detach().cpu().numpy(),
                                  trace['scores'][best])
    return model.eval(),codes,trace,best


@torch.inference_mode()
def direct_predictions(model, features, codes):
    """Single endpoint at t=0 with 8 fixed antithetic noise pairs, decoded against the class vertices."""
    noise=torch.randn((8,codes.shape[1]),generator=torch.Generator().manual_seed(821)).cuda()
    noise=torch.cat((noise,-noise))
    result=[]
    for batch in features.split(256):
        x=batch.cuda()
        t=x.new_zeros(len(x),1)
        basis=cp.mf.flow.basis32(cp.mf.flow.spatial_basis(x),t)
        endpoint=torch.zeros((len(x),codes.shape[1]),device=x.device)
        for eps in noise:
            endpoint.add_(model.predict_from_basis(basis,eps.expand(len(x),-1),t))
        assert torch.isfinite(endpoint).all()
        result.append((endpoint @ codes.T).argmax(1).cpu().numpy())
    return np.concatenate(result)


def comparison(pred,ref,y):
    a,b=pred==y,ref==y
    gain,loss=int((a & ~b).sum()),int((~a & b).sum())
    return dict(only_flow_correct=gain,only_oracle_correct=loss,
                paired_p=float(binomtest(gain,gain+loss).pvalue) if gain+loss else 1.)


def run(ds,modules,seed):
    case=cp.prepare(ds,True,modules)
    old,x,y,info,norm,i,matrices=case
    k=old['k']
    folder=OUT/ds/f'seed-{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    model,codes,trace,j=fit_selector(ds,case,seed)
    cols=np.sort(trace['selected'][j])
    mc.save(folder/'trace.npz',**trace)
    selection=dict(dataset=ds,selector_seed=seed,mlp_seed=mc.SEED,mlp_config=i,train_hash=old['train'],
                   C=cp.BASE*cp.GRID[i][-1],k=k,columns=cols.tolist(),best_step=int(trace['step'][j]),
                   best_mse=float(trace['val_loss'][j]))
    cp.write_json(folder/'selection.json',selection)
    ref_path=OUT/ds/'oracle-predictions.npz'
    if ref_path.exists():
        with np.load(ref_path) as f:
            assert str(f['train_hash'])==old['train'] and int(f['mlp_config'])==i
            oracle,oracle_val=f['test'],f['val']
    else:
        oracle,oracle_val,_=cp.test_columns(np.arange(k),case,modules)
        mc.save(ref_path,test=oracle,val=oracle_val,train_hash=old['train'],mlp_config=i)
    if np.array_equal(cols,np.arange(k)):
        flow,flow_val=oracle.copy(),oracle_val.copy()
    else:
        flow,flow_val,_=cp.test_columns(cols,case,modules)
    if ds in ('eye','gesture'):
        prior=cp.OUT/ds/('standard' if ds=='gesture' else 'original')/'drop_off_admm_on'/'canonical.npz'
        with np.load(prior) as f:
            np.testing.assert_array_equal(oracle,f['original_columns_test'])
            if np.array_equal(cols,f['minimum_cols']):
                np.testing.assert_array_equal(flow,f['minimum_test'])
    # Apply exactly the same train-fitted preprocessing to the validation and test covariates.
    data=mc.preprocess(modules[0],x,y,info,norm,np.arange(2*k))
    scaler=StandardScaler().fit(data['train'].numpy())
    for part in ('train','val'):
        assert np.array_equal(scaler.transform(data[part].numpy()),matrices[part].numpy())
    e2e={}
    for part in ('val','test'):
        features=torch.from_numpy(scaler.transform(data[part].numpy()))
        e2e[part]=direct_predictions(model,features,codes)
    mc.save(folder/'predictions.npz',flow=flow,flow_val=flow_val,direct=e2e['test'],direct_val=e2e['val'])
    yt=y['test']
    summary=dict(**selection,n=len(yt),n_noise=int((cols>=k).sum()),flow=float(np.mean(flow==yt)),
                 oracle=float(np.mean(oracle==yt)),direct=float(np.mean(e2e['test']==yt)),
                 direct_val=float(np.mean(e2e['val']==y['val'])),**comparison(flow,oracle,yt))
    cp.write_json(folder/'result.json',summary)
    print(ds,seed,'step',summary['best_step'],'noise',summary['n_noise'],
          'flow/oracle/direct',summary['flow'],summary['oracle'],summary['direct'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('datasets',nargs='+',choices=mc.NAMES)
    parser.add_argument('--seed',type=int,default=0)
    args=parser.parse_args()
    torch.set_num_threads(1)
    modules=mc.upstream(mc.REPO,mc.DATA)
    for name in args.datasets:
        with torch.cuda.stream(torch.cuda.Stream()):
            run(name,modules,args.seed)
        torch.cuda.empty_cache()
