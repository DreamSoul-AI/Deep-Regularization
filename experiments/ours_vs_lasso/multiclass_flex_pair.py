"""Local multiclass extension of the numerical LassoFlexNet, evaluated as a fixed-k selector."""
import argparse
import copy
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import multiclass_oracle as oracle
from multiclass_oracle import cp, mc

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.lassoflexnet import FlexConfig, LassoFlexNet, PiecewiseLinearEncoding, soft_threshold

OUT=cp.OUT.parent/'matched-selectors'
PENALTIES=np.linspace(1e-14,1e-6,12)**.5
BATCH=512
SEED=1


class MulticlassFlex(LassoFlexNet):
    """One class-contrast vector per skip. Its L2 norm gates the shared first Mixer column."""
    def __init__(self,encoder,classes):
        super().__init__(encoder,FlexConfig())
        self.beta=nn.Parameter(torch.zeros(len(self.beta),classes))
        self.intercept=nn.Parameter(torch.zeros(classes))
        self.head=nn.Linear(self.config.embedding,classes)

    def forward(self,x):
        z=self.pfe(self.encoder(x))
        z=self.standardize(z.flatten(1)).reshape_as(z)
        skip=z.mean(-1)@self.beta+self.intercept
        for block in self.blocks:
            z=block(z)
        return skip+self.config.tau*self.head(z.mean(1))

    def scores(self):
        # Softmax is invariant to a common shift of all class logits.
        return (self.beta-self.beta.mean(1,keepdim=True)).norm(dim=1)


class GroupEMA:
    def __init__(self,model):
        self.beta=model.beta.detach().clone()
        self.weight=model.constrained_weight.detach().clone()

    @torch.no_grad()
    def step(self,model,opt,penalty):
        beta,w=model.beta,model.constrained_weight
        self.beta.lerp_(beta-beta.mean(1,keepdim=True),.01)
        self.weight.lerp_(w,.01)
        def threshold(parameter,groups):
            state=opt.state[parameter]
            v=state['exp_avg_sq']/(1.-torch.pow(.999,state['step']))
            if groups:
                v=v.mean(1,keepdim=True)
            return penalty*.001/(v.sqrt()+1e-8)
        size=self.beta.norm(dim=1,keepdim=True)
        beta.copy_(self.beta*(1.-threshold(beta,True)/size.clamp_min(1e-20)).clamp_min(0))
        capped=soft_threshold(self.weight,threshold(w,False))
        w.copy_(capped.sign()*torch.minimum(capped.abs(),model.config.hierarchy*model.scores()))


def fit(case):
    old,_,y,_,_,_,data=case
    x=data['train']
    labels=y['train']
    torch.manual_seed(SEED)
    encoder=PiecewiseLinearEncoding.fit(x.numpy(),labels,seed=SEED)
    model=MulticlassFlex(encoder,old['classes']).cuda()
    x=x.cuda()
    target=torch.as_tensor(labels,device='cuda').long()
    valid=data['val'].cuda()
    vy=torch.as_tensor(y['val'],device='cuda').long()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-5,fused=True,capturable=True)
    rng=torch.Generator(device='cuda').manual_seed(SEED)
    batch_ids=torch.arange(BATCH,device='cuda')
    multiplier=torch.zeros((),device='cuda')
    ema=None
    graphs={}
    histories=[]

    def update(regularized):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(x[batch_ids]),target[batch_ids])
        loss.backward()
        opt.step()
        if regularized:
            ema.step(model,opt,multiplier)
        return loss

    @torch.no_grad()
    def val_loss():
        model.eval()
        total=0.
        for start in range(0,len(valid),BATCH):
            ids=slice(start,start+BATCH)
            total+=float(F.cross_entropy(model(valid[ids]),vy[ids],reduction='sum'))
        model.train()
        return total/len(valid)

    def snapshot():
        return (copy.deepcopy(model.state_dict()),copy.deepcopy(opt.state_dict()),
                (ema.beta.clone(),ema.weight.clone()) if ema else None)

    def restore(state):
        model.load_state_dict(state[0])
        # Copy into existing buffers: captured optimizer updates hold their addresses.
        for live,saved in zip(opt.state.values(),state[1]['state'].values()):
            for key,arr in live.items():
                arr.copy_(saved[key])
        if state[2] is not None:
            ema.beta.copy_(state[2][0])
            ema.weight.copy_(state[2][1])

    # Use shuffled complete minibatches across stage boundaries, including on Covertype.
    batches=len(x)//BATCH
    order=None
    cursor=batches
    def stage(penalty,limit,epochs):
        nonlocal order,cursor
        multiplier.fill_(float(penalty))
        regularized=penalty>0
        best,stale=float('inf'),0
        budget=min(limit,batches*epochs)
        for step in range(1,budget+1):
            if cursor==batches:
                order=torch.randperm(len(x),generator=rng,device='cuda')
                cursor=0
            batch_ids.copy_(order[cursor*BATCH:(cursor+1)*BATCH])
            cursor+=1
            if regularized not in graphs:
                if step<=3:
                    loss=update(regularized)
                else:
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                        loss=update(regularized)
                    graphs[regularized]=graph,loss
                    graph.replay()
            else:
                graph,loss=graphs[regularized]
                graph.replay()
            if step%min(batches,250)==0 or step==budget:
                val=val_loss()
                if not np.isfinite(val) or not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Nonfinite Flex loss')
                if val<best-1e-8:
                    best,best_state,best_step,stale=val,snapshot(),step,0
                else:
                    stale+=1
                if stale>=20:
                    break
        restore(best_state)
        violation=float((model.constrained_weight.detach().abs().amax(0)-
                         model.config.hierarchy*model.scores().detach()).clamp_min(0).amax())
        if regularized and violation>1e-6:
            raise AssertionError(violation)
        histories.append(dict(penalty=float(penalty),updates=step,best_update=best_step,
                              val_ce=best,hierarchy_violation=violation))
        return best,model.scores().detach().cpu().numpy().copy()

    stage(0.,1500,200)
    ema=GroupEMA(model)
    best=float('inf')
    for penalty in PENALTIES:
        loss,scores=stage(penalty,250,100)
        if loss<best:
            best,chosen,selected_penalty=loss,scores,float(penalty)
        if not scores.any():
            break
    return chosen,dict(validation_ce=best,penalty=selected_penalty,history=histories,
                       architecture=asdict(model.config),seed=SEED,batch=BATCH)


def evaluate(ds,arm,case,modules,scores,details):
    old,_,y,_,_,i,_=case
    k=old['k']
    assert scores.shape==(2*k,) and np.isfinite(scores).all()
    cols=np.sort(torch.topk(torch.as_tensor(scores),k).indices.numpy())
    dest=OUT/ds/arm
    dest.mkdir(parents=True,exist_ok=True)
    lock=dict(dataset=ds,arm=arm,train_hash=old['train'],k=k,mlp_config=i,mlp_seed=mc.SEED,
              selected=cols.tolist(),noise=int((cols>=k).sum()),**details)
    cp.write_json(dest/'selection.json',lock)
    oracle_dir=oracle.OUT/ds
    prior=mc.read(oracle_dir/'seed-0'/'selection.json')
    assert (prior['k'],prior['train_hash'],prior['mlp_config'])==(k,old['train'],i)
    if np.array_equal(cols,np.arange(k)):
        with np.load(oracle_dir/'oracle-predictions.npz') as f:
            test,val=f['test'],f['val']
    elif np.array_equal(cols,prior['columns']):
        with np.load(oracle_dir/'seed-0'/'predictions.npz') as f:
            test,val=f['flow'],f['flow_val']
    else:
        test,val,_=cp.test_columns(cols,case,modules)
    mc.save(dest/'predictions.npz',scores=scores,test=test,val=val)
    result=dict(accuracy=float(np.mean(test==y['test'])),val_accuracy=float(np.mean(val==y['val'])),
                n=len(test),correct=int(np.sum(test==y['test'])))
    cp.write_json(dest/'result.json',result)
    print(ds,arm,'noise',lock['noise'],'accuracy',result['accuracy'],flush=True)


def run(ds,arm,modules):
    if (OUT/ds/arm/'result.json').exists():
        return
    case=cp.prepare(ds,True,modules)
    if arm=='flex':
        scores,details=fit(case)
    else:
        model,codes,trace,j=oracle.fit_selector(ds,case,0,objective='direct_ce')
        scores=trace['scores'][j]
        dest=OUT/ds/arm
        dest.mkdir(parents=True,exist_ok=True)
        mc.save(dest/'trace.npz',**trace)
        details=dict(best_step=int(trace['step'][j]),val_ce=float(trace['val_loss'][j]),seed=0)
    evaluate(ds,arm,case,modules,scores,details)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['flex','direct_ce'])
    p.add_argument('datasets',nargs='+',choices=mc.NAMES)
    args=p.parse_args()
    torch.set_num_threads(1)
    modules=mc.upstream(mc.REPO,mc.DATA)
    for ds in args.datasets:
        with torch.cuda.stream(torch.cuda.Stream()):
            run(ds,args.arm,modules)
        torch.cuda.empty_cache()
