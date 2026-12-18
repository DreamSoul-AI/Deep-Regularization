"""Selectors for real and augmented data, isolated from test arrays."""
import contextlib
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'.tmp/benchmark_completion_20261218'
MM=('MarkerMap','MM-U','GlobalGate','ConcreteVAE')
SPARSE=('1L','AGL','DeepLasso','LassoNet')
CLASSIC=('F','Lasso','XGB')
MC=('gesture','eye','otto','jannis','helena','aloi','covtype')


def marker(root,m,x,y,k,seed,save_indices):
    import author_vae as v
    v.NAMES['MM-U']='unsupervised_mm'
    assert not torch.cuda.is_available()
    vae=v.load(root)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tr,va=v.split(len(x),seed)
    name,create,params=v.config(root,m,x.shape[1],k,len(np.unique(y)))
    net=getattr(vae,name)(**create)
    train=vae.utils.get_dataloader(x[tr],y[tr],64,True)
    valid=vae.utils.get_dataloader(x[va],y[va],64,False)
    here=Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            with open(os.devnull,'w') as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                trainer=vae.train_model(net,train,valid,**params)
        finally:
            os.chdir(here)
    idx=net.markers().detach().cpu().numpy()
    val=float(trainer.callback_metrics['val_loss'])
    epochs,steps=int(trainer.current_epoch),int(trainer.global_step)
    finite=all(bool(torch.isfinite(t).all()) for t in net.parameters())
    save_indices(idx=idx,validation=val,epochs=epochs,steps=steps,lr=float(net.lr),finite=finite)
    assert 25<=epochs<=100 and steps==epochs*((len(tr)+63)//64)
    if not finite or not np.isfinite(val):
        raise FloatingPointError('parameters or validation loss not finite')
    return idx,dict(epochs=epochs,steps=steps,lr=float(net.lr),validation=val,config=create,training=params)


def diffusion(root,x,y,k,save_indices):
    from unittest.mock import patch
    # Adapt only the input bundle, retaining the previous pool, search and readout.
    args=sys.argv[:]
    try:
        sys.argv[2]=str(root)
        import fsb_cgdfs as cg
    finally:
        sys.argv[:]=args
    config=cg.settings(k)
    cls=cg.dp.PreparedData
    def bundle(data,env,fit,val,test,train,unused,guard,constructor):
        assert len(test)==0
        return cls(data,env,fit,val,test,train,int(y.max())+1,guard,constructor)
    with patch.object(cg.dp,'PreparedData',bundle):
        state=cg.select(x,y,config)
    save_indices(**state)
    ties=int(np.sum(state['scores']==state['scores'][state['idx'][-1]]))
    return state['idx'],dict(boundary_group=ties,seed=config.seed)


def neural(method,x,y,v,t,seed):
    from torch import nn
    import copy
    torch.manual_seed(seed)
    np.random.seed(seed)
    if method=='LassoNet':
        from lassonet import LassoNetClassifier
        model=LassoNetClassifier(hidden_dims=(32,32),n_iters=(30,10),batch_size=512,
            path_multiplier=1.5,patience=5,lambda_start=.1,verbose=0,device='cuda',
            random_state=seed,torch_seed=seed)
        path=model.path(x,y,X_val=v,y_val=t,return_state_dicts=False)
        return model.feature_importances_.detach().cpu().numpy(),dict(path_length=len(path))
    assert method in ('DeepLasso','AGL','1L')
    model=nn.Sequential(nn.Linear(x.shape[1],100),nn.ReLU(),nn.Dropout(.1),
                        nn.Linear(100,100),nn.ReLU(),nn.Dropout(.1),nn.Linear(100,int(y.max())+1)).cuda()
    train,label,val,target=[torch.as_tensor(a,device='cuda') for a in (x,y,v,t)]
    stages=[]
    for stage in range(2 if method=='AGL' else 1):
        weights=model[0].weight.detach().square().sum(0).clamp_min(1e-8).reciprocal() if stage else 1.
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=2e-4)
        best=-1
        history=[]
        for epoch in range(1,41):
            model.train()
            opt.param_groups[0]['lr']=.001*min(1.,epoch/5)
            for ids in torch.randperm(len(train),device='cuda').split(512):
                a=train[ids].requires_grad_(method=='DeepLasso')
                loss=nn.functional.cross_entropy(model(a),label[ids])
                if method=='DeepLasso':
                    grad,=torch.autograd.grad(loss,a,create_graph=True)
                else:
                    grad=model[0].weight
                penalty=((grad.square().sum(0)+1e-8).sqrt()*weights).sum()
                loss=.9*loss+.1*penalty
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                logits=torch.cat([model(batch) for batch in val.split(512)])
                assert torch.isfinite(logits).all() and torch.isfinite(loss)
                score=int((logits.argmax(1)==target).sum())
            history.append(score)
            if score>best:
                best,when,state=score,epoch,copy.deepcopy(model.state_dict())
            if epoch-when>=6:
                break
        model.load_state_dict(state)
        stages.append(dict(best=when,validation_correct=history,n=len(t)))
    model.eval()
    if method=='DeepLasso':
        s=torch.zeros(x.shape[1],device='cuda')
        for a,b in zip(train.split(512),label.split(512)):
            a=a.detach().requires_grad_()
            grad,=torch.autograd.grad(nn.functional.cross_entropy(model(a),b),a)
            s+=grad.square().sum(0)
        s=s.sqrt()
    else:
        s=model[0].weight.detach().norm(dim=0)
    return s.cpu().numpy(),dict(stages=stages)


def classical(m,x,y,v,t,seed):
    if m=='F':
        from sklearn.feature_selection import f_classif
        nonconstant=np.ptp(x,axis=0)>0
        scores=np.zeros(x.shape[1],dtype=np.float64)
        scores[nonconstant]=f_classif(x[:,nonconstant].astype('d'),y)[0]
        return scores,dict(constant=int((~nonconstant).sum()))
    if m=='Lasso':
        from sklearn.linear_model import LogisticRegression
        clf=LogisticRegression(penalty='l1',solver='saga',max_iter=100,C=1,random_state=seed)
        clf.fit(x,y)
        return np.linalg.norm(clf.coef_,axis=0),dict(iterations=clf.n_iter_.tolist())
    assert m=='XGB'
    from xgboost import XGBClassifier
    clf=XGBClassifier(n_estimators=100,max_depth=4,tree_method='hist',max_bin=64,
        early_stopping_rounds=10,n_jobs=1,random_state=seed,eval_metric='mlogloss')
    clf.fit(x,y,eval_set=[(v,t)],verbose=False)
    return clf.get_booster()[:clf.best_iteration+1].get_score(importance_type='gain'),dict(best=int(clf.best_iteration))


def select(job,rec,paths,save_indices):
    name,m=job
    info=rec['info']
    k,d,seed=info['k'],info['d'],info['seed']
    with np.load(DATA/(name+'.npz'),allow_pickle=False) as z:
        x,y=z['x'],z['y']
        assert x.shape==(len(y),d)
        if m in MM:
            return marker(Path(paths['mm']),m,x,y,k,seed,save_indices)
        if m=='CGDFS':
            return diffusion(Path(paths['cg']),x,y,k,save_indices)
        assert name in MC and m in CLASSIC+SPARSE and seed==0
        f=classical if m in CLASSIC else neural
        scores,meta=f(m,x,y,z['xv'],z['yv'],seed)
        if m=='XGB':
            scores=np.array([scores.get(f'f{j}',0.) for j in range(d)])
        assert scores.shape==(d,) and np.isfinite(scores).all()
        tie=np.random.default_rng(seed).permutation(d)
        idx=np.lexsort((tie,-scores))[:k]
        tied=scores[idx[-1]]==scores[np.lexsort((tie,-scores))[k]]
        meta.update(boundary_tie=bool(tied),boundary_group=int(np.sum(scores==scores[idx[-1]])))
        save_indices(idx=idx,scores=scores,tie=tie)
        return idx,meta
