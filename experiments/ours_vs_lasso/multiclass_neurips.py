"""Run the seven NeurIPS 2023 multiclass tasks with the fixed upstream MLP."""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torch
import yaml

from higgs_claim_runs import CASES, case_name, put_json
from higgs_hpo_data import DATA, REPO, read
from multiclass_flow import fit_multiclass
from neurips23_higgs import PARTS, REV, upstream
from real_benchmark import digest
from wide_refine import save

OUT = Path('docs/ours-vs-lasso/multiclass/neurips23')
NAMES = ('gesture','eye','otto','covtype','helena','jannis','aloi')
SEED = 1  # published MLP default
SELECTOR_SEED = 0


def rates(hyp, lr):
    # Same linear warmup and multistep schedule as the benchmark's default downstream MLP.
    for epoch in range(hyp['epochs']):
        warm=min(1.,(epoch+1)/hyp['warmup_period'])
        yield lr*warm*hyp['lr_factor']**sum(epoch>=m for m in hyp['lr_schedule'])


def load_split(name,kind,frac,loader):
    cfg = yaml.safe_load(subprocess.check_output(
        ['git','show',f'{REV}:config/dataset/{name}.yaml'],cwd=REPO))
    assert cfg['task']=='multiclass' and cfg['name']==name
    x,cat,y,info,_ = loader['get_data'](name,'multiclass',seed=0,add_noise=kind,noise_percent=frac)
    assert cat is None and info['n_cat_features']==0
    folder = DATA/name
    prefix = 'N' if (folder/'N_train.npy').exists() else 'X_num'
    raw = np.vstack([np.load(folder/f'{prefix}_{s}.npy') for s in PARTS])
    labels = LabelEncoder().fit_transform(np.concatenate([np.load(folder/f'y_{s}.npy') for s in PARTS]))
    ix,te = train_test_split(np.arange(len(raw)),test_size=.2,random_state=0,stratify=labels)
    tr,va = train_test_split(ix,test_size=.15/.8,random_state=0,stratify=labels[ix])
    ids = dict(train=tr,val=va,test=te)
    k = raw.shape[1]
    assert x['train'].shape[1]==int(k/(1-frac)) and info['n_classes']==len(np.unique(labels))
    for s,t in ids.items():
        assert np.array_equal(x[s][:,:k],raw[t],equal_nan=True)
        assert np.array_equal(y[s],labels[t])
    split_file=OUT/name/'split.npz'
    if not split_file.exists():
        save(split_file,**ids,labels=labels)
    with np.load(split_file) as z:
        assert np.array_equal(z['labels'],labels) and all(np.array_equal(z[s],ids[s]) for s in PARTS)
    return x,y,info,k,cfg['normalization'],dict(raw=digest(raw),y=digest(labels),
                train=digest(x['train']),rows={s:len(ids[s]) for s in PARTS})


def preprocess(loader,x,y,info,norm,cols=None):
    data = {'train':x['train']} if cols is None else {s:x[s][:,cols] for s in PARTS}
    details = dict(info,n_num_features=data['train'].shape[1])
    ds = loader['TabularDataset'](data,None,y,details,norm,'indices',0,None)
    result = {s:v.contiguous().float() for s,v in ds.preprocess_data()[0].items()}
    assert all(torch.isfinite(v).all() for v in result.values())
    return result


def evaluate(x,y,classes,mlp,cfg,hyp,graph=True,*,validation_only=False):
    """Original default network, AdamW schedule, accuracy selection and test-once evaluation."""
    assert hyp['optimizer']=='adamw' and hyp['warmup_type']=='linear' and hyp['lr_decay']=='step'
    assert hyp['seed']==SEED and hyp['use_patience'] and hyp['patience']==20
    torch.manual_seed(SEED)
    generator=torch.Generator().manual_seed(SEED)
    train=x['train'].cuda()
    val=x['val'].cuda()
    target=torch.as_tensor(y['train'],device='cuda',dtype=torch.long)
    val_y=torch.as_tensor(y['val'],device='cuda',dtype=torch.long)
    net=mlp(train.shape[1],classes,None,cfg['d_embedding'],cfg['d_layers'],cfg['dropout']).cuda()
    rate=torch.tensor(float(hyp['lr']),device='cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=rate,weight_decay=float(hyp['weight_decay']),
                          fused=True,capturable=True)
    n,bs=len(train),hyp['train_batch_size']
    batches=n//bs
    assert batches>=4
    cursor=torch.arange(bs,device='cuda')
    first=cursor.clone()
    order=torch.empty(n,dtype=torch.long,device='cuda')
    capture=torch.cuda.CUDAGraph() if graph else None
    def step():
        ids=order.index_select(0,cursor)
        cursor.add_(bs)
        opt.zero_grad(set_to_none=True)
        logits=net(train.index_select(0,ids),None)
        loss=torch.nn.functional.cross_entropy(logits,target.index_select(0,ids))
        loss.backward()
        opt.step()

    @torch.no_grad()
    def predict(a):
        net.eval()
        answers=[]
        for batch in a.split(4096):
            logits=net(batch,None)
            answers.append(logits.argmax(1))
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Non-finite MLP logits')
        return torch.cat(answers)

    best,best_epoch,history=-1,0,[]
    for epoch,lr in enumerate(rates(hyp,float(hyp['lr'])),1):
        net.train()
        rate.fill_(lr)
        order.copy_(torch.randperm(n,generator=generator))
        cursor.copy_(first)
        start=0
        if epoch==1 and graph:
            for _ in range(3):
                step()
            start=3
            with torch.cuda.graph(capture,stream=torch.cuda.current_stream()):
                step()
        for _ in range(start,batches):
            if graph:
                capture.replay()
            else:
                step()
        pred=predict(val)
        acc=int((pred==val_y).sum())/len(val_y)
        history.append(acc)
        if acc>best:
            best,best_epoch=acc,epoch
            best_weights={k:t.detach().clone() for k,t in net.state_dict().items()}
            best_pred=pred.cpu().numpy()
        if epoch-best_epoch>hyp['patience']:
            break
    assert int(cursor[0])==batches*bs
    assert all(int(a['step'])==epoch*batches for a in opt.state.values())
    assert np.mean(best_pred==y['val'])==best
    if validation_only:
        assert 'test' not in x and 'test' not in y
        return (dict(epochs=epoch,best_epoch=best_epoch,val_acc=best,validation=history),
                best_pred, {key:t.cpu() for key,t in best_weights.items()})
    net.load_state_dict(best_weights)
    final=predict(x['test'].cuda()).cpu().numpy()
    return dict(epochs=epoch,best_epoch=best_epoch,val_acc=best,validation=history,
                accuracy=float(np.mean(final==y['test']))),dict(val_pred=best_pred,test_pred=final)


def run(name,index,modules,prepare_only=False,graph=True):
    loader,mlp,_,model,hyp=modules
    kind,frac=CASES[index]
    label=case_name(kind,frac)
    folder=OUT/name
    folder.mkdir(exist_ok=True,parents=True)
    out=folder/f'{label}.json'
    if out.exists():
        rec=read(out)
        assert (rec['upstream'],rec['dataset'],rec['kind'],rec['fraction'])==(REV,name,kind,frac)
        assert (folder/f'{label}.npz').exists()
        return
    print(time.strftime('%H:%M:%S'),'Inputs',name,label,flush=True)
    start=time.monotonic()
    x,y,info,k,norm,provenance=load_split(name,kind,frac,loader)
    d=info['n_num_features']
    classes=info['n_classes']
    assert np.array_equal(np.unique(y['train']),np.arange(classes))
    sel=folder/f'{label}-selector.npz'
    meta=dict(dataset=name,kind=kind,fraction=frac,k=k,d=d,classes=classes,
              upstream=REV,normalization=norm,**provenance)
    if prepare_only:
        print(meta,flush=True)
        return
    if not sel.exists():
        features=preprocess(loader,x,y,info,norm)['train']
        fit=fit_multiclass(features,y['train'],seed=SELECTOR_SEED,device='cuda',graph=graph)
        cfg=fit.pop('config')
        assert cfg['steps']==[1500,3000,6000]
        save(sel,**{key:v.numpy() for key,v in fit.items()},meta=json.dumps(meta),
             config=json.dumps(cfg),seconds=time.monotonic()-start,graph=graph)
        del features,fit
        torch.cuda.empty_cache()
    with np.load(sel) as archive:
        assert json.loads(str(archive['meta']))==meta
        scores=archive['scores']
        assert scores.shape==(d,) and np.ptp(scores)>0 and np.isfinite(scores).all()
        assert np.array_equal(scores,np.abs(archive['gate'])*archive['column_norm'])
        cfg,seconds,used_graph=json.loads(str(archive['config'])),float(archive['seconds']),bool(archive['graph'])
    idx=torch.topk(torch.from_numpy(scores),k).indices.numpy()
    print(time.strftime('%H:%M:%S'),'Selected',name,label,k,d,round(seconds,1),flush=True)
    stamp=time.monotonic()
    reduced=preprocess(loader,x,y,info,norm,idx)
    del x
    with torch.cuda.stream(torch.cuda.Stream()):
        metrics,preds=evaluate(reduced,y,classes,mlp,model,hyp,graph)
    save(folder/f'{label}.npz',selected=idx,**preds)
    result=dict(**meta,selector=cfg,selector_seconds=seconds,selector_graph=used_graph,
                downstream_seconds=time.monotonic()-stamp,mlp_seed=SEED,mlp=model,hyp=hyp,
                mlp_graph=graph,original_selected=int((idx<k).sum()),**metrics)
    put_json(out,result)
    print(time.strftime('%H:%M:%S'),'DONE',name,label,round(result['accuracy'],6),
          result['best_epoch'],round(result['downstream_seconds'],1),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('names',choices=NAMES,nargs='+')
    parser.add_argument('--cases',type=int,nargs='+',choices=range(6),default=list(range(6)))
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--eager',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    modules=upstream(REPO,DATA)
    for name in args.names:
        for i in args.cases:
            run(name,i,modules,args.prepare_only,not args.eager)
            gc.collect()
            if not args.prepare_only:
                torch.cuda.empty_cache()
