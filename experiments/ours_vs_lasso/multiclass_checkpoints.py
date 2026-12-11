"""Paired validation-checkpoint and post-warmup schedule study on frozen 50% Gaussian inputs."""
import argparse
import copy

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

import multiclass_flow as mf
from multiclass_full import data_for
from multiclass_p0 import CASE, OUT as P0, TAG, BASE, mc, write_json
from multiclass_mlp_search import GRID, SEARCH, predict, validation_fit
from multiclass_p0_eye import probes

OUT = P0/'checkpoint-study'
FACTORIAL = [(False,True),(True,True),(False,False),(True,False)]


def prepare(ds, scale, modules):
    old,x,y,info,norm,_ = data_for(ds,CASE,modules)
    i = mc.read(SEARCH/ds/TAG/'lock.json')['winners']['flow']
    part = {s:x[s] for s in ('train','val')}
    loader = modules[0]['TabularDataset'](part,None,y,info,norm,'indices',0,None)
    matrices = {s:v.float().contiguous() for s,v in loader.preprocess_data()[0].items()}
    if scale:
        scaler = StandardScaler().fit(matrices['train'].numpy())
        matrices = {s:torch.from_numpy(scaler.transform(v.numpy())) for s,v in matrices.items()}
    assert all(v.isfinite().all() for v in matrices.values())
    return old,x,y,info,norm,i,matrices


@torch.no_grad()
def measure(model, val, codes):
    space, labels, times, noisy = val
    total = 0.
    for start in range(0,len(labels),512):
        sel = slice(start,start+512)
        t = times[sel]
        pred = model.predict_from_basis(mf.flow.basis32(space[sel],t),noisy[sel],t)
        total += float((pred-codes[labels[sel]]).square().mean(dim=1).sum())
    return total/len(labels)


def checkpoint(model, step, val, codes):
    with torch.no_grad():
        return (step,measure(model,val,codes),model.gate.detach().cpu().numpy().copy(),
                model.column_norm().detach().cpu().numpy().copy())


def optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=torch.tensor(.001,device='cuda'),
                             weight_decay=.0001, fused=True, capturable=True)


def score_columns(rows, k):
    steps,loss,gate,norm = (np.asarray(v) for v in zip(*rows))
    scores = np.abs(gate)*norm
    columns = torch.topk(torch.from_numpy(scores),k,dim=1).indices.numpy()
    assert np.isfinite(loss).all() and np.isfinite(scores).all()
    return dict(step=steps,val_loss=loss,gate=gate,column_norm=norm,scores=scores,selected=columns)


def test_columns(cols, case, modules):
    old,x,y,info,norm,i,_ = case
    features = mc.preprocess(modules[0],x,y,info,norm,cols)
    metrics,val_pred,weights = validation_fit(features,y,modules,old['classes'],i)
    pred = predict(weights,features['test'],modules,old['classes'],i)
    return pred,val_pred,metrics


def check_endpoint(ds, scale, trace, endpoint):
    if ds=='eye':
        import csv
        with (P0/'eye-denoise-trace.csv').open() as f:
            previous = list(csv.DictReader(f))
        np.testing.assert_allclose(trace['val_loss'],[float(r['val_loss']) for r in previous],rtol=1e-6)
        np.testing.assert_array_equal((trace['selected']>=26).sum(1),[int(r['noise_top26']) for r in previous])
    if scale:
        path = P0/'gesture-standard.npz'
        pred_key = 'test_pred'
    else:
        path = SEARCH/ds/TAG/'test.npz'
        pred_key = 'flow'
    with np.load(path) as frozen:
        np.testing.assert_array_equal(trace['selected'][-1], frozen['selected'])
        np.testing.assert_array_equal(endpoint,frozen[pred_key])


def evaluate_arm(ds, scale, name, history, case, modules, evaluate_best):
    old,_,y,_,_,i,_ = case
    k = old['k']
    trace = score_columns(history,k)
    path = OUT/ds/('standard' if scale else 'original')/name
    path.mkdir(parents=True,exist_ok=True)
    mc.save(path/'trace.npz',**trace)
    # Earliest minimum over the common predeclared grid. No test data used for this choice.
    best_idx = int(np.argmin(trace['val_loss']))
    lock = dict(dataset=ds, preprocessing='internal_standard' if scale else 'original',schedule=name,
                train_hash=old['train'],C=BASE*GRID[i][-1],mlp_config=i,selector_seed=0,mlp_seed=1,
                k=k,grid=trace['step'].tolist(),best_step=int(trace['step'][best_idx]),
                best_val_loss=float(trace['val_loss'][best_idx]))
    write_json(path/'selection.json',lock)
    indices = {'terminal':len(history)-1}
    if evaluate_best:
        indices['minimum']=best_idx
    results = []
    predictions = {}
    cache = {}
    for label,j in indices.items():
        cols = trace['selected'][j]
        if cols.tobytes() not in cache:
            cache[cols.tobytes()] = test_columns(cols,case,modules)
        pred,val_pred,metrics = cache[cols.tobytes()]
        predictions[label+'_test'] = pred
        predictions[label+'_val'] = val_pred
        if name=='drop_off_admm_on' and label=='terminal':
            check_endpoint(ds,scale,trace,pred)
        result = dict(which=label,step=int(trace['step'][j]),original=int((cols<k).sum()),
                      loss=float(trace['val_loss'][j]),mlp_val=metrics['val_acc'],
                      mlp_epoch=metrics['best_epoch'],correct=int(np.sum(pred==y['test'])),
                      n=len(pred),accuracy=float(np.mean(pred==y['test'])))
        results.append(result)
        print(ds,scale,name,result,flush=True)
    mc.save(path/'predictions.npz',**predictions)
    write_json(path/'result.json',results)


def run(ds,scale,modules):
    case = prepare(ds,scale,modules)
    old,_,y,_,_,i,matrices = case
    codes = mf.simplex(old['classes']).cuda()
    encoded = codes[torch.as_tensor(y['train'],dtype=torch.long,device='cuda')]
    train = matrices['train'].cuda()
    torch.default_generator.manual_seed(0)
    warm = mf.VectorEndpoint(train.shape[1],codes.shape[1]).cuda()
    mf.pretrain(warm,train,256,1500)
    space = mf.flow.spatial_basis(train)
    val = probes(matrices,y,codes)['val']
    gen = torch.Generator().manual_seed(19)
    def masks(n):
        return (torch.rand((n,train.shape[1]),generator=gen)>.5).to(train).div_(.5+1e-8)
    warm_masks = masks(3000)
    post_masks = masks(6000)
    common=[checkpoint(warm,0,val,codes)]
    warm_opt=optimizer(warm)
    rng=torch.Generator().manual_seed(17)
    mf.segment(warm,space,encoded,warm_opt,rng,3000,256,masks=warm_masks,graph=True,
               observe=lambda s:common.append(checkpoint(warm,s,val,codes)))
    starting_opt = copy.deepcopy(warm_opt.state_dict())
    starting_rng = rng.get_state().clone()
    for dropout,admm in FACTORIAL if ds=='eye' else FACTORIAL[:1]:
        name='drop_'+('on' if dropout else 'off')+'_admm_'+('on' if admm else 'off')
        model=copy.deepcopy(warm)
        opt=optimizer(model)
        opt.load_state_dict(copy.deepcopy(starting_opt))
        rng.set_state(starting_rng)
        history=list(common)
        mf.segment(model,space,encoded,opt,rng,6000,256,masks=post_masks if dropout else None,
                   penalty=BASE*GRID[i][-1] if admm else None,graph=True,
                   observe=lambda s:history.append(checkpoint(model,3000+s,val,codes)))
        evaluate_arm(ds,scale,name,history,case,modules,name=='drop_off_admm_on')


def post_admm(ds,scale,modules):
    """Secondary rule: qualify only monitored checkpoints strictly after the first proximal update."""
    path = OUT/ds/('standard' if scale else 'original')/'drop_off_admm_on'
    case = prepare(ds,scale,modules)
    old,_,y,_,_,_,_ = case
    with np.load(path/'trace.npz') as trace:
        eligible = np.flatnonzero(trace['step']>3000)
        idx = eligible[np.argmin(trace['val_loss'][eligible])]
        step = int(trace['step'][idx])
        cols = trace['selected'][idx]
        lock = dict(step=step, val_loss=float(trace['val_loss'][idx]),first_eligible=3250,
                    original=int((cols<old['k']).sum()),selected=cols.tolist())
    write_json(path/'post-admm-selection.json',lock)
    results=mc.read(path/'result.json')
    reused=next((r for r in results if r['step']==step),None)
    if reused:
        with np.load(path/'predictions.npz') as z:
            pred=z[reused['which']+'_test']
            val_pred=z[reused['which']+'_val']
    else:
        pred,val_pred,_=test_columns(cols,case,modules)
    mc.save(path/'post-admm-predictions.npz',test=pred,val=val_pred)
    print(ds,scale,'post-ADMM minimum',step,lock['original'],float(np.mean(pred==y['test'])),flush=True)


def canonical(ds,scale,modules):
    """Evaluate the same chosen sets in original column order to control for rank-dependent permutation."""
    path=OUT/ds/('standard' if scale else 'original')/'drop_off_admm_on'
    case=prepare(ds,scale,modules)
    old,_,y,_,_,_,_=case
    post=mc.read(path/'post-admm-selection.json')
    with np.load(path/'trace.npz') as z:
        plans={'terminal':z['selected'][-1], 'minimum':z['selected'][np.argmin(z['val_loss'])],
               'post_admm':np.asarray(post['selected']), 'original_columns':np.arange(old['k'])}
    seen,results,arrays={},{},{}
    for arm,selection in plans.items():
        cols=np.sort(selection)
        key=tuple(cols)
        if key not in seen:
            seen[key]=test_columns(cols,case,modules)
        pred,val_pred,metrics=seen[key]
        arrays[arm+'_test']=pred
        arrays[arm+'_val']=val_pred
        arrays[arm+'_cols']=cols
        results[arm]=dict(selected_original=int((cols<old['k']).sum()),
                          correct=int((pred==y['test']).sum()),n=len(pred),mlp_val=metrics['val_acc'],
                          test_accuracy=float((pred==y['test']).mean()))
    mc.save(path/'canonical.npz',**arrays)
    write_json(path/'canonical.json',results)
    print(ds,scale,'canonical order',results,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('case',nargs='+',choices=['eye','gesture','gesture_standard','helena','jannis'])
    options=parser.add_mutually_exclusive_group()
    options.add_argument('--post-admm',action='store_true')
    options.add_argument('--canonical',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    modules=mc.upstream(mc.REPO,mc.DATA)
    for item in args.case:
        ds=item.split('_')[0]
        with torch.cuda.stream(torch.cuda.Stream()):
            experiment=canonical if args.canonical else post_admm if args.post_admm else run
            experiment(ds,item.endswith('_standard'),modules)
        torch.cuda.empty_cache()
