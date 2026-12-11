"""Matched end-to-end validation checkpoint and nested inference-sampling diagnostics."""
import argparse
import copy

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

import multiclass_oracle as oracle
from multiclass_flex_pair import OUT, cp, mc


@torch.inference_mode()
def sampling_predictions(model,features,codes):
    noise=torch.randn(8,codes.shape[1],generator=torch.Generator().manual_seed(821)).cuda()
    noise=torch.cat([noise,-noise])
    results={n:[] for n in (1,8,16)}
    for feature_batch in features.split(256):
        x=feature_batch.cuda()
        t=x.new_zeros(len(x),1)
        basis=cp.mf.flow.basis32(cp.mf.flow.spatial_basis(x),t)
        sums={n:x.new_zeros(len(x),codes.shape[1]) for n in results}
        for j,eps in enumerate(noise):
            pred=model.predict_from_basis(basis,eps.expand(len(x),-1),t)
            if j==0:
                sums[1].add_(pred)
            if j%8<4:
                sums[8].add_(pred)
            sums[16].add_(pred)
        for n,value in sums.items():
            assert torch.isfinite(value).all()
            results[n].append((value@codes.T).argmax(1).cpu().numpy())
    return {n:np.concatenate(p) for n,p in results.items()}


def run(ds,modules):
    dest=OUT/ds/'endpoint'
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():
        return
    case=cp.prepare(ds,True,modules)
    old,x,y,info,norm,_,matrices=case
    validation=[]
    best=-1.
    acc_weights=None
    def observe(model,step,codes):
        nonlocal acc_weights,best
        pred=oracle.direct_predictions(model,matrices['val'],codes)
        correct=int((pred==y['val']).sum())
        validation.append(correct)
        if correct>best:
            best=correct
            acc_weights=copy.deepcopy(model.state_dict())
    model,codes,trace,j=oracle.fit_selector(ds,case,0,on_checkpoint=observe)
    acc_idx=int(np.argmax(validation))
    lock=dict(mse_step=int(trace['step'][j]),acc_step=int(trace['step'][acc_idx]),train_hash=old['train'],
              probe_draws=16,noise_seed=821,grid=trace['step'].tolist(),val_correct=validation)
    cp.write_json(dest/'selection.json',lock)
    prior=oracle.OUT/ds/'seed-0'
    with np.load(prior/'trace.npz') as f:
        np.testing.assert_array_equal(trace['selected'],f['selected'])
        np.testing.assert_allclose(trace['val_loss'],f['val_loss'],rtol=1e-6)
    data=mc.preprocess(modules[0],x,y,info,norm,np.arange(2*old['k']))
    scaler=StandardScaler().fit(data['train'].numpy())
    features=torch.from_numpy(scaler.transform(data['test'].numpy()))
    predictions={}
    for criterion in ('mse','accuracy'):
        if criterion=='accuracy':
            model.load_state_dict(acc_weights)
        for n,pred in sampling_predictions(model,features,codes).items():
            predictions[f'{criterion}_{n}']=pred
    with np.load(prior/'predictions.npz') as f:
        np.testing.assert_array_equal(predictions['mse_16'],f['direct'])
    mc.save(dest/'predictions.npz',**predictions)
    record={key:float((val==y['test']).mean()) for key,val in predictions.items()}
    cp.write_json(dest/'result.json',record)
    print(ds,'endpoint',lock['mse_step'],lock['acc_step'],record,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('datasets',nargs='+',choices=('eye','gesture','helena'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    modules=mc.upstream(mc.REPO,mc.DATA)
    for ds in args.datasets:
        with torch.cuda.stream(torch.cuda.Stream()):
            run(ds,modules)
        torch.cuda.empty_cache()
