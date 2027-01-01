"""Train the explicitly named numerical/binary LassoFlexNet reimplementation.

Primary importance: absolute skip coefficients at the best internal-validation
checkpoint on the positive-lambda path. No support labels enter model selection.
Author-unreported defaults are frozen here and recorded in every run manifest.
"""
import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import numpy as np
from sklearn.model_selection import train_test_split

from src.deep_regularization.lassoflexnet import (
    IMPLEMENTATION_REVISION, FlexConfig, LassoFlexNet, LinearFeatureEncoding,
    PiecewiseLinearEncoding, SequentialEMA, beta_strength,
)
from .baseline_suite import metrics


def auto_penalties(prox, optimizer, path_size):
    """Calibrate against the beta soft-threshold at the unpenalized endpoint."""
    step = prox.beta_adaptive_step(optimizer)
    critical = (beta_strength(prox.beta) / step).detach().cpu().numpy().astype(float)
    positive = critical[critical > 0]
    if not np.isfinite(critical).all() or not positive.size:
        raise ValueError('Cannot calibrate from a non-finite or all-zero beta endpoint')
    lower = float(np.quantile(positive, .1)) * .25
    upper = float(positive.max()) * 1.05
    return np.geomspace(lower, upper, path_size), dict(lower=lower, upper=upper)


def fit_flex(x,y,*,config,device='cpu',seed=1,pretrain_epochs=200,path_epochs=100,
             patience=20,batch_size=512,path_size=12,lambda_start=1e-7,
             lambda_multiplier=1e4,path_power=.5,lr=.001,weight_decay=1e-5,
             ema_decay=.99,mode='sequential_feasible',encoding='ple',
             standardize_on_fit=False,penalties=None,validation_split=None,task='binary',validation_batch_size=None):
    if task not in ('binary','multiclass','regression') or not np.isfinite(y).all():
        raise ValueError('Expected finite targets and a supported task')
    classes = np.unique(y) if task != 'regression' else None
    if task == 'binary' and not set(classes).issubset({0,1}):
        raise ValueError('Expected binary targets in {0, 1}')
    if task == 'multiclass' and (len(classes) < 3 or not np.array_equal(classes, np.arange(len(classes)))):
        raise ValueError('Multiclass labels must be consecutive integers starting at zero')
    if min(pretrain_epochs,path_epochs,patience,path_size,batch_size)<1 or batch_size<2:
        raise ValueError('Positive training/path lengths and batch size >=2 are required')
    if validation_batch_size is not None and validation_batch_size < 1:
        raise ValueError('validation_batch_size must be positive')
    np.random.seed(seed)
    torch.manual_seed(seed)
    fit,valid = (train_test_split(np.arange(len(x)),test_size=.2,random_state=seed,stratify=y)
                 if validation_split is None else validation_split)
    if not np.array_equal(np.sort(np.concatenate((fit, valid))), np.arange(len(x))) or min(len(fit), len(valid)) < 2:
        raise ValueError('Fit and validation indices must partition the input rows')
    if standardize_on_fit:
        center = x[fit].mean(0)
        scale = x[fit].std(0) + 1e-8
        x = (x - center) / scale
    if encoding == 'ple':
        encoder = PiecewiseLinearEncoding.fit(x[fit], y[fit], bins=config.bins, seed=seed,
                                              regression=task == 'regression')
    elif encoding == 'linear':
        encoder = LinearFeatureEncoding(x.shape[1], config.bins)
    else:
        raise ValueError(f'Unknown input encoding: {encoding}')
    automatic = penalties is None and lambda_start == 'auto'
    if penalties is None and not automatic:
        end = lambda_start * lambda_multiplier
        penalties = np.linspace(lambda_start**(1/path_power), end**(1/path_power), path_size)**path_power
    if not automatic:
        penalties = np.asarray(penalties, dtype=float)
        if (penalties.ndim != 1 or not penalties.size or not np.isfinite(penalties).all()
                or (penalties <= 0).any() or (np.diff(penalties) <= 0).any()):
            raise ValueError('Require a finite, positive, increasing penalty path')
    model=LassoFlexNet(encoder,config,outputs=len(classes) if task == 'multiclass' else 1).to(device)
    tx=torch.as_tensor(x,dtype=torch.float32,device=device)
    ty=torch.as_tensor(y,dtype=torch.long if task == 'multiclass' else torch.float32,device=device)
    loss_types = dict(binary=torch.nn.BCEWithLogitsLoss, multiclass=torch.nn.CrossEntropyLoss,
                      regression=torch.nn.MSELoss)
    criterion=loss_types[task]()
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    history=[]
    prox=None

    def snapshot():
        return dict(model=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(optimizer.state_dict()),
                    ema=copy.deepcopy(prox.state_dict()) if prox else None)

    def restore(state):
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        if prox and state['ema'] is not None:
            prox.load_state_dict(state['ema'])

    def stage(penalty,epochs):
        best,best_state,stale=float('inf'),None,0
        max_violation=0.
        fit_rows = torch.as_tensor(fit, device=device)
        valid_batches = torch.as_tensor(valid, device=device).split(16384 if validation_batch_size is None else validation_batch_size)
        for epoch in range(epochs):
            model.train()
            for ids in fit_rows[torch.randperm(len(fit)).to(device)].split(batch_size):
                if len(ids)<2:
                    continue
                optimizer.zero_grad()
                loss=criterion(model(tx[ids]),ty[ids])
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError('Non-finite LassoFlexNet loss')
                loss.backward()
                optimizer.step()
                if penalty>0:
                    prox.step(optimizer,penalty)
                    violation=float(model.hierarchy_violation().detach())
                    max_violation=max(max_violation,violation)
                    if mode=='sequential_feasible' and violation>1e-6:
                        raise RuntimeError(f'Hierarchy violated after sequential prox: {violation}')
            model.eval()
            with torch.no_grad():
                val=sum(float(criterion(model(tx[ids]),ty[ids]))*len(ids)
                        for ids in valid_batches)/len(valid)
            if val<best-1e-8:
                best,best_state,stale=val,snapshot(),0
            else:
                stale+=1
            if stale>=patience:
                break
        restore(best_state)
        history.append(dict(penalty=float(penalty),epochs=epoch+1,validation_bce=best,
                            active=int(torch.count_nonzero(beta_strength(model.beta))),
                            max_update_hierarchy_violation=max_violation,
                            selected_hierarchy_violation=float(model.hierarchy_violation().detach())))
        print('stage',history[-1],flush=True)
        return best,best_state

    stage(0.,pretrain_epochs)
    warm_scores=beta_strength(model.beta.detach()).cpu().numpy().copy()
    prox=SequentialEMA(model,decay=ema_decay,mode=mode)
    if automatic:
        penalties, calibration = auto_penalties(prox, optimizer, path_size)
    best_loss,best_path,best_lambda=float('inf'),None,None
    for penalty in penalties:
        val,state=stage(float(penalty),path_epochs)
        if val<best_loss:
            best_loss,best_path,best_lambda=val,state,float(penalty)
        if torch.count_nonzero(beta_strength(model.beta))==0:
            break
    restore(best_path)
    scores=beta_strength(model.beta.detach()).cpu().numpy()
    checkpoint=dict(model=model.state_dict(),config=asdict(config),history=history,architecture_revision=IMPLEMENTATION_REVISION,
                    selected_lambda=best_lambda,selected_validation_bce=best_loss,
                    warm_scores=warm_scores.tolist(),mode=mode,
                    selected_hierarchy_violation=float(model.hierarchy_violation().detach()),
                    fit_indices=fit.tolist(),validation_indices=valid.tolist())
    if standardize_on_fit:
        checkpoint['scaler_mean'] = torch.from_numpy(center)
        checkpoint['scaler_scale'] = torch.from_numpy(scale)
    if encoding != 'ple':
        checkpoint['encoding'] = encoding
    if automatic:
        checkpoint['auto_calibration'] = dict(**calibration, penalties=penalties.tolist())
    return scores,checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--limit',type=int,default=24)
    p.add_argument('--pretrain-epochs',type=int,default=200)
    p.add_argument('--path-epochs',type=int,default=100)
    p.add_argument('--path-size',type=int,default=12)
    p.add_argument('--lambda-start', type=lambda value: 'auto' if value == 'auto' else float(value), default=1e-7)
    p.add_argument('--patience',type=int,default=20)
    p.add_argument('--mode',choices=['sequential_feasible','paper_literal'],default='sequential_feasible')
    p.add_argument('--tasks',nargs='+',choices=['xor','ring','ring+xor','ring+xor+sum'],
                   default=['xor','ring','ring+xor','ring+xor+sum'])
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA is unavailable')
    args.output.mkdir(parents=True,exist_ok=True)
    result=args.output/'results.jsonl'
    done=set()
    if result.exists():
        done={(r['task'],r['fold']) for r in map(json.loads,result.read_text(encoding='utf-8').splitlines())}
    config=FlexConfig()
    manifest=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  model=asdict(config),architecture_revision=IMPLEMENTATION_REVISION,
                  paper='https://proceedings.mlr.press/v306/lui26a.html',
                  label='local numerical/binary reimplementation; not author code',
                  seed=1,lr=.001,weight_decay=1e-5,batch_size=512,ema_decay=.99,
                  lambda_start=args.lambda_start,lambda_multiplier=1e4,path_power=.5,
                  source_hashes={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in
                                 ['src/deep_regularization/lassoflexnet.py','studies/feature_ranking/ranking_lassoflexnet.py']})
    manifest_path=args.output/'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding='utf-8'))!=manifest:
            raise ValueError('Existing run has different sources/configuration; use a new output directory')
    else:
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    cases=[(t,f) for t in args.tasks for f in range(6)]
    for task,fold in cases[args.start:args.start+args.limit]:
        if (task,fold) in done:
            continue
        path=args.cases/f'{task}-fold{fold}.npz'
        data=np.load(path)
        raw=data['x'][:,data['permutation']][data['train']]
        x=(raw-raw.mean(0))/(raw.std(0)+1e-8)
        start=time.perf_counter()
        score,checkpoint=fit_flex(x,data['y'][data['train']],config=config,device=args.device,
            pretrain_epochs=args.pretrain_epochs,path_epochs=args.path_epochs,path_size=args.path_size,
            patience=args.patience,mode=args.mode,lambda_start=args.lambda_start)
        torch.save(checkpoint,args.output/f'{task}-{fold}.pt')
        record=dict(task=task,fold=fold,method='lassoflexnet_reimpl_'+args.mode,status='ok',
                    dimensions=x.shape[1],seconds=time.perf_counter()-start,
                    data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scores=score.tolist(),
                    metrics=metrics(score,data['support'],expected_dim=x.shape[1]),
                    selected_lambda=checkpoint['selected_lambda'],
                    hierarchy_violation=checkpoint['selected_hierarchy_violation'])
        if 'auto_calibration' in checkpoint:
            record['auto_calibration'] = checkpoint['auto_calibration']
        with result.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(record)+'\n')
        print('case',task,fold,record['metrics'],flush=True)


if __name__=='__main__':
    main()
