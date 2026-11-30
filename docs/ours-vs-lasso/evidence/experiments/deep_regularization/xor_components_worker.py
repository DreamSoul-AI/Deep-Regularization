"""Fixed-update component interventions; no truth-dependent training decisions."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from deep_regularization.artifacts import capture_rng
from deep_regularization.models import build_initialized_model
from deep_regularization.readouts import abs_effective_gate, FeatureScores
from deep_regularization.evaluation import evaluate_features
from deep_regularization.training.admm import ADMMRatioNorm
from deep_regularization.training.common import clone_tree
from deep_regularization.runner import configure_runtime, write_json
from experiments.deep_regularization.current_method import _resolved_config, _tie_diagnostics
from experiments.deep_regularization.adaptive_worker import audit_run
from experiments.deep_regularization.lassonet_skip import parameter_hashes, _zero_skip_prediction
from experiments.deep_regularization.lassonet_reference import _load_input, boundary_tie_diagnostics, rank_features
from experiments.deep_regularization.lassonet_zero_norm import install_guard


def digest(value):
    return hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()


def preprocess(path, scaling, square):
    d = _load_input(path)
    raw = d['X_train'].astype(np.float64)
    mean, std = raw.mean(0), raw.std(0)
    x = ((raw-mean)/(std+1e-8) if scaling == 'zscore' else 2*raw-1).astype(np.float32)
    if square:
        x = np.stack((x, x*x), axis=2)
    meta = dict(scaling=scaling, square=square, fit_rows=len(raw), mean=mean.tolist(), std=std.tolist(),
                epsilon=1e-8, transformed_sha256=digest(torch.from_numpy(x)))
    return torch.from_numpy(x), torch.from_numpy(d['y_train']), d['original_feature_ids'], d['support'], meta


def order_for_epoch(n, batch, seed):
    """Reconstruct the package DataLoader order without consuming training RNG."""
    saved = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        loader = DataLoader(TensorDataset(torch.arange(n)), batch_size=batch, shuffle=True, num_workers=0, drop_last=False)
        order = torch.cat([b[0] for b in loader])
        after = torch.get_rng_state()
        return order, digest(after)
    finally:
        torch.set_rng_state(saved)


def lasso_prox(model, weight, hierarchy):
    if hierarchy:
        model.prox(lambda_=weight, M=10.)
    else:
        # Remove only the coupling to W1. The group-L1 skip penalty remains.
        with torch.no_grad():
            beta = model.skip.weight
            norm = torch.linalg.vector_norm(beta, dim=0)
            factor = torch.zeros_like(norm)
            positive = norm > 0
            factor[positive] = torch.clamp(1-weight/norm[positive], min=0)
            beta.mul_(factor)


def lasso_epoch(model, optimizer, x, y, batch, lam, hierarchy):
    model.train()
    loader = DataLoader(TensorDataset(x, y, torch.arange(len(y))), batch_size=batch, shuffle=True, num_workers=0, drop_last=False)
    orders = []
    for bx, by, idx in loader:
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(bx), by)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite gradient')
        optimizer.step()
        lasso_prox(model, lam*optimizer.param_groups[0]['lr'], hierarchy)
        orders.append(idx)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError('Nonfinite model')
    if len(orders)*batch!=len(y):
        raise ValueError('Every update must use a full batch')
    return digest(torch.cat(orders))


def evaluate(scores, ids, support, current=False):
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite ranking')
    if current:
        fs = FeatureScores(scores, tuple(map(int, ids)), 'abs_effective_gate_v1', 'gated_mlp_v1')
        e = evaluate_features(fs, 2, support)
        e.update(_tie_diagnostics(fs, support, 2))
    else:
        e = dict(recall_at_k=len(set(ids[rank_features(scores, ids)[:2]]) & set(support))/2)
        e.update(boundary_tie_diagnostics(scores, ids, support, 2))
    return {k:e[k] for k in ('recall_at_k','recall_at_k_lower','recall_at_k_upper','boundary_crossed_by_tie')}


def run_job(path, output, job, deadline):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    model = algorithm = optimizer = None
    epoch = -1
    def status(state, **extra):
        return dict(status=state, pid=os.getpid(), job_id=job['job_id'], completed_epochs=epoch+1,
                    elapsed_seconds=time.time()-start, **extra)
    try:
        configure_runtime(dict(device=job['device'], profile='cpu_reference_v1' if job['device']=='cpu' else 'cuda_reference_v1'))
        x,y,ids,support,scale = preprocess(path, job['scaling'], job['method']=='current')
        if len(y)!=job['n_train'] or len(ids)!=job['p']:
            raise ValueError('Input dimensions differ')
        write_json(output/'worker_config.json', dict(job=job, preprocessing=scale))
        orders=[]
        rows=[]
        if job['method']=='current':
            vals={k:job[k] for k in ('C','rho','lr','seed','device','epochs','batch_size','hidden_dims','job_id','study_id','protocol_ref')}
            cfg=_resolved_config(path,output,vals).to_dict()
            cfg['evaluation']['metrics']=['recall_at_k']
            write_json(output/'package_config.json',cfg)
            model,init=build_initialized_model(cfg['model'],len(ids),device=job['device'])
            algorithm=ADMMRatioNorm(model,cfg['algorithm'],cfg['training'])
            initial=algorithm.snapshot()
            torch.save(initial,output/'initial.pt')
        else:
            from lassonet.model import LassoNet
            torch.manual_seed(job['seed'])
            model=LassoNet(len(ids),*job['hidden_dims'],2,dropout=0.)
            guard=install_guard(model)
            if not job['skip_prediction']:
                model.skip.register_forward_hook(_zero_skip_prediction)
            init=parameter_hashes(model.state_dict())
            torch.save(clone_tree(model.state_dict()),output/'initial.pt')
            optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            dense=None
            removed=np.zeros(len(ids),dtype=np.int64)
            last_nonempty=np.zeros(len(ids))
        write_json(output/'initialization.json',init)
        for epoch in range(job['epochs']):
            if time.time()>=deadline:
                raise TimeoutError('Frozen training deadline reached')
            seed=job['sampler_seed']+epoch
            order,expected_after=order_for_epoch(len(y),job['batch_size'],seed)
            torch.manual_seed(seed)
            if job['method']=='current':
                row=algorithm.run_epoch(x,y)
                row['center']=row['prox']['center']
                rows.append(row)
                with (output/'history.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(row,allow_nan=False)+'\n')
                order_hash=digest(order)
            else:
                dense_epochs=job['dense_epochs']
                sparse_epoch=epoch-dense_epochs
                point=sparse_epoch//job['epochs_per_point'] if sparse_epoch>=0 else -1
                newpoint=sparse_epoch>=0 and sparse_epoch%job['epochs_per_point']==0
                if newpoint:
                    if job['cold_weights']:
                        model.load_state_dict(dense,strict=True)
                    if point==0 or job['reset_optimizer']:
                        optimizer=torch.optim.SGD(model.parameters(),lr=.001,momentum=.9)
                    start_hashes=parameter_hashes(model.state_dict())
                    start_optimizer_entries=len(optimizer.state)
                lam=0. if point<0 else job['lambdas'][point]
                guard.update(current_phase='dense' if point<0 else 'sparse',current_path_index=point,current_path_lambda=lam)
                order_hash=lasso_epoch(model,optimizer,x,y,job['batch_size'],lam,job['hierarchy'])
                if order_hash!=digest(order):
                    raise ValueError('Actual minibatches differ from declared order')
                if epoch==dense_epochs-1:
                    dense=clone_tree(model.state_dict())
                    torch.save(dense,output/'dense.pt')
                    write_json(output/'dense_parameters.json',parameter_hashes(dense))
                if sparse_epoch>=0 and (sparse_epoch+1)%job['epochs_per_point']==0:
                    norm=torch.linalg.vector_norm(model.skip.weight.detach(),dim=0).numpy()
                    selected=norm!=0
                    removed[(removed==0)&~selected]=point+1
                    if selected.any():
                        last_nonempty=norm.copy()
                    violation=float(torch.clamp(model.layers[0].weight.detach().abs().max(0).values-10*torch.from_numpy(norm),min=0).max())
                    if job['hierarchy'] and violation>2e-5:
                        raise ValueError('Hierarchy violated after prox')
                    row=dict(point=point,lambda_=lam,updates=(epoch+1)*(len(y)//job['batch_size']),
                             norm=norm.tolist(),removed=removed.tolist(),hierarchy_violation=violation,
                             start_parameters=start_hashes,end_parameters=parameter_hashes(model.state_dict()),
                             start_optimizer_entries=start_optimizer_entries)
                    rows.append(row)
                    with (output/'path.jsonl').open('a',encoding='utf-8') as f:
                        f.write(json.dumps(row,allow_nan=False)+'\n')
            if digest(torch.get_rng_state())!=expected_after:
                raise ValueError('Training consumed unexpected CPU randomness')
            orders.append(order_hash)
            write_json(output/'run_status.json',status('running'))
        if job['method']=='current':
            final=algorithm.snapshot()
            torch.save(final,output/'final.pt')
            audit=audit_run(initial,final,rows,cfg,{**job,'multiplier':0})
            scores=abs_effective_gate(model,tuple(map(int,ids))).values
            extra=dict(audit=audit,readout='final_abs_effective_gate',censored_features=0,guard_activations=0)
        else:
            torch.save(dict(model=clone_tree(model.state_dict()),optimizer=clone_tree(optimizer.state_dict()),rng=capture_rng()),output/'final.pt')
            scores=np.where(removed==0,len(job['lambdas'])+1,removed)
            extra=dict(readout='first_removal_point; unremoved tied above all removed',censored_features=int((removed==0).sum()),
                       guard_activations=guard['fallback_calls'],guard=guard,
                       last_nonempty_scores=last_nonempty.tolist(),last_nonempty_recall=evaluate(last_nonempty,ids,support))
        write_json(output/'batch_orders.json',orders)
        result=status('complete_audited',input_sha256=job['input_sha256'],scores=np.asarray(scores).tolist(),
                      original_feature_ids=ids.tolist(),updates=job['epochs']*(len(y)//job['batch_size']),
                      evaluation=evaluate(scores,ids,support,current=job['method']=='current'),**extra)
        write_json(output/'result.json',result)
        write_json(output/'completion.json',dict(job_id=job['job_id'],files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file() and p.name!='run_status.json'}))
        write_json(output/'run_status.json',result)
        return result
    except BaseException as exc:
        write_json(output/'run_status.json',status('failed',error=str(exc),automatic_retry=False))
        (output/'failure_traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
        if model is not None:
            torch.save(dict(model=clone_tree(model.state_dict()),optimizer=clone_tree((algorithm.optimizer if algorithm else optimizer).state_dict()),rng=capture_rng()),output/'failure_state.pt')
        raise
