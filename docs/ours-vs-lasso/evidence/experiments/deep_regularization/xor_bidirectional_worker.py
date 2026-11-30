"""New-run reciprocal policy tests; no historical outcomes or checkpoints read."""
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
from deep_regularization.runner import configure_runtime, write_json
from deep_regularization.training.common import clone_tree
from experiments.deep_regularization import xor_components_worker as shared
from experiments.deep_regularization import xor_update_worker as current
from experiments.deep_regularization.lassonet_skip import parameter_hashes
from experiments.deep_regularization.lassonet_zero_norm import install_guard


def lasso_optimizer(model, policy, epoch, dense_epochs, optimizer):
    """Only the declared dense-to-sparse boundary may replace optimizer state."""
    if epoch == 0:
        return torch.optim.Adam(model.parameters(), lr=.001)
    if policy == 'adam_then_sgd' and epoch == dense_epochs:
        return torch.optim.SGD(model.parameters(), lr=.001, momentum=.9)
    if policy not in ('adam', 'adam_then_sgd'):
        raise ValueError('Unknown optimizer policy')
    return optimizer


def lasso_epoch(model, optimizer, x, y, batch, lam, interval, deadline):
    """Accumulate coefficients for delayed joint prox; no extra projections."""
    if len(y) % batch or (len(y) // batch) % interval:
        raise ValueError('Prox blocks must align with full epochs')
    model.train()
    loader = DataLoader(TensorDataset(x, y, torch.arange(len(y))),
                        batch_size=batch, shuffle=True, num_workers=0)
    orders, calls = [], []
    coefficient = 0.
    pre_max = 0.
    for step, (bx, by, idx) in enumerate(loader, 1):
        if time.time() >= deadline:
            raise TimeoutError('Frozen work deadline reached')
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(bx), by)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite supervised loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all()
               for p in model.parameters()):
            raise FloatingPointError('Nonfinite gradient')
        optimizer.step()
        coefficient += lam * optimizer.param_groups[0]['lr']
        with torch.no_grad():
            norm = torch.linalg.vector_norm(model.skip.weight, dim=0)
            pre = float((model.layers[0].weight.abs().amax(0)-10*norm).clamp(min=0).amax())
        pre_max = max(pre_max, pre)
        if step % interval == 0:
            shared.lasso_prox(model, coefficient, True)
            with torch.no_grad():
                norm = torch.linalg.vector_norm(model.skip.weight, dim=0)
                post = float((model.layers[0].weight.abs().amax(0)-10*norm).clamp(min=0).amax())
            if post > 2e-5:
                raise ValueError('Hierarchy infeasible after joint prox')
            calls.append(dict(step=step, coefficient=coefficient,
                              pre_violation=pre, post_violation=post))
            coefficient = 0.
        orders.append(idx)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError('Nonfinite parameter')
    return shared.digest(torch.cat(orders)), calls, pre_max


def run_job(path, output, job, deadline):
    """Train every arm from a new seeded initialization, including controls."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    epoch = -1
    model = algorithm = optimizer = trace = None

    def status(state, **extra):
        return dict(status=state, pid=os.getpid(), job_id=job['job_id'],
                    completed_epochs=epoch+1, elapsed_seconds=time.time()-start, **extra)

    try:
        configure_runtime(dict(device=job['device'], profile=(
            'cpu_reference_v1' if job['device']=='cpu' else 'cuda_reference_v1')))
        ours = job['method'] == 'current'
        x, y, ids, support, scale = shared.preprocess(path, job['scaling'], ours)
        if len(y) != job['n_train'] or len(ids) != job['p']:
            raise ValueError('Input dimensions differ')
        write_json(output/'worker_config.json', dict(job=job, preprocessing=scale))
        orders, certificates, policy_trace = [], [], []
        if ours:
            cfg = current.config(path, output, job)
            model, init = build_initialized_model(cfg['model'], len(ids), device=job['device'])
            count = job['updates'] if job['per_batch'] else job['epochs']
            trace = np.lib.format.open_memmap(output/'feedback.npy', mode='w+',
                dtype=np.float32, shape=(count, 4, job['p']))

            def record(step, row):
                if time.time() >= deadline:
                    raise TimeoutError('Frozen work deadline reached')
                pos = len(certificates)
                trace[pos] = np.asarray([row['g'], row['z'], row['u'], row['prox']['center']], np.float32)
                certificates.append(dict(step=step, **row['prox']['diagnostics']))

            algorithm = current.UpdateADMM(model, cfg['algorithm'], cfg['training'],
                switch_epoch=job['switch_epoch'], per_batch=job['per_batch'], record=record)
            torch.save(algorithm.snapshot(), output/'initial.pt')
            write_json(output/'package_config.json', cfg)
        else:
            from lassonet.model import LassoNet
            torch.manual_seed(job['seed'])
            model = LassoNet(len(ids), *job['hidden_dims'], 2, dropout=0.)
            guard = install_guard(model)
            init = parameter_hashes(model.state_dict())
            torch.save(clone_tree(model.state_dict()), output/'initial.pt')
            removed = np.zeros(len(ids), dtype=np.int64)
            last_nonempty = np.zeros(len(ids))
        write_json(output/'initialization.json', init)
        scores_file = output/'epoch_scores.npy'
        epoch_scores = np.lib.format.open_memmap(scores_file, mode='w+', dtype=np.float32,
                                                shape=(job['epochs'], job['p']))
        for epoch in range(job['epochs']):
            if time.time() >= deadline:
                raise TimeoutError('Frozen work deadline reached')
            order, after = shared.order_for_epoch(len(y), job['batch_size'], job['sampler_seed']+epoch)
            torch.manual_seed(job['sampler_seed']+epoch)
            if ours:
                row = algorithm.run_epoch(x, y)
                with (output/'history.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(row, allow_nan=False)+'\n')
                if algorithm.switch_states is not None and not (output/'optimizer_switch.pt').exists():
                    torch.save(algorithm.switch_states, output/'optimizer_switch.pt')
                epoch_scores[epoch] = np.abs(np.asarray(row['g'], np.float32))
                actual_order = shared.digest(order)
            else:
                optimizer = lasso_optimizer(model, job['optimizer_policy'], epoch,
                                            job['dense_epochs'], optimizer)
                sparse_epoch = epoch-job['dense_epochs']
                point = sparse_epoch//job['epochs_per_point'] if sparse_epoch >= 0 else -1
                lam = 0. if point < 0 else job['lambdas'][point]
                guard.update(current_phase='dense' if point < 0 else 'sparse',
                             current_path_index=point, current_path_lambda=lam)
                actual_order, calls, violation = lasso_epoch(model, optimizer, x, y,
                    job['batch_size'], lam, job['prox_interval'], deadline)
                policy_trace.append(dict(epoch=epoch, optimizer=type(optimizer).__name__,
                    optimizer_entries=len(optimizer.state), lambda_=lam,
                    calls=calls, max_pre_violation=violation))
                norm = torch.linalg.vector_norm(model.skip.weight.detach(), dim=0).numpy()
                epoch_scores[epoch] = norm
                if epoch == job['dense_epochs']-1:
                    torch.save(dict(model=clone_tree(model.state_dict()),
                                    optimizer=clone_tree(optimizer.state_dict())), output/'dense.pt')
                if sparse_epoch >= 0 and (sparse_epoch+1) % job['epochs_per_point'] == 0:
                    removed[(removed==0) & (norm==0)] = point+1
                    if np.any(norm):
                        last_nonempty = norm.copy()
                    row = dict(point=point, lambda_=lam, updates=(epoch+1)*job['batch_count'],
                               norm=norm.tolist(), removed=removed.tolist())
                    with (output/'path.jsonl').open('a', encoding='utf-8') as stream:
                        stream.write(json.dumps(row, allow_nan=False)+'\n')
            if actual_order != shared.digest(order) or shared.digest(torch.get_rng_state()) != after:
                raise ValueError('Actual sampler order or RNG differs')
            orders.append(actual_order)
            write_json(output/'run_status.json', status('running'))
        epoch_scores.flush()
        del epoch_scores
        write_json(output/'batch_orders.json', orders)
        write_json(output/'run_status.json', status('auditing'))
        if ours:
            trace.flush()
            del trace
            trace = None
            torch.save(algorithm.snapshot(), output/'final.pt')
            write_json(output/'feedback_certificates.json', certificates)
            audit = current.audit_run(output, job)
            scores = algorithm.target(model).detach().abs().cpu().numpy()
            extra = dict(audit=audit, readout='final_abs_effective_gate',
                         guard_activations=0, censored_features=0)
        else:
            torch.save(dict(model=clone_tree(model.state_dict()),
                optimizer=clone_tree(optimizer.state_dict()), rng=capture_rng()), output/'final.pt')
            write_json(output/'policy_trace.json', policy_trace)
            scores = np.where(removed==0, len(job['lambdas'])+1, removed)
            extra = dict(readout='first_removal_point; unremoved tied above removed',
                censored_features=int((removed==0).sum()), guard_activations=guard['fallback_calls'],
                guard=guard, last_nonempty_scores=last_nonempty.tolist(),
                last_nonempty_recall=shared.evaluate(last_nonempty, ids, support))
        result = status('complete_audited', input_sha256=job['input_sha256'],
            scores=np.asarray(scores).tolist(), original_feature_ids=ids.tolist(),
            updates=job['updates'], origin='new',
            evaluation=shared.evaluate(scores, ids, support, current=ours), **extra)
        write_json(output/'result.json', result)
        write_json(output/'completion.json', dict(job_id=job['job_id'], files={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in output.iterdir() if p.is_file() and p.name!='run_status.json'}))
        write_json(output/'run_status.json', result)
        return result
    except BaseException as error:
        if trace is not None:
            trace.flush()
        write_json(output/'run_status.json', status('failed', error=str(error), automatic_retry=False))
        (output/'failure_traceback.txt').write_text(traceback.format_exc(), encoding='utf-8')
        if model is not None:
            failed = dict(model=clone_tree(model.state_dict()), rng=capture_rng())
            active_optimizer = algorithm.optimizer if algorithm is not None else optimizer
            if active_optimizer is not None:
                failed['optimizer'] = clone_tree(active_optimizer.state_dict())
            if algorithm is not None:
                g = algorithm.target(model).detach()
                failed['admm'] = clone_tree(dict(g=g, z=algorithm.z, u=algorithm.u,
                    center=g+algorithm.u, alpha=algorithm.C/algorithm.rho,
                    global_step=algorithm.global_step, prox_count=algorithm.prox_count))
                write_json(output/'partial_feedback_certificates.json', certificates)
            torch.save(failed, output/'failure_state.pt')
        raise
