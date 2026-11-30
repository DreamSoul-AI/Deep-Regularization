"""Predetermined RatioNorm C path with optional M10 hierarchy; no L1 penalty."""
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from deep_regularization import audit as package_audit
from deep_regularization.models import build_initialized_model
from deep_regularization.evaluation import evaluate_features
from deep_regularization.readouts import FeatureScores
from deep_regularization.runner import configure_runtime, write_json
from deep_regularization.solvers import canonical_signed_ratio_prox
from deep_regularization.training.admm import ADMMRatioNorm
from deep_regularization.training.common import clone_tree
from experiments.deep_regularization.adaptive_worker import audit_run
from experiments.deep_regularization.current_method import _resolved_config, _tie_diagnostics
from experiments.deep_regularization.xor_components_worker import preprocess, order_for_epoch, digest
from experiments.deep_regularization.xor_hierarchy import IndependentSelectorMLP, HierarchyADMM, project_hierarchy


class PenaltySchedule:
    def __init__(self, model, config, training, schedule, *args):
        super().__init__(model, config, training, *args)
        self.schedule=tuple(schedule)
        if len(self.schedule)!=training['epochs'] or any(not math.isfinite(c) or c<0 for c in self.schedule):
            raise ValueError('Invalid predetermined RatioNorm schedule')
        self.C=self.schedule[0]

    def _after_neural_block(self):
        self.C=self.schedule[self.completed_epochs]
        return super()._after_neural_block()

    def _payload(self):
        return {**super()._payload(),'C_schedule':list(self.schedule),'last_C':self.C}

    def restore(self, state):
        raise RuntimeError('No scientific retry or resume in this scope')


class ScheduledCurrentADMM(PenaltySchedule,ADMMRatioNorm):
    algorithm_id='current_scheduled_ratio_norm_v1'


class ScheduledHierarchyADMM(PenaltySchedule,HierarchyADMM):
    algorithm_id='hierarchy_scheduled_ratio_norm_v1'


def audit_schedule(initial,final,job):
    for state in (initial,final):
        if state['algorithm_state']['payload']['C_schedule']!=job['C_schedule']:
            raise ValueError('Snapshot schedule differs')
    for state,c in ((initial,job['C_schedule'][0]),(final,job['C_schedule'][-1])):
        if state['algorithm_state']['payload']['last_C']!=c:raise ValueError('Snapshot C differs')


def evaluate(scores, ids, support):
    """Preserve package nonzero-only Top-K, including the all-zero boundary."""
    fs = FeatureScores(np.asarray(scores,dtype=float), tuple(map(int,ids)),
                       'final_abs_declared_selector_v1', 'xor_hierarchy_experiment_v1')
    result = evaluate_features(fs, 2, support)
    result.update(_tie_diagnostics(fs, support, 2))
    return {k:result[k] for k in ('recall_at_k','recall_at_k_lower','recall_at_k_upper','boundary_crossed_by_tie')}


def audit_independent(initial, final, rows, cfg, job, samples):
    """Replay every z/dual step and sampled projections; check all certificates."""
    epochs, steps = job['epochs'], job['updates']
    if len(rows) != epochs:
        raise ValueError('Missing epochs')
    for state, e, n in ((initial, 0, 0), (final, epochs, steps)):
        package_audit._finite(state, 'state')
        package_audit._progress(state, e, n, 'admm_ratio_norm')
        package_audit._optimizer(state, n, cfg['training'])
        if state['algorithm_state']['algorithm_id'] != ScheduledHierarchyADMM.algorithm_id:
            raise ValueError('Experimental algorithm identity differs')
        if state['algorithm_state']['target'] != 'independent_signed_selector_v1':
            raise ValueError('Experimental selector identity differs')
    u = torch.zeros_like(initial['model']['state_dict']['gate'])
    torch.testing.assert_close(initial['algorithm_state']['payload']['z'], initial['model']['state_dict']['gate'], rtol=0, atol=0)
    torch.testing.assert_close(initial['algorithm_state']['payload']['u'], u, rtol=0, atol=0)
    for e, row in enumerate(rows):
        package_audit._finite(row, 'row')
        if (row['epoch'] != e or row['global_step'] != (e+1)*(job['n_train']//job['batch_size'])
                or row['C'] != job['C_schedule'][e] or row['rho'] != job['rho']):
            raise ValueError('Progress/parameters differ')
        g, z, next_u, center = (torch.tensor(row[k], dtype=torch.float32) for k in ('g', 'z', 'u', 'center'))
        torch.testing.assert_close(center, g+u, rtol=0, atol=0)
        replay, certificate = canonical_signed_ratio_prox(center, job['C_schedule'][e]/job['rho'])
        torch.testing.assert_close(z, replay, rtol=0, atol=0)
        torch.testing.assert_close(next_u, u+g-z, rtol=0, atol=0)
        if not certificate['certified'] or row['prox']['lambda'] != job['C_schedule'][e]/job['rho']:
            raise ValueError('Uncertified RatioNorm update')
        h = row['hierarchy']; expected = 0 if job['M'] is None else job['n_train']//job['batch_size']
        if (h['M'] != job['M'] or h['calls'] != expected or h['cumulative_calls'] != (e+1)*expected
                or h['max_violation'] > 2e-6 or h['max_radial_kkt'] > 1e-12):
            raise ValueError('Hierarchy certificate/progress differs')
        u = next_u
    torch.testing.assert_close(final['model']['state_dict']['gate'], torch.tensor(rows[-1]['g']), rtol=0, atol=0)
    for key in ('z', 'u'):
        torch.testing.assert_close(final['algorithm_state']['payload'][key], torch.tensor(rows[-1][key]), rtol=0, atol=0)
    if job['M'] is not None:
        state = final['model']['state_dict']
        if float((state['first_raw_weight'].abs().amax((0, 2))-job['M']*state['gate'].abs()).clamp_min(0).max()) > 2e-6:
            raise ValueError('Final hierarchy violated')
        expected_samples = sorted(s for s in {1, 10, 100, 1000, job['epochs']*10//2, job['epochs']*10} if s <= steps)
        if [s['step'] for s in samples] != expected_samples:
            raise ValueError('Missing projection samples')
        for s in samples:
            t, w, d = project_hierarchy(s['before_theta'], s['before_weights'], job['M'])
            torch.testing.assert_close(t, s['after_theta'], rtol=2e-7, atol=2e-7)
            torch.testing.assert_close(w, s['after_weights'], rtol=2e-7, atol=2e-7)
    elif samples:
        raise ValueError('Uncoupled control projected unexpectedly')
    return dict(status='pass', epochs=epochs, neural_steps=steps, prox_replays=epochs,
                projection_replays=len(samples), projection_calls=0 if job['M'] is None else steps,
                scope='Saved-state/prox audit, per-update radial certificates, sampled projection replay; not neural optimality')


def run_job(path, output, job, deadline):
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    start = time.time(); algorithm = model = None; rows = []; orders = []; epoch = -1
    def status(state, **extra):
        return dict(status=state, pid=os.getpid(), job_id=job['job_id'], completed_epochs=epoch+1,
                    elapsed_seconds=time.time()-start, **extra)
    try:
        values = {k:job[k] for k in ('C','rho','lr','seed','device','epochs','batch_size','hidden_dims','job_id','study_id','protocol_ref')}
        cfg = _resolved_config(path, output, values).to_dict(); cfg['evaluation']['metrics'] = ['recall_at_k']
        configure_runtime(cfg['runtime'])
        x,y,ids,support,scale = preprocess(path, 'affine', True)
        if len(y) != job['n_train'] or len(ids) != job['p']:
            raise ValueError('Input shape differs')
        original, init = build_initialized_model(cfg['model'], len(ids), device=job['device'])
        torch.save(clone_tree(original.state_dict()), output/'base_initial.pt')
        model = original if job['family'] == 'current' else IndependentSelectorMLP(original)
        with torch.no_grad():
            check_x = x[:min(72,len(x))].to(job['device'])
            original_logits, new_logits = original(check_x), model(check_x)
            torch.testing.assert_close(new_logits, original_logits, rtol=2e-5, atol=2e-7)
            functional_error = float((new_logits-original_logits).abs().max())
        algorithm = (ScheduledCurrentADMM(model, cfg['algorithm'], cfg['training'],job['C_schedule']) if job['family'] == 'current'
                     else ScheduledHierarchyADMM(model, cfg['algorithm'], cfg['training'],job['C_schedule'],job['M']))
        actual = dict(algorithm=algorithm.algorithm_id, target=algorithm.target_identity, M=job['M'],
                      readout='final_abs_effective_gate' if job['family']=='current' else 'final_abs_independent_selector',
                      regularizer='ratio_norm_v1',C_schedule=job['C_schedule'],standalone_L1=False,
                      projected_adam='Euclidean projection after each Adam step; moments retained',
                      initial_function_max_abs_error=functional_error)
        write_json(output/'worker_config.json', dict(job=job, shared_config=cfg, actual_algorithm=actual, preprocessing=scale))
        write_json(output/'initialization.json', init)
        initial = algorithm.snapshot(); torch.save(initial, output/'initial.pt')
        for epoch in range(job['epochs']):
            if time.time() >= deadline:
                raise TimeoutError('Frozen training deadline reached')
            seed = job['sampler_seed']+epoch
            order, after = order_for_epoch(len(y), job['batch_size'], seed)
            torch.manual_seed(seed)
            row = algorithm.run_epoch(x,y); row['center'] = row['prox']['center']
            if digest(torch.get_rng_state()) != after:
                raise ValueError('Unexpected sampler RNG consumption')
            orders.append(digest(order)); rows.append(row)
            with (output/'history.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
            write_json(output/'run_status.json', status('running'))
        final = algorithm.snapshot(); torch.save(final, output/'final.pt')
        samples = [] if job['family']=='current' else algorithm.samples
        torch.save(samples, output/'projection_samples.pt')
        if job['family']=='current':
            audit = audit_run(initial, final, rows, cfg, {**job,'multiplier':0},expected_cs=job['C_schedule'],
                              expected_algorithm_id=ScheduledCurrentADMM.algorithm_id)
        else:
            audit = audit_independent(initial, final, rows, cfg, job, samples)
        audit_schedule(initial,final,job)
        scores = model.effective_gates().detach().abs().cpu().numpy()
        write_json(output/'batch_orders.json', orders)
        result = status('complete_audited', input_sha256=job['input_sha256'], scores=scores.tolist(),
                        original_feature_ids=ids.tolist(), updates=algorithm.global_step, evaluation=evaluate(scores,ids,support),
                        audit=audit, actual_algorithm=actual,
                        projection_calls=0 if job['family']=='current' else algorithm.projection_calls,
                        changed_column_events=sum(r.get('hierarchy',{}).get('changed_columns',0) for r in rows))
        write_json(output/'result.json', result)
        write_json(output/'completion.json', dict(job_id=job['job_id'],files={
            p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()
            if p.is_file() and p.name!='run_status.json'}))
        write_json(output/'run_status.json', result)
        return result
    except BaseException as exc:
        write_json(output/'run_status.json', status('failed',error=str(exc),automatic_retry=False))
        (output/'failure_traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
        if algorithm is not None:
            torch.save(dict(model=clone_tree(model.state_dict()),optimizer=clone_tree(algorithm.optimizer.state_dict()),
                            z=clone_tree(algorithm.z),u=clone_tree(algorithm.u),job=job),output/'failure_state.pt')
        raise
