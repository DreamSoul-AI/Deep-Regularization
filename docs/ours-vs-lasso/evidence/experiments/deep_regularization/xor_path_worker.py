"""Experimental predetermined C schedule; no target-support feedback or resume."""
import json
import math
import os
from pathlib import Path
import time
import traceback

import torch
from deep_regularization.artifacts import capture_rng
from deep_regularization.data import file_sha256
from deep_regularization.evaluation import evaluate_features
from deep_regularization.models import build_initialized_model
from deep_regularization.readouts import abs_effective_gate
from deep_regularization.runner import configure_runtime, write_json
from deep_regularization.training.admm import ADMMRatioNorm
from deep_regularization.training.common import clone_tree
from experiments.deep_regularization.adaptive_worker import audit_run, tensor_hash
from experiments.deep_regularization.current_method import _resolved_config, load_study_input, _tie_diagnostics


class ScheduledADMM(ADMMRatioNorm):
    algorithm_id = 'predetermined_C_admm_v1'

    def __init__(self, model, config, training, schedule):
        super().__init__(model, config, training)
        self.schedule = tuple(schedule)
        if len(self.schedule) != training['epochs'] or any(not math.isfinite(c) or c < 0 for c in self.schedule):
            raise ValueError('Invalid predetermined C sequence')
        self.C = self.schedule[0]

    @torch.no_grad()
    def _after_neural_block(self):
        # run_epoch increments completed_epochs after this callback.
        self.C = self.schedule[self.completed_epochs]
        return super()._after_neural_block()

    def _payload(self):
        return {**super()._payload(), 'C_schedule': list(self.schedule), 'last_C': self.C}

    def restore(self, state):
        raise RuntimeError('Scientific resume is not part of this experiment')


def run_current(input_path, output, job, deadline):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    started=time.time();algorithm=model=None;rows=[]
    shared={k:job[k] for k in ('C','rho','lr','seed','device','epochs','batch_size','hidden_dims','checkpoint_every','job_id','study_id','protocol_ref')}
    cfg=_resolved_config(input_path,output,shared).to_dict()
    cfg['evaluation']['metrics']=['recall_at_k']
    tensors,ids,support,identity=load_study_input(input_path)
    if len(tensors['train'][1])!=job['n_train'] or len(ids)!=job['p']:
        raise ValueError('Input shape differs')
    def status(name,**extra):
        return dict(status=name,pid=os.getpid(),job_id=job['job_id'],completed_epochs=algorithm.completed_epochs if algorithm else 0,
                    elapsed_seconds=time.time()-started,**extra)
    try:
        environment=configure_runtime(cfg['runtime'])
        actual=dict(id=ScheduledADMM.algorithm_id if job['arm']=='ramp_800' else 'admm_ratio_norm',
                    C_schedule=job['C_schedule'],rho=job['rho'],policy='No reset, no overwrite, no recovery-dependent decisions')
        write_json(output/'worker_config.json',dict(job=job,shared_config=cfg,actual_algorithm=actual,environment=environment,input_identity=identity))
        model,initialization=build_initialized_model(cfg['model'],len(ids),device=cfg['runtime']['device'])
        algorithm=(ScheduledADMM(model,cfg['algorithm'],cfg['training'],job['C_schedule']) if job['arm']=='ramp_800'
                   else ADMMRatioNorm(model,cfg['algorithm'],cfg['training']))
        write_json(output/'initialization.json',initialization)
        initial=algorithm.snapshot();torch.save(initial,output/'initial.pt')
        for _ in range(job['epochs']):
            if time.time()>=deadline:raise TimeoutError('Frozen training deadline reached')
            rng=tensor_hash(torch.get_rng_state());h=algorithm.run_epoch(*tensors['train'])
            h['center']=h['prox']['center'];h['sampler_rng_sha256']=rng;rows.append(h)
            with (output/'history.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(h,allow_nan=False)+'\n')
            write_json(output/'run_status.json',status('running'))
        final=algorithm.snapshot();torch.save(final,output/'final.pt')
        audit=audit_run(initial,final,rows,cfg,{**job,'multiplier':0},expected_cs=job['C_schedule'],expected_algorithm_id=actual['id'])
        if job['arm']=='ramp_800':
            for state in (initial,final):
                if state['algorithm_state']['payload']['C_schedule']!=job['C_schedule']:raise ValueError('Snapshot schedule differs')
            if final['algorithm_state']['payload']['last_C']!=job['C_schedule'][-1]:raise ValueError('Final C differs')
        scores=abs_effective_gate(model,ids)
        e=evaluate_features(scores,2,support);e.update(_tie_diagnostics(scores,support,2))
        result=status('complete_audited',input_sha256=identity['input_sha256'],evaluation=e,audit=audit,
                      scores_in_model_order=scores.values.tolist(),original_feature_ids=list(ids),actual_algorithm=actual)
        write_json(output/'result.json',result)
        write_json(output/'completion.json',dict(job_id=job['job_id'],files={p.name:file_sha256(p) for p in output.iterdir() if p.is_file() and p.name!='run_status.json'}))
        write_json(output/'run_status.json',result)
        return result
    except BaseException as exc:
        write_json(output/'run_status.json',status('failed',error=str(exc),automatic_retry=False))
        (output/'failure_traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
        if algorithm is not None:
            torch.save(dict(state=algorithm.snapshot() if not algorithm.in_epoch else None,model=clone_tree(model.state_dict()),
                optimizer=clone_tree(algorithm.optimizer.state_dict()),z=clone_tree(algorithm.z),u=clone_tree(algorithm.u),rng=capture_rng(),job=job),output/'failure_state.pt')
        raise


def run_reference(input_path, output, job, deadline):
    from experiments.deep_regularization.lassonet_skip import run_lassonet_skip_job
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    started=time.time()
    write_json(output/'worker_config.json',dict(job=job))
    write_json(output/'run_status.json',dict(status='running',pid=os.getpid(),job_id=job['job_id'],detail='See reference/status.json for active path'))
    try:
        if time.time()>=deadline:raise TimeoutError('Frozen training deadline reached')
        r=run_lassonet_skip_job(input_path,output/'reference',job['config'])
        if r['status']!='completed':raise RuntimeError(f"LassoNet {r['status']}: {r.get('error')}")
        result=dict(status='complete_audited',pid=os.getpid(),job_id=job['job_id'],input_sha256=r['input_sha256'],
            evaluation=r['evaluation'],elapsed_seconds=time.time()-started,optimizer_steps=r['optimizer_steps'],
            path_points=r['path_points'],prox_boundary_guard=r['prox_boundary_guard'])
        write_json(output/'result.json',result)
        write_json(output/'completion.json',dict(job_id=job['job_id'],files={p.relative_to(output).as_posix():file_sha256(p) for p in output.rglob('*') if p.is_file() and p!=output/'run_status.json'}))
        write_json(output/'run_status.json',result)
        return result
    except BaseException as exc:
        write_json(output/'run_status.json',dict(status='failed',pid=os.getpid(),job_id=job['job_id'],error=str(exc),automatic_retry=False))
        (output/'failure_traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
