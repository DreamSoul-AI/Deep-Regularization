"""Experiment-local optimizer/frequency interventions; canonical RatioNorm unchanged."""
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from deep_regularization import audit as audit_tools
from deep_regularization.models import build_initialized_model
from deep_regularization.training.admm import ADMMRatioNorm
from deep_regularization.training.common import parameter_groups
from deep_regularization.solvers import canonical_signed_ratio_prox
from deep_regularization.runner import configure_runtime, write_json
from experiments.deep_regularization.current_method import _resolved_config
from experiments.deep_regularization.xor_components_worker import preprocess, order_for_epoch, digest, evaluate


def config(path, output, job):
    keys=('C','rho','lr','seed','device','epochs','batch_size','hidden_dims','job_id','study_id','protocol_ref')
    cfg=_resolved_config(path,output,{k:job[k] for k in keys}).to_dict()
    cfg['evaluation']['metrics']=['recall_at_k']
    return cfg


class UpdateADMM(ADMMRatioNorm):
    algorithm_id='xor_update_policy_v1'

    def __init__(self,model,algorithm_config,training_config,*,switch_epoch=None,per_batch=False,record=None):
        super().__init__(model,algorithm_config,training_config)
        self.switch_epoch=switch_epoch
        self.per_batch=per_batch
        self.record=record
        self.prox_count=0
        self.switch_states=None

    def _counts_for_progress(self,completed,steps):
        return dict(neural=steps,prox=self.prox_count,dual=self.prox_count)

    def snapshot(self):
        state=super().snapshot()
        state['optimizers']['neural']['type']=type(self.optimizer).__name__
        state['components']['update_policy']=dict(switch_epoch=self.switch_epoch,per_batch=self.per_batch)
        return state

    def restore(self,state):
        raise RuntimeError('This frozen experiment does not permit resume')

    def _feedback(self):
        row=super()._after_neural_block()
        self.prox_count+=1
        if self.record is not None:self.record(self.global_step,row)
        return row

    def run_epoch(self,x,y):
        if self.in_epoch or self.completed_epochs>=self.training_config['epochs']:
            raise RuntimeError('Incomplete epoch or exhausted training budget')
        if (x.device.type!='cpu' or y.device.type!='cpu' or not len(x)
            or y.shape!=(len(x),) or not torch.isfinite(x).all() or not torch.all((y==0)|(y==1))):
            raise ValueError('Invalid CPU inputs')
        if self.switch_epoch is not None and self.completed_epochs==self.switch_epoch:
            before=self.snapshot()
            groups,layout=parameter_groups(self.model,self.optimizer_config['weight_decay_by_role'])
            if layout!=self.parameter_layout:raise ValueError('Optimizer ownership changed')
            self.optimizer=torch.optim.SGD(groups,lr=self.optimizer_config['lr'],momentum=.9,
                                           dampening=0.,nesterov=False,foreach=False)
            self.switch_states=(before,self.snapshot())
        self.in_epoch=True
        self.model.train()
        device=next(self.model.parameters()).device
        loader=DataLoader(TensorDataset(x,y),batch_size=self.training_config['batch_size'],
                          shuffle=True,num_workers=0,drop_last=False)
        loss_sum=0.;n=0
        for bx,by in loader:
            bx,by=bx.to(device),by.to(device)
            self.optimizer.zero_grad()
            logits=self.model(bx).squeeze(-1)
            if logits.shape!=by.shape:raise ValueError('Wrong binary logit shape')
            loss=self.criterion(logits,by.float())
            loss_sum+=float(loss.detach())*len(by);n+=len(by)
            objective=loss+self._penalty()
            if not torch.isfinite(objective):raise FloatingPointError('Nonfinite objective')
            objective.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):
                raise FloatingPointError('Nonfinite gradient')
            self.optimizer.step();self.global_step+=1
            if self.per_batch:extra=self._feedback()
        if any(not torch.isfinite(p).all() for p in self.model.parameters()):raise FloatingPointError('Nonfinite weights')
        if not self.per_batch:extra=self._feedback()
        self.completed_epochs+=1;self.in_epoch=False
        return dict(epoch=self.completed_epochs-1,completed_epochs=self.completed_epochs,global_step=self.global_step,
                    supervised_loss=loss_sum/n,optimizer=type(self.optimizer).__name__,prox_count=self.prox_count,**extra)


def check_initial(initial,reference):
    if initial['model']['spec']!=reference['model']['spec']:raise ValueError('Model specification differs')
    for name,value in initial['model']['state_dict'].items():
        torch.testing.assert_close(value,reference['model']['state_dict'][name],rtol=0,atol=0)
    for name in ('z','u'):
        torch.testing.assert_close(initial['algorithm_state']['payload'][name],reference['algorithm_state']['payload'][name],rtol=0,atol=0)
    if initial['optimizers']['neural']['state_dict']!=reference['optimizers']['neural']['state_dict']:
        raise ValueError('Initial optimizer differs')
    return dict(model_parameters_exact=True,z_u_exact=True,initial_optimizer_exact=True)


def replay_indices(count):
    # Fixed before outcomes. Every recurrence/certificate is checked; independent
    # solver replays cover 129 uniformly spaced updates including both endpoints.
    return np.unique(np.linspace(0,count-1,min(count,129),dtype=int))


def audit_run(directory,job,*,replay=True):
    d=Path(directory)
    initial=torch.load(d/'initial.pt',map_location='cpu',weights_only=False)
    final=torch.load(d/'final.pt',map_location='cpu',weights_only=False)
    cfg=json.loads((d/'package_config.json').read_text())
    rows=[json.loads(s) for s in (d/'history.jsonl').read_text().splitlines()]
    trace=np.load(d/'feedback.npy',mmap_mode='r',allow_pickle=False)
    count=job['updates'] if job['per_batch'] else job['epochs']
    if trace.shape!=(count,4,job['p']) or trace.dtype!=np.float32 or not np.isfinite(trace).all():
        raise ValueError('Invalid feedback trace')
    cert=json.loads((d/'feedback_certificates.json').read_text())
    wanted_steps=list(range(1,job['updates']+1)) if job['per_batch'] else list(range(job['batch_count'],job['updates']+1,job['batch_count']))
    if len(cert)!=count or [r['step'] for r in cert]!=wanted_steps or any(r['certified'] is not True for r in cert):
        raise ValueError('Missing feedback certificate or wrong timing')
    if len(rows)!=job['epochs']:raise ValueError('Incomplete history')
    for state,ne,ns,nq in ((initial,0,0,0),(final,job['epochs'],job['updates'],count)):
        audit_tools._finite(state,'state')
        if state['progress']!=dict(completed_epochs=ne,update_counts=dict(neural=ns,prox=nq,dual=nq),
                                  boundary='before_training' if ne==0 else 'epoch_end_after_all_updates'):
            raise ValueError('Update counters differ')
        if state['algorithm_state']['algorithm_id']!=UpdateADMM.algorithm_id:raise ValueError('Wrong algorithm identity')
        if state['components']!=dict(update_policy=dict(switch_epoch=job['switch_epoch'],per_batch=job['per_batch'])):
            raise ValueError('Wrong policy identity')
    initial_g,_=audit_tools._geometry(initial['model'],required=True,runtime_device=job['device'])
    final_g,_=audit_tools._geometry(final['model'],required=True,runtime_device=job['device'])
    np.testing.assert_array_equal(initial_g.cpu().numpy(),initial['algorithm_state']['payload']['z'].numpy())
    np.testing.assert_array_equal(initial['algorithm_state']['payload']['u'].numpy(),np.zeros(job['p'],np.float32))
    g,z,u,v=(trace[:,i,:] for i in range(4))
    prev=np.concatenate((np.zeros((1,job['p']),np.float32),u[:-1]),axis=0)
    np.testing.assert_array_equal(v,g+prev)
    np.testing.assert_array_equal(u,prev+g-z)
    for epoch,row in enumerate(rows):
        pos=(epoch+1)*job['batch_count']-1 if job['per_batch'] else epoch
        opt='SGD' if job['switch_epoch'] is not None and epoch>=job['switch_epoch'] else 'Adam'
        if (row['epoch']!=epoch or row['completed_epochs']!=epoch+1 or row['global_step']!=(epoch+1)*job['batch_count']
            or row['optimizer']!=opt or row['prox_count']!=pos+1 or row['C']!=job['C'] or row['rho']!=job['rho']
            or row['prox']['lambda']!=job['C']/job['rho']):raise ValueError('Epoch policy differs')
        for k,key in enumerate(('g','z','u')):np.testing.assert_array_equal(np.asarray(row[key],np.float32),trace[pos,k])
        np.testing.assert_array_equal(np.asarray(row['prox']['center'],np.float32),trace[pos,3])
    np.testing.assert_array_equal(final_g.cpu().numpy(),g[-1])
    for key,k in (('z',1),('u',2)):np.testing.assert_array_equal(final['algorithm_state']['payload'][key].numpy(),trace[-1,k])
    audit_tools._optimizer(initial,0,cfg['training'])
    if job['switch_epoch'] is None:
        audit_tools._optimizer(final,job['updates'],cfg['training'])
        if (d/'optimizer_switch.pt').exists():raise ValueError('Unexpected optimizer reset')
    else:
        before,after=torch.load(d/'optimizer_switch.pt',map_location='cpu',weights_only=False)
        ns=job['switch_epoch']*job['batch_count']
        audit_tools._optimizer(before,ns,cfg['training'])
        if before['progress']['update_counts']['neural']!=ns or after['optimizers']['neural']['state_dict']['state']:
            raise ValueError('Wrong switch point or inherited SGD momentum')
        for name,value in before['model']['state_dict'].items():torch.testing.assert_close(value,after['model']['state_dict'][name],rtol=0,atol=0)
        for name in ('z','u'):torch.testing.assert_close(before['algorithm_state']['payload'][name],after['algorithm_state']['payload'][name],rtol=0,atol=0)
        opt=final['optimizers']['neural'];slots=opt['state_dict']['state']
        if opt['type']!='SGD' or opt['parameter_groups']!=initial['optimizers']['neural']['parameter_groups']:
            raise ValueError('Wrong final optimizer')
        indices=[]
        for group,layout in zip(opt['state_dict']['param_groups'],opt['parameter_groups']):
            if (group['lr']!=job['lr'] or group['momentum']!=.9 or group['dampening']!=0 or group['nesterov']
                or group['weight_decay']!=cfg['training']['optimizers']['neural']['weight_decay_by_role'][layout['role']]):
                raise ValueError('Wrong SGD settings')
            for idx,member in zip(group['params'],layout['parameters']):
                indices.append(idx);slot=slots[idx]
                if set(slot)!={'momentum_buffer'} or list(slot['momentum_buffer'].shape)!=member['shape']:
                    raise ValueError('Invalid momentum slots')
        if set(slots)!=set(indices):raise ValueError('Incomplete optimizer ownership')
    sampled=replay_indices(count)
    if replay:
        for i in sampled:
            zz,diagnostic=canonical_signed_ratio_prox(torch.from_numpy(v[i].copy()),job['C']/job['rho'])
            np.testing.assert_array_equal(zz.numpy(),z[i])
            if not diagnostic['certified']:raise ValueError('Uncertified replay')
    return dict(status='pass',neural_updates=job['updates'],feedback_updates=count,
                all_recurrences_checked=count,all_online_certificates_checked=count,
                independent_replay_indices=sampled.tolist(),independent_replay_scope='129 fixed evenly spaced updates; all if shorter',
                continuous_weights_z_u_at_switch=job['switch_epoch'] is not None)


def run_job(path,output,job,deadline,reference):
    output,reference=Path(output),Path(reference);output.mkdir(parents=True,exist_ok=False)
    start=time.time();epoch=-1;algorithm=None;trace=None
    def status(state,**extra):return dict(status=state,pid=os.getpid(),job_id=job['job_id'],completed_epochs=epoch+1,elapsed_seconds=time.time()-start,**extra)
    try:
        configure_runtime(dict(device=job['device'],profile='cpu_reference_v1' if job['device']=='cpu' else 'cuda_reference_v1'))
        x,y,ids,support,scale=preprocess(path,'affine',True)
        if len(y)!=job['n_train'] or len(ids)!=job['p']:raise ValueError('Input dimensions differ')
        cfg=config(path,output,job);model,init=build_initialized_model(cfg['model'],len(ids),device=job['device'])
        count=job['updates'] if job['per_batch'] else job['epochs']
        trace=np.lib.format.open_memmap(output/'feedback.npy',mode='w+',dtype=np.float32,shape=(count,4,job['p']))
        certificates=[]
        def record(step,row):
            if time.time()>=deadline:raise TimeoutError('Frozen work deadline reached')
            pos=len(certificates)
            trace[pos]=np.asarray([row['g'],row['z'],row['u'],row['prox']['center']],np.float32)
            certificates.append(dict(step=step,**row['prox']['diagnostics']))
        algorithm=UpdateADMM(model,cfg['algorithm'],cfg['training'],switch_epoch=job['switch_epoch'],per_batch=job['per_batch'],record=record)
        initial=algorithm.snapshot();ref_initial=torch.load(reference/'initial.pt',map_location='cpu',weights_only=False)
        pairing=check_initial(initial,ref_initial)
        write_json(output/'worker_config.json',dict(job=job,preprocessing=scale))
        write_json(output/'package_config.json',cfg);write_json(output/'initialization.json',init)
        write_json(output/'initial_pairing.json',pairing);torch.save(initial,output/'initial.pt')
        expected=json.loads((reference/'batch_orders.json').read_text());orders=[]
        ref_history=(reference/'history.jsonl').open(encoding='utf-8')
        try:
            for epoch in range(job['epochs']):
                if time.time()>=deadline:raise TimeoutError('Frozen work deadline reached')
                order,after=order_for_epoch(len(y),job['batch_size'],job['sampler_seed']+epoch)
                if digest(order)!=expected[epoch]:raise ValueError('Minibatch order differs')
                torch.manual_seed(job['sampler_seed']+epoch);row=algorithm.run_epoch(x,y)
                if job['switch_epoch'] is not None and epoch<job['switch_epoch']:
                    ref=json.loads(next(ref_history))
                    for key in ref:
                        if key in row and row[key]!=ref[key]:raise ValueError(f'Adam prefix differs: {key}')
                if algorithm.switch_states is not None and not (output/'optimizer_switch.pt').exists():
                    torch.save(algorithm.switch_states,output/'optimizer_switch.pt')
                with (output/'history.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,allow_nan=False)+'\n')
                if digest(torch.get_rng_state())!=after:raise ValueError('Unexpected CPU randomness')
                orders.append(digest(order));write_json(output/'run_status.json',status('running'))
        finally:ref_history.close()
        trace.flush();del trace;trace=None
        torch.save(algorithm.snapshot(),output/'final.pt')
        write_json(output/'feedback_certificates.json',certificates);write_json(output/'batch_orders.json',orders)
        write_json(output/'run_status.json',status('auditing'))
        audit=audit_run(output,job)
        scores=algorithm.target(model).detach().abs().cpu().numpy()
        result=status('complete_audited',input_sha256=job['input_sha256'],scores=scores.tolist(),original_feature_ids=ids.tolist(),
                      updates=job['updates'],audit=audit,readout='final_abs_effective_gate',evaluation=evaluate(scores,ids,support,current=True))
        write_json(output/'result.json',result)
        write_json(output/'completion.json',dict(job_id=job['job_id'],files={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in output.iterdir() if p.is_file() and p.name!='run_status.json'}))
        write_json(output/'run_status.json',result);return result
    except BaseException as error:
        if trace is not None:trace.flush()
        write_json(output/'run_status.json',status('failed',error=str(error),automatic_retry=False))
        (output/'failure_traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
        if algorithm is not None and not algorithm.in_epoch:torch.save(algorithm.snapshot(),output/'failure_state.pt')
        raise
