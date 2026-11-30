"""Experiment-local structural exchanges. No package or frozen-source mutation."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from deep_regularization.artifacts import capture_rng
from deep_regularization.models import build_initialized_model
from deep_regularization.runner import configure_runtime, write_json
from deep_regularization.solvers import canonical_signed_ratio_prox
from deep_regularization.training.common import clone_tree, parameter_groups
from experiments.deep_regularization import xor_components_worker as shared
from experiments.deep_regularization import xor_update_worker as existing
from experiments.deep_regularization.lassonet_zero_norm import stable_boundary_prox, _new_stats
from experiments.deep_regularization.xor_hierarchy import project_hierarchy


def array_hash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


class Ours(nn.Module):
    def __init__(self, job, path, output):
        super().__init__()
        cfg = existing.config(path, output, job)
        cfg['model']['params']['input_mode'] = 'square' if job['square'] else 'raw'
        self.base, self.init = build_initialized_model(cfg['model'], job['p'], device=job['device'])
        self.job, self.config = job, cfg
        self.mode = job['coordinates']
        if self.mode != 'factorized':
            with torch.no_grad():
                g = self.base.effective_gates().clone()
                s = self.base.gate.detach().clone()
                shape = (1,-1,1) if job['square'] else (1,-1)
                self.base.first_raw_weight.mul_(s.reshape(shape))
            if self.mode == 'independent':
                self.base.gate = nn.Parameter(g)
            else:
                del self.base.gate
        if job['outputs'] == 2:
            old = self.base.layers[-1]
            new = nn.Linear(old.in_features, 2, device=old.weight.device)
            with torch.no_grad():
                new.weight.copy_(torch.cat((-old.weight/2, old.weight/2)))
                new.bias.copy_(torch.cat((-old.bias/2, old.bias/2)))
            self.base.layers[-1] = new

    def blocks(self):
        w = self.base.first_raw_weight
        return w if w.ndim == 3 else w.unsqueeze(-1)

    def coordinate(self):
        if self.mode == 'factorized':
            return self.base.effective_gates()
        if self.mode == 'independent':
            return self.base.gate
        return torch.linalg.vector_norm(self.blocks(), dim=(0,2))

    def forward(self, x):
        if self.mode == 'factorized':
            out = self.base(x)
        else:
            raw = x[:,:,0] if x.ndim == 3 else x
            w = self.blocks()
            pre = F.linear(raw, w[:,:,0], self.base.first_bias)
            if self.job['square']:
                pre = pre + F.linear(x[:,:,1], w[:,:,1])
            out = self.base.layers(F.relu(pre))
        if self.job['skip']:
            raw = x[:,:,0] if x.ndim == 3 else x
            skip = (raw*self.coordinate()[None]).sum(1,keepdim=True)
            out = out + (torch.cat((-skip/2,skip/2),dim=1) if self.job['outputs']==2 else skip)
        return out

    @torch.no_grad()
    def project(self, stats):
        if not self.job['hierarchy']:
            return None
        if self.mode != 'independent':
            raise ValueError('Hierarchy requires independent selector coordinates')
        theta, w, diag = project_hierarchy(self.base.gate, self.blocks(), 10.)
        self.base.gate.copy_(theta)
        self.blocks().copy_(w)
        return diag


class Lasso(nn.Module):
    def __init__(self, job, path=None, output=None):
        super().__init__()
        from lassonet.model import LassoNet
        torch.manual_seed(job['seed'])
        self.base = LassoNet(job['p'], *job['hidden_dims'], 2, dropout=0.)
        self.job = job
        if job['square']:
            self.square_weight = nn.Parameter(torch.zeros_like(self.base.layers[0].weight))
        if job['outputs'] == 1:
            for name, old in (('output',self.base.layers[-1]),('skip',self.base.skip)):
                new = nn.Linear(old.in_features,1,bias=old.bias is not None)
                with torch.no_grad():
                    new.weight.copy_(old.weight[1:]-old.weight[:1])
                    if old.bias is not None:
                        new.bias.copy_(old.bias[1:]-old.bias[:1])
                if name == 'output': self.base.layers[-1] = new
                else: self.base.skip = new

    def blocks(self):
        raw = self.base.layers[0].weight
        return torch.stack((raw,self.square_weight),dim=2) if self.job['square'] else raw.unsqueeze(-1)

    @torch.no_grad()
    def set_blocks(self, w):
        self.base.layers[0].weight.copy_(w[:,:,0])
        if self.job['square']: self.square_weight.copy_(w[:,:,1])

    def coordinate(self):
        return torch.linalg.vector_norm(self.base.skip.weight, dim=0)

    def forward(self,x):
        if not self.job['square'] and self.job['skip']:
            return self.base(x)
        raw = x[:,:,0] if x.ndim==3 else x
        h = self.base.layers[0](raw)
        if self.job['square']: h = h+F.linear(x[:,:,1],self.square_weight)
        h = F.relu(h)
        for i,layer in enumerate(self.base.layers[1:]):
            h=layer(h)
            if i<len(self.base.layers)-2: h=F.relu(h)
        return h+self.base.skip(raw)*(1. if self.job['skip'] else 0.)

    @torch.no_grad()
    def prox(self, coefficient, stats):
        beta = self.base.skip.weight
        if self.job['hierarchy']:
            w = self.blocks()
            flat = w.permute(0,2,1).reshape(-1,self.job['p'])
            b,new = stable_boundary_prox(beta,flat,lambda_=coefficient,lambda_bar=0.,M=10.,stats=stats)
            beta.copy_(b)
            self.set_blocks(new.reshape(w.shape[0],w.shape[2],w.shape[1]).permute(0,2,1))
        else:
            n=self.coordinate()
            ratio=torch.where(n>0,(n-coefficient).clamp_min(0)/n.clamp_min(torch.finfo(n.dtype).tiny),0.)
            beta.mul_(ratio)
        violation=float((self.blocks().abs().amax((0,2))-10*self.coordinate()).clamp_min(0).max()) if self.job['hierarchy'] else 0.
        if violation>2e-5: raise FloatingPointError('Lasso hierarchy infeasible')
        return dict(max_violation=violation, coefficient=coefficient)

    def project(self,stats):
        return self.prox(0.,stats) if self.job['hierarchy'] else None


def scalar_prox(v, alpha, penalty):
    if penalty == 'ratio':
        z, cert = canonical_signed_ratio_prox(v, alpha)
        if not cert['certified']: raise FloatingPointError('Uncertified scalar prox')
        return z, cert
    if penalty != 'l1': raise ValueError('Unknown regularizer')
    z=v.sign()*(v.abs()-alpha).clamp_min(0)
    return z, dict(certified=True, solver='signed_soft_threshold', coefficient=alpha)


def group_prox(v,alpha,penalty='ratio'):
    norms=torch.linalg.vector_norm(v,dim=(0,2))
    radii,cert=scalar_prox(norms,alpha,penalty)
    if torch.any(radii<0) or torch.any((norms==0)&(radii!=0)):
        raise FloatingPointError('Invalid group radii')
    scale=torch.where(norms>0,radii/norms.clamp_min(torch.finfo(norms.dtype).tiny),0.)
    z=v*scale[None,:,None]
    err=float((torch.linalg.vector_norm(z,dim=(0,2))-radii).abs().max())
    if err>2e-5*(1+float(radii.abs().max())):
        raise FloatingPointError('Group reconstruction differs')
    return z,cert,norms,radii,err


def coefficients(job):
    n,dense=job['epochs'],job['dense_epochs']
    sparse=np.repeat(np.asarray(job['lambdas']),job['epochs_per_point'])
    assert len(sparse)==n-dense
    if job['method']=='lassonet':
        values=np.r_[np.zeros(dense),sparse if job['schedule']=='path' else np.full(len(sparse),sparse.mean())]
    elif job['schedule']=='fixed': values=np.full(n,job['C'])
    else:
        values=np.r_[np.zeros(dense),sparse]
        values*=job['C']*n/values.sum()
    return values


def calibration(model,job):
    norm=float(torch.linalg.vector_norm(model.coordinate().detach()))
    if norm<=0: raise ValueError('Zero initial norm cannot calibrate penalties')
    factor=norm if job['method']=='lassonet' and job['penalty']=='ratio' else 1/norm if job['method']=='current' and job['penalty']=='l1' else 1.
    return dict(initial_coordinate_norm=norm,coefficient_factor=factor,
                policy='initial penalty value match only; no outcome calibration')


def make_optimizer(model,job):
    if job['method']=='current':
        groups,_=parameter_groups(model,{'network':0.,'gate':0.})
        cfg=model.config['training']['optimizers']['neural']
        return torch.optim.Adam(groups,lr=job['lr'],betas=tuple(cfg['betas']),eps=cfg['eps'],
            amsgrad=cfg['amsgrad'],maximize=cfg['maximize'],foreach=cfg['foreach'],
            capturable=cfg['capturable'],differentiable=cfg['differentiable'],fused=cfg['fused'])
    return torch.optim.Adam(model.parameters(),lr=job['lr'])


def run_job(path,output,job,deadline):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    start=time.time();epoch=-1;model=optimizer=None;z=u=None
    memmaps=[];samples=[];certs=[];projections=[];step=0;feedback_count=0
    def status(state,**kw):
        return dict(status=state,pid=os.getpid(),job_id=job['job_id'],completed_epochs=epoch+1,
                    elapsed_seconds=time.time()-start,**kw)
    try:
        configure_runtime(dict(device=job['device'],profile='cpu_reference_v1' if job['device']=='cpu' else 'cuda_reference_v1'))
        x,y,ids,support,scale=shared.preprocess(path,job['scaling'],job['square'])
        if x.shape[1]!=job['p'] or len(y)!=job['n_train']: raise ValueError('Input dimensions differ')
        model=(Ours if job['method']=='current' else Lasso)(job,path,output)
        optimizer=make_optimizer(model,job)
        cal=calibration(model,job);weights=coefficients(job)*cal['coefficient_factor']
        mode=job['delivery']
        if mode=='scalar_split':z=model.coordinate().detach().clone()
        if mode=='matrix_split':z=model.blocks().detach().clone()
        if z is not None:u=torch.zeros_like(z)
        write_json(output/'worker_config.json',dict(job=job,preprocessing=scale,calibration=cal,coefficients=weights.tolist()))
        torch.save(dict(model=clone_tree(model.state_dict()),optimizer=clone_tree(optimizer.state_dict()),
                        z=clone_tree(z),u=clone_tree(u),rng=capture_rng()),output/'initial.pt')
        with torch.no_grad():
            init_logits=model(x[:16].to(job['device'])).detach().cpu()
        torch.save(init_logits,output/'initial_logits.pt')
        values=np.lib.format.open_memmap(output/'epoch_scores.npy',mode='w+',dtype=np.float32,shape=(job['epochs'],job['p']))
        memmaps.append(values)
        count=job['updates']//job['interval'] if mode in ('scalar_split','matrix_split','direct') else 0
        trace=None
        if count:
            trace=np.lib.format.open_memmap(output/'prox_trace.npy',mode='w+',dtype=np.float32,shape=(count,4,job['p']))
            memmaps.append(trace)
        selected=set(np.unique(np.linspace(1,max(count,job['updates']),min(129,max(count,job['updates'])),dtype=int)))
        projection_steps=set(np.unique(np.linspace(1,job['updates'],min(129,job['updates']),dtype=int)))
        stats=_new_stats();orders=[];history=[];removed=np.zeros(job['p'],np.int64);last=np.zeros(job['p'],np.float32)
        for epoch in range(job['epochs']):
            if time.time()>=deadline:raise TimeoutError('Frozen work deadline reached')
            if job['optimizer']=='switch' and epoch==job['dense_epochs']:
                before=clone_tree(optimizer.state_dict())
                groups,_=parameter_groups(model,{'network':0.,'gate':0.}) if job['method']=='current' else (model.parameters(),None)
                optimizer=torch.optim.SGD(groups,lr=job['lr'],momentum=.9,foreach=False)
                torch.save(dict(before=before,after=clone_tree(optimizer.state_dict()),step=step),output/'optimizer_switch.pt')
            order,after=shared.order_for_epoch(len(y),job['batch_size'],job['sampler_seed']+epoch)
            torch.manual_seed(job['sampler_seed']+epoch)
            loader=DataLoader(TensorDataset(x,y,torch.arange(len(y))),batch_size=job['batch_size'],shuffle=True,num_workers=0)
            actual=[];epoch_projection=[];epoch_calls=0
            for bx,by,ix in loader:
                if time.time()>=deadline:raise TimeoutError('Frozen work deadline reached')
                bx,by=bx.to(job['device']),by.to(job['device'])
                optimizer.zero_grad()
                logits=model(bx)
                loss=F.binary_cross_entropy_with_logits(logits.squeeze(1),by.float()) if job['outputs']==1 else F.cross_entropy(logits,by.long())
                if z is not None:
                    target=model.coordinate() if mode=='scalar_split' else model.blocks()
                    loss=loss+job['rho']/2*((target-z.detach()+u.detach())**2).sum()
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite objective')
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('Nonfinite gradient')
                optimizer.step();step+=1;actual.append(ix)
                with torch.no_grad():
                    if mode=='joint':
                        sample=None
                        if step in projection_steps:
                            sample=dict(kind='joint',step=step,alpha=float(weights[epoch])*job['lr'],
                                before_blocks=clone_tree(model.blocks()),before_selector=clone_tree(model.base.skip.weight))
                        diag=model.prox(float(weights[epoch])*job['lr'],stats)
                        epoch_projection.append(diag);epoch_calls+=1
                        if sample is not None:
                            sample.update(after_blocks=clone_tree(model.blocks()),after_selector=clone_tree(model.base.skip.weight))
                            samples.append(sample)
                    elif job['hierarchy']:
                        sample=None
                        if step in projection_steps:
                            sample=dict(kind='projection',step=step,before_blocks=clone_tree(model.blocks()),
                                        before_selector=clone_tree(model.base.gate if job['method']=='current' else model.base.skip.weight))
                        diag=model.project(stats);epoch_projection.append(diag)
                        if sample is not None:
                            sample.update(after_blocks=clone_tree(model.blocks()),after_selector=clone_tree(model.base.gate if job['method']=='current' else model.base.skip.weight))
                            samples.append(sample)
                    if mode!='joint' and step%job['interval']==0:
                        feedback_count+=1;alpha=float(weights[epoch])*(job['lr'] if mode=='direct' else 1/job['rho'])
                        sample=None
                        if mode=='scalar_split':
                            g=model.coordinate().detach();prev=u.clone();center=g+prev
                            z,cert=scalar_prox(center,alpha,job['penalty']);u=prev+g-z
                            trace[feedback_count-1]=np.asarray([g.cpu(),z.cpu(),u.cpu(),center.cpu()])
                        else:
                            b=model.blocks().detach();prev=torch.zeros_like(b) if mode=='direct' else u.clone()
                            center=b+prev
                            new,cert,norms,radii,err=group_prox(center,alpha,job['penalty'])
                            if feedback_count in selected:
                                sample=dict(kind=mode,feedback=feedback_count,step=step,alpha=alpha,before=clone_tree(b),previous_u=clone_tree(prev),center=clone_tree(center),after_z=clone_tree(new))
                            if mode=='direct':
                                b.copy_(new)
                                residual=torch.zeros_like(new)
                            else:
                                z=new;u=prev+b-z;residual=u
                            trace[feedback_count-1]=np.asarray([norms.cpu(),radii.cpu(),torch.linalg.vector_norm(residual,dim=(0,2)).cpu(),torch.linalg.vector_norm(b,dim=(0,2)).cpu()])
                            cert=dict(cert,group_reconstruction_error=err,dual_recursion_exact=True)
                            if sample is not None:
                                sample['after_u']=clone_tree(residual);samples.append(sample)
                        if u is not None and not torch.isfinite(u).all():raise FloatingPointError('Nonfinite dual')
                        certs.append(dict(step=step,alpha=alpha,**cert));epoch_calls+=1
                if any(not torch.isfinite(p).all() for p in model.parameters()):raise FloatingPointError('Nonfinite parameters')
            if shared.digest(torch.cat(actual))!=shared.digest(order) or shared.digest(torch.get_rng_state())!=after:
                raise ValueError('Paired minibatches or RNG differ')
            orders.append(shared.digest(order))
            norm=model.coordinate().detach().abs().cpu().numpy();values[epoch]=norm
            sparse=epoch-job['dense_epochs']
            if sparse>=0 and (sparse+1)%job['epochs_per_point']==0:
                point=sparse//job['epochs_per_point'];removed[(removed==0)&(norm==0)]=point+1
                if np.any(norm):last=norm.copy()
            row=dict(epoch=epoch,updates=step,coefficient=float(weights[epoch]),optimizer=type(optimizer).__name__,
                     operations=epoch_calls,projection_calls=len(epoch_projection),
                     max_violation=max((d['max_violation'] for d in epoch_projection),default=0.),
                     changed_columns=sum(d.get('changed_columns',0) for d in epoch_projection))
            history.append(row)
            write_json(output/'run_status.json',status('running',updates=step))
        for m in memmaps:m.flush()
        write_json(output/'batch_orders.json',orders);write_json(output/'history.json',history)
        write_json(output/'certificates.json',certs);write_json(output/'guard.json',stats)
        torch.save(samples,output/'samples.pt')
        torch.save(dict(model=clone_tree(model.state_dict()),optimizer=clone_tree(optimizer.state_dict()),z=clone_tree(z),u=clone_tree(u),rng=capture_rng(),updates=step),output/'final.pt')
        scores=values[-1].copy() if job['method']=='current' else np.where(removed==0,len(job['lambdas'])+1,removed)
        result=status('complete_audited',updates=step,origin='new',input_sha256=job['input_sha256'],
                      scores=scores.tolist(),original_feature_ids=ids.tolist(),
                      evaluation=shared.evaluate(scores,ids,support,current=job['method']=='current'),
                      final_norm=shared.evaluate(values[-1],ids,support,current=True),
                      last_nonempty_norm=shared.evaluate(last,ids,support,current=True),
                      last_nonempty_scores=last.tolist(),guard_activations=stats['fallback_calls'],
                      censored_features=int((removed==0).sum()),feedback_operations=feedback_count)
        write_json(output/'result.json',result)
        audit=audit_run(output,job,replay=True);result['audit']=audit
        write_json(output/'result.json',result)
        write_json(output/'completion.json',dict(job_id=job['job_id'],files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file() and p.name!='run_status.json'}))
        write_json(output/'run_status.json',result)
        return result
    except BaseException as error:
        for m in memmaps:m.flush()
        if model is not None:
            torch.save(dict(model=clone_tree(model.state_dict()),optimizer=clone_tree(optimizer.state_dict()) if optimizer else None,z=clone_tree(z),u=clone_tree(u),rng=capture_rng(),updates=step),output/'failure.pt')
        write_json(output/'failure_certificates.json',certs)
        torch.save(samples,output/'failure_samples.pt')
        (output/'failure_traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
        write_json(output/'run_status.json',status('failed',error=str(error),automatic_retry=False))
        raise


def audit_run(folder,job,replay=False):
    folder=Path(folder)
    read=lambda name:json.loads((folder/name).read_text())
    cfg=read('worker_config.json');rows=read('history.json');certs=read('certificates.json')
    if cfg['job']!=job or len(rows)!=job['epochs']:raise ValueError('Wrong saved job or history length')
    weights=coefficients(job)*cfg['calibration']['coefficient_factor']
    mode=job['delivery'];count=0 if mode=='joint' else job['updates']//job['interval']
    if len(certs)!=count:raise ValueError('Incomplete proximal certificates')
    for i,row in enumerate(rows):
        opt='SGD' if job['optimizer']=='switch' and i>=job['dense_epochs'] else 'Adam'
        expected_calls=job['batch_count'] if mode=='joint' else job['batch_count']//job['interval']
        expected_projection=job['batch_count'] if mode=='joint' or job['hierarchy'] else 0
        if (row['epoch']!=i or row['updates']!=(i+1)*job['batch_count'] or row['coefficient']!=weights[i] or row['optimizer']!=opt or row['max_violation']>2e-5 or row['operations']!=expected_calls or row['projection_calls']!=expected_projection):
            raise ValueError('Training policy or projection differs')
    for i,c in enumerate(certs):
        step=(i+1)*job['interval'];epoch=(step-1)//job['batch_count']
        alpha=float(weights[epoch])*(job['lr'] if mode=='direct' else 1/job['rho'])
        if c['step']!=step or c['alpha']!=alpha or c['certified'] is not True:raise ValueError('Invalid proximal certificate')
    selected=np.unique(np.linspace(0,max(count-1,0),min(count,129),dtype=int))
    if count:
        t=np.load(folder/'prox_trace.npy',mmap_mode='r')
        if t.shape!=(count,4,job['p']) or not np.isfinite(t).all():raise ValueError('Invalid saved prox trace')
        if mode=='scalar_split':
            prev=np.concatenate((np.zeros((1,job['p']),np.float32),t[:-1,2]),axis=0)
            np.testing.assert_array_equal(t[:,3],t[:,0]+prev)
            np.testing.assert_array_equal(t[:,2],prev+t[:,0]-t[:,1])
        if replay:
            for i in selected:
                center=t[i,3] if mode=='scalar_split' else t[i,0]
                z,_=scalar_prox(torch.from_numpy(center.copy()),certs[i]['alpha'],job['penalty'])
                np.testing.assert_allclose(z.numpy(),t[i,1],rtol=2e-5,atol=2e-6)
    samples=torch.load(folder/'samples.pt',map_location='cpu',weights_only=False)
    for s in samples:
        if s['kind'] in ('projection','joint'):
            beta=s['after_selector'];w=s['after_blocks']
            radius=beta.abs() if beta.ndim==1 else torch.linalg.vector_norm(beta,dim=0)
            if job['hierarchy'] and float((w.abs().amax((0,2))-10*radius).clamp_min(0).max())>2e-5:raise ValueError('Sampled projection infeasible')
            if replay:
                if beta.ndim==1:
                    b,a,_=project_hierarchy(s['before_selector'],s['before_blocks'],10.)
                elif job['hierarchy']:
                    w0=s['before_blocks'];flat=w0.permute(0,2,1).reshape(-1,job['p'])
                    b,a=stable_boundary_prox(s['before_selector'],flat,lambda_=s.get('alpha',0.),lambda_bar=0.,M=10.)
                    a=a.reshape(w0.shape[0],w0.shape[2],w0.shape[1]).permute(0,2,1)
                else:
                    b=s['before_selector'].clone();n=torch.linalg.vector_norm(b,dim=0)
                    b.mul_(torch.where(n>0,(n-s['alpha']).clamp_min(0)/n.clamp_min(torch.finfo(n.dtype).tiny),0.))
                    a=s['before_blocks']
                torch.testing.assert_close(b,beta,rtol=2e-5,atol=2e-6);torch.testing.assert_close(a,w,rtol=2e-5,atol=2e-6)
        else:
            torch.testing.assert_close(s['center'],s['before']+s['previous_u'],rtol=0,atol=0)
            if s['kind']=='matrix_split':torch.testing.assert_close(s['after_u'],s['previous_u']+s['before']-s['after_z'],rtol=0,atol=0)
            if replay:
                z,*_=group_prox(s['center'],s['alpha'],job['penalty'])
                torch.testing.assert_close(z,s['after_z'],rtol=2e-5,atol=2e-6)
    final=torch.load(folder/'final.pt',map_location='cpu',weights_only=False)
    if final['updates']!=job['updates']:raise ValueError('Incomplete training')
    return dict(scalar_recurrences=count if mode=='scalar_split' else 0,certificates=count,
                sampled_block_updates=len(samples),expected_independent_replays=len(selected))
