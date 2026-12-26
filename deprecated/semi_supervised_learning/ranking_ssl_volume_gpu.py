"""Paired 2048-D, single-generation SSL volume study. Defaults to CPU preparation."""
import argparse
from copy import deepcopy
import ctypes
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import torch  # Workstation native runtime order.
import numpy as np
from torch.nn import functional as F

from studies.feature_ranking import admm_lr_flow_core as core
from studies.feature_ranking import compare_discrete_label_gpu as shared
from . import ranking_xy_bootstrap_gpu as old
from .bootstrap_xy_cpu import RetainedX
from studies.feature_ranking.check_flow_fisher_init import flow_penalties
from studies.feature_ranking.ranking_seed_sweep import generate_cases
from studies.feature_ranking.prepare_discrete_label_comparison import fingerprint
from src.deep_regularization.discrete_label_flow import CategoricalLabelEndpoint
from .ssl_labels import flow_class_probabilities,confidence_targets,masked_pseudo_ce,strong_view

DIMENSION=2048
BATCH='deep-ssl-volume-2048-20261224-v5'
OWNER=old.OWNER
CONDITIONS=('flow_real','flow_replay','flow_raw4','flow_raw16','flow_ssl4','flow_ssl16','ce_real','ce_fix16')
STEPS=6000
VIEW_NOISE=None
SOURCE_FILES=list(dict.fromkeys([Path(__file__),Path('deprecated/semi_supervised_learning/ssl_labels.py'),*old.SOURCE_FILES]))
read,write,sha,save_state=old.read,old.write,old.file_hash,old.save_state


def family(name):return 'ce' if name.startswith('ce_') else 'flow'


def multiplier(name):return 16 if name.endswith('16') else 4 if name.endswith('4') else 0


def prox_due(step):return step%32==0 or step==STEPS


@torch.no_grad()
def penalty_grid(model):return flow_penalties(model).tolist()


def fill_view_noise(storage,offset):
    rng=torch.Generator(device=storage.device).manual_seed(8800+offset)
    return storage.normal_(generator=rng)


def noise_storage_check(output):
    storage=torch.empty((2000,256,DIMENSION),device='cuda')
    checks=[]
    for offset in (0,2000,4000):
        expected=torch.randn(storage.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(8800+offset))
        fill_view_noise(storage,offset)
        assert torch.equal(storage,expected),'Reusable view noise differs from original full random draw'
        checks.append(dict(offset=offset,bitwise_equal=True));del expected;gc.collect();torch.cuda.empty_cache()
    write(output/'cuda-noise-storage.json',dict(passed=True,shape=list(storage.shape),checks=checks,
        semantics='same dtype, shape, generator seeds and values; fixed buffer reused only after synchronized segments'))
    return storage


def nested_aux(pool,rows,name):
    size=multiplier(name)*rows
    if size<1 or size>len(pool['x']):raise ValueError('Requested volume is outside the generated pool')
    labels=pool['condition_y'] if 'raw' in name else pool['flow_labels']
    weights=pool['flow_mask'][:size] if 'ssl' in name else torch.ones(size,device=pool['x'].device)
    return pool['x'][:size],labels[:size],weights,pool['feature_std']


@torch.no_grad()
def x_only_evaluation(model,x,y,name,std):
    """Post-selection diagnostics only; neither real Y nor outer errors select C."""
    def probability(values):
        if family(name)=='flow':return flow_class_probabilities(model,values,steps=32,batch_size=128)
        blocks=[]
        for block in values.split(128):
            p=torch.stack([model.direct_logits(block,block.new_full((len(block),1),t)).softmax(-1)
                           for t in (0.,.25,.5,.75)]).mean(0)
            blocks.append(p)
        return torch.cat(blocks)
    p=probability(x);conf,label=p.max(-1)
    noise=torch.randn(x.shape,generator=torch.Generator().manual_seed(287)).to(x)
    strong=probability(strong_view(x,std,noise))
    accepted=conf>=.95
    return dict(rows=len(x),accuracy=float((label==y).float().mean()),
        nll=float(-p.gather(1,y[:,None]).clamp_min(1e-8).log().mean()),
        brier=float((p-F.one_hot(y,2)).square().sum(-1).mean()),
        confidence_mean=float(conf.mean()),accepted=int(accepted.sum()),
        accepted_correct=int(((label==y)&accepted).sum()),
        view_label_agreement=float((strong.argmax(-1)==label).float().mean()))


def prepare(args):
    args.output.mkdir(parents=True,exist_ok=True)
    contract=dict(version=1,dimension=DIMENSION,seeds=[0,1,2],folds=list(range(6)),tasks=['ring','xor'],
        conditions=list(CONDITIONS),x_warmup=1500,y_warmup=3000,y_steps=STEPS,x_conditional_steps=500,
        batch=256,aux_weight=.25,tau=.95,strong_scale=.02,sampling_steps=32,volumes=[0,4,16],
        rho=core.RHO,prox_interval=32,score='A*abs(g)',extra_observed_x=0,
        selection='minimum final real native inner loss, per objective family; no truth',
        final_state='model/Z/u; warm optimizer retained; no final-optimizer continuation guarantee',
        diagnostic_selection='X-only predictions evaluated only after native inner C selection',
        resources=dict(admission_max_utilization=args.admission_max_utilization),
        sources={str(p):sha(p) for p in SOURCE_FILES})
    if (args.output/'protocol.json').exists():assert read(args.output/'protocol.json')==contract,'Use a fresh output after a source change'
    else:write(args.output/'protocol.json',contract)
    dest=args.output/'cases';dest.mkdir(exist_ok=True);cells=[]
    for seed in (0,1,2):
        for task,index in (('ring',1),('xor',0)):
            stock=(2*np.random.default_rng(np.random.SeedSequence([seed,512,index])).random((1000,1536))-1).astype(np.float32)
            data=list(generate_cases(seed,task,512)) if seed else None
            for fold in range(6):
                if seed==0:
                    prior=read(args.reference/f'{task}-2048-fold{fold}'/'contract.json')['metadata']
                    source=Path(prior['source_512']);assert sha(source)==prior['source_sha256']
                    with np.load(source,allow_pickle=False) as d:item={k:d[k].copy() for k in d.files}
                    permutation=np.asarray(prior['permutation'])
                else:
                    item=data[fold]
                    permutation=np.random.default_rng(np.random.SeedSequence([seed,2048,fold,index,1219])).permutation(2048)
                    prior_path=args.duration_reference/f'seed{seed}-{task}-2048-fold{fold}'/'discrete_posterior_ce.json'
                    prior=read(prior_path)['metadata'] if prior_path.exists() else None
                raw=np.column_stack((item['x'].astype(np.float32),stock));y=item['y']
                order=np.random.default_rng(15).permutation(item['train'])
                parts=dict(train=order[128:],val=order[:128],test=item['test'])
                identity=dict(raw_x_sha256=fingerprint(raw),y_sha256=fingerprint(y),
                    split_sha256={k:fingerprint(v) for k,v in parts.items()})
                if prior:
                    assert all(identity[k]==prior[k] for k in identity),'Data differs from original 2048 study'
                    assert permutation.tolist()==prior['permutation']
                support=np.flatnonzero(permutation<2)
                path=dest/f'{task}-seed{seed}-fold{fold}.npz'
                content=dict(x=raw,y=y,permutation=permutation,support=support,**parts)
                if path.exists():
                    with np.load(path,allow_pickle=False) as d:assert all(np.array_equal(d[k],v) for k,v in content.items())
                else:np.savez_compressed(path,**content)
                assert not set(parts['train'])&set(parts['val']) and not (set(parts['train'])|set(parts['val']))&set(parts['test'])
                cells.append(dict(name=path.stem,task=task,seed=seed,fold=fold,path=str(path),sha256=sha(path),
                    rows={k:len(v) for k,v in parts.items()},identity=identity,matched_original=bool(prior)))
    write(args.output/'cells.json',cells)
    write(args.output/'readiness.json',dict(status='prepared',cases=len(cells),candidates=864,CUDA_initialized=False))
    return contract,cells


def acquire(args,contract):
    """Queue without CUDA, bind an actual unique process only after physical/ledger checks."""
    class Memory(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in
            ('total','available','page_total','page_available','virtual_total','virtual_available','extended')]
    stable=0
    while True:
        if (args.output/'STOP').exists():raise RuntimeError('Stopped before GPU allocation')
        assert all(sha(Path(p))==v for p,v in contract['sources'].items()),'Source changed while waiting'
        active=old.ledger(args,'ledger','status').get('active',[])
        if any(r['batch']==BATCH for r in active):raise RuntimeError('Own batch already registered; do not duplicate')
        status=dict(status='waiting_for_GPU',pid=os.getpid(),active=[r['batch'] for r in active])
        if not active:
            values=subprocess.run(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,check=True).stdout.decode().strip().splitlines()
            assert len(values)==1
            free,util=[float(v.strip()) for v in values[0].split(',')]
            m=Memory();m.length=ctypes.sizeof(m);assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            disk=shutil.disk_usage(args.output).free/2**30
            # About 40 GiB for all final states, pools and warm optimizers, plus 12 GiB margin.
            stable=stable+1 if free>=14000 and util<=args.admission_max_utilization and m.available>=8*2**30 and disk>=52 else 0
            status.update(free_MiB=free,utilization=util,RAM_GiB=m.available/2**30,disk_GiB=disk,stable=stable)
            if stable>=3:
                r=old.ledger(args,'ledger','reserve','--pool','local','--batch',BATCH,'--owner',OWNER,
                    '--note','User-authorized 2048D single-round SSL volume study; single worker',queue_ok=True)
                if r.get('decision')=='reserved':break
                stable=0
        else:stable=0
        write(args.output/'waiting.json',status);print(json.dumps(status),flush=True)
        if not args.wait_for_resource:raise RuntimeError('Resource admission not ready; no CUDA initialized')
        time.sleep(8 if not active else 20)
    info=old.ledger(args,'inspect','--pid',str(os.getpid()));job=info['process']['key']
    assert job.startswith(f'pid:{os.getpid()}@')
    receipt=old.ledger(args,'ledger','start','--batch',BATCH,'--owner',OWNER,'--job',job)
    write(args.output/'lease.json',dict(job=job,pid=os.getpid(),start=receipt,inspect=info));return job


def retained_x(base,x,vx):
    captured={}
    def keep(module,_):
        if module[-1].out_features==DIMENSION:captured['head']=module[-1]
    handle=base.endpoint.register_forward_pre_hook(keep)
    try:report=core.pretrain_x(base,x,vx)
    finally:handle.remove()
    assert 'head' in captured
    model=RetainedX(base,x.var(unbiased=False)).cuda();model.network.endpoint[-1]=deepcopy(captured['head'])
    return model,report


def train_x_once(model,x,y):
    opt=core.cuda_optimizer(model.parameters());rng=torch.Generator(device='cuda').manual_seed(901)
    rows=torch.randint(len(x),(500,256),generator=rng,device='cuda')
    times=torch.rand((500,256,1),generator=rng,device='cuda')
    noises=torch.randn((500,256,DIMENSION),generator=rng,device='cuda')
    sk=x.new_tensor([-2.5,-1.5,-.65,0.,.65,1.5,2.5]);tk=x.new_tensor([0.,1/3,2/3,1.])
    def backward(i):
        ids=rows[i].reshape(256);t=times[i].reshape(256,1);target=x[ids]
        pred=old.graph_x_prediction(model,torch.lerp(noises[i].reshape_as(target),target,t),t,y[ids].float()*2-1,sk,tk)
        loss=(pred-target).square().mean();opt.zero_grad(set_to_none=False);loss.backward();return loss
    return old.graph_updates(backward,opt,500,lambda _:None)


@torch.no_grad()
def create_pool(xmodel,teacher,x,y):
    n=16*len(x);rng=torch.Generator(device='cuda').manual_seed(810)
    label_rng=torch.Generator().manual_seed(811)
    condition=y[torch.randint(len(y),(n,),generator=label_rng).to(y.device)]
    values=x.new_empty((n,DIMENSION))
    for start in range(0,n,128):
        labels=condition[start:start+128]
        z=torch.randn((len(labels),DIMENSION),generator=rng,device='cuda')
        for k in range(32):
            t=z.new_full((len(z),1),k/32);clean=xmodel(z,t,labels.float()*2-1)
            z=z+(clean-z)/(32-k)
        if not torch.isfinite(z).all():raise FloatingPointError('Invalid generated X')
        values[start:start+len(z)]=z
    probs=flow_class_probabilities(teacher,values,steps=32,batch_size=128)
    labels,mask=confidence_targets(probs)
    return dict(x=values,condition_y=condition,flow_probabilities=probs,flow_labels=labels,flow_mask=mask,
                feature_std=x.std(0).clamp_min(1e-6))


def train_segment(model,opt,paths,x,z,u,c,offset,name,aux=None):
    """A 2000-step segment with global 32-step Z cadence and no boundary extra update."""
    rows,times,targets,epsilon,state,mask=[v[offset:offset+2000] for v in paths]
    real_spatial=shared.spatial(x);real_temporal=core.temporal_basis(times)
    kind='direct_ce' if family(name)=='ce' else 'discrete_posterior_ce'
    dynamic=name=='ce_fix16';strong=('ssl' in name or dynamic)
    accepted=x.new_zeros(256);pseudo=torch.zeros(256,dtype=torch.long,device=x.device)
    if aux is not None:
        sx,sy,weights,std=aux
        ap=shared.draw_paths(sy,2000,DIMENSION,193+offset//2000,0.)
        ar,at,ay,ae,ast,am=ap;atm=core.temporal_basis(at)
        asp=shared.spatial(sx) if not strong or dynamic else None
        count=torch.zeros(len(sx),dtype=torch.long,device=x.device)
        class_count=torch.zeros(2,dtype=torch.long,device=x.device)
        visits=torch.bincount(ar.flatten(),minlength=len(sx))
        if strong:
            gc.collect();torch.cuda.empty_cache()
            assert VIEW_NOISE is not None and VIEW_NOISE.shape==(2000,256,DIMENSION)
            noise=fill_view_noise(VIEW_NOISE,offset)
            sk=x.new_tensor([-2.5,-1.5,-.65,0.,.65,1.5,2.5])
    def backward(i):
        ids=rows[i].reshape(256);t=times[i].reshape(256,1)
        basis=(real_spatial[ids,...,None]*real_temporal[i].reshape(256,1,1,4)).flatten(-2)
        loss=shared.endpoint_loss(model,kind,basis,t,targets[i].reshape(256),epsilon[i].reshape(256,1),state[i].reshape(256),mask[i].reshape(DIMENSION))
        if aux is not None:
            ids=ar[i].reshape(256);t=at[i].reshape(256,1);temp=atm[i].reshape(256,1,1,4)
            if dynamic:
                with torch.no_grad():
                    wb=(asp[ids,...,None]*temp).flatten(-2)
                    condition=(wb*model.gate[:,None]).flatten(1)
                    logits=model.backbone.endpoint(torch.cat((condition,model.backbone.time(t),torch.zeros_like(t)),1))
                    labels,w=confidence_targets(logits.softmax(-1),validate=False)
                    accepted.copy_(w);pseudo.copy_(labels)
            else:labels=ay[i].reshape(256);w=weights[ids]
            if strong:
                perturbed=strong_view(sx[ids],std,noise[i].reshape(256,DIMENSION))
                sp=torch.cat(((-(perturbed[...,None]-sk).square()/.65).exp(),perturbed[...,None]),-1)
            else:sp=asp[ids]
            ab=(sp[...,None]*temp).flatten(-2)
            packed=(ab*model.gate[:,None]).flatten(1)
            slot=torch.zeros_like(t) if kind=='direct_ce' else model.label_codes[ast[i].reshape(256)]
            logits=model.backbone.endpoint(torch.cat((packed,model.backbone.time(t),slot),1))
            loss=loss+.25*masked_pseudo_ce(logits,labels,w)
        loss=loss+.5*core.RHO*(model.gate-z+u).square().sum()
        opt.zero_grad(set_to_none=False);loss.backward();return loss
    updates=[0]
    def after(step):
        k=offset+step
        if prox_due(k):core.update_ratio_admm(model,z,u,c);updates[0]+=1
        if dynamic:
            count.index_add_(0,ar[step-1],accepted.long());class_count.index_add_(0,pseudo,accepted.long())
    value=old.graph_updates(backward,opt,2000,after)
    stats=dict(visited_unique=0,accepted_unique=0,accepted_draws=0,total_draws=0,accepted_classes=[0,0])
    if aux is not None:
        if not dynamic:
            count=visits*weights.long();class_count=torch.bincount(sy,weights=count.double(),minlength=2).long()
        stats=dict(visited_unique=int((visits>0).sum()),accepted_unique=int((count>0).sum()),
            accepted_draws=int(count.sum()),total_draws=2000*256,accepted_classes=class_count.tolist(),
            visit_counts=visits.cpu(),accept_counts=count.cpu())
    return value,updates[0],stats


def conformance(args,cell):
    path=args.output/'cuda-conformance.json'
    if path.exists():assert read(path)['passed'];return
    with np.load(cell['path'],allow_pickle=False) as d:
        x=torch.tensor(d['x'][:,d['permutation']],device='cuda',dtype=torch.float32)[d['train']]
        y=torch.tensor(d['y'],device='cuda',dtype=torch.long)[d['train']]
    torch.manual_seed(81);base=core.ConditionalLabelEndpoint(DIMENSION).cuda()
    a,b=deepcopy(base),deepcopy(base)
    core.pretrain_x(a,x,x[:128]);retained,_=retained_x(b,x,x[:128])
    xdelta=max(float((v-b.state_dict()[k]).abs().max()) for k,v in a.state_dict().items())
    for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],rtol=0,atol=0)
    # Retention must preserve the exact marginal X function at a missing Y condition.
    noise=torch.randn((4,DIMENSION),generator=torch.Generator().manual_seed(44)).cuda()
    times=x.new_full((4,1),.4)
    assert torch.isfinite(retained(noise,times)).all()
    del a,b,retained;gc.collect();torch.cuda.empty_cache()
    initial=CategoricalLabelEndpoint(base,2).cuda()
    checks=[]
    for fam,kind in (('flow','discrete_posterior_ce'),('ce','direct_ce')):
        a,b=deepcopy(initial),deepcopy(initial);oa,ob=core.cuda_optimizer(a.parameters()),core.cuda_optimizer(b.parameters())
        _,az,au=shared.train_segment(a,kind,x,y,oa,STEPS,seed=93,c=.001)
        z=b.gate.detach().clone();u=torch.zeros_like(z);paths=shared.draw_paths(y,STEPS,DIMENSION,93,0.);counts=[]
        for offset in (0,2000,4000):
            _,count,_=train_segment(b,ob,paths,x,z,u,.001,offset,fam+'_real');counts.append(count)
        delta=max(float((v-b.state_dict()[k]).abs().max()) for k,v in a.state_dict().items())
        for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(az,z,rtol=1e-5,atol=1e-6);torch.testing.assert_close(au,u,rtol=1e-5,atol=1e-6)
        assert counts==[62,63,63]
        checks.append(dict(family=fam,model_max_abs=delta,z_max_abs=float((az-z).abs().max()),u_max_abs=float((au-u).abs().max()),updates=counts))
        del a,b,oa,ob,paths;gc.collect();torch.cuda.empty_cache()
    write(path,dict(passed=True,checks=checks,x_retention_model_max_abs=xdelta,dimension=DIMENSION,
        scope='actual 1500-step X pretrain and full 6000-step original Y path'))


def run_cell(args,cell):
    folder=args.output/cell['name'];folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():return read(folder/'complete.json')
    assert sha(cell['path'])==cell['sha256']
    with np.load(cell['path'],allow_pickle=False) as d:
        raw=torch.tensor(d['x'][:,d['permutation']],device='cuda',dtype=torch.float32)
        labels=torch.tensor(d['y'],device='cuda',dtype=torch.long)
        x,vx,y,vy=raw[d['train']],raw[d['val']],labels[d['train']],labels[d['val']]
        support=torch.tensor(d['support'],device='cuda',dtype=torch.long)
    torch.manual_seed(cell['seed']);base=core.ConditionalLabelEndpoint(DIMENSION).cuda()
    args.phase=dict(cell=cell['name'],phase='warmup')
    if (folder/'warm.json').exists():
        info=read(folder/'warm.json');assert sha(folder/'warm.pt')==info['sha256']
        warm=torch.load(folder/'warm.pt',map_location='cuda',weights_only=False)
        xm=RetainedX(base,x.var(unbiased=False)).cuda();xm.load_state_dict(warm['x'])
    else:
        xm,xreport=retained_x(base,x,vx);initial=CategoricalLabelEndpoint(base,2,head_seed=177+cell['seed']).cuda()
        warm={}
        for fam,kind in (('flow','discrete_posterior_ce'),('ce','direct_ce')):
            model=deepcopy(initial);opt=core.cuda_optimizer(model.parameters())
            shared.train_segment(model,kind,x,y,opt,3000,seed=17,dropout=.5)
            warm[fam]=dict(model=deepcopy(model.state_dict()),optimizer=deepcopy(opt.state_dict()),
                readout=shared.readout(model,support),grid=penalty_grid(model))
            del model,opt
        xloss=train_x_once(xm,x,y);warm['x']=xm.state_dict()
        save_state(folder/'warm.pt',warm)
        write(folder/'warm.json',dict(sha256=sha(folder/'warm.pt'),x_pretrain=xreport,x_conditional_loss=xloss,
            initial_XY_states_independent=True))
        del initial
    paths=shared.draw_paths(y,STEPS,DIMENSION,93,0.)
    summaries=[];pool=None
    # Both real-only families precede SSL, so the Flow teacher is chosen using real data only.
    order=('flow_real','ce_real',*(n for n in CONDITIONS if n not in ('flow_real','ce_real')))
    for name in order:
        fam=family(name);kind='direct_ce' if fam=='ce' else 'discrete_posterior_ce'
        model=CategoricalLabelEndpoint(base,2,head_seed=177+cell['seed']).cuda();opt=core.cuda_optimizer(model.parameters())
        if name not in ('flow_real','ce_real','flow_replay') and pool is None:
            if (folder/'pool.json').exists():
                meta=read(folder/'pool.json');assert sha(folder/'pool.pt')==meta['sha256']
                pool=torch.load(folder/'pool.pt',map_location='cuda',weights_only=False)
            else:
                chosen=read(folder/'flow_real.json');record=read(folder/f"flow_real-c{chosen['c_index']}.json")
                teacher=deepcopy(model);teacher.load_state_dict(torch.load(folder/record['checkpoint'],map_location='cuda',weights_only=False)['model'])
                pool=create_pool(xm,teacher,x,y);save_state(folder/'pool.pt',pool)
                write(folder/'pool.json',dict(sha256=sha(folder/'pool.pt'),rows=len(pool['x']),dimension=DIMENSION,
                    teacher_checkpoint=record['checkpoint'],teacher_sha256=record['checkpoint_sha256'],
                    x_hash=old.parameter_hash(xm),accepted=int(pool['flow_mask'].sum()),
                    source='generated only; original labels retained separately',x=fingerprint(pool['x'].cpu().numpy())))
                del teacher
        aux=None
        if name=='flow_replay':aux=(x,y,torch.ones_like(y,dtype=x.dtype),x.std(0).clamp_min(1e-6))
        elif multiplier(name):
            aux=nested_aux(pool,len(x),name)
        results=[]
        for ci,c in enumerate(warm[fam]['grid']):
            dest=folder/f'{name}-c{ci}.json';args.phase=dict(cell=cell['name'],condition=name,c_index=ci,phase='candidate')
            if dest.exists():
                r=read(dest);assert sha(folder/r['checkpoint'])==r['checkpoint_sha256'];results.append(r);continue
            if (args.output/'STOP').exists():raise RuntimeError('Stopped at a saved candidate boundary')
            if shutil.disk_usage(args.output).free<12*2**30:raise RuntimeError('Less than 12 GiB disk margin; preserve output and stop')
            model.load_state_dict(warm[fam]['model']);opt.load_state_dict(deepcopy(warm[fam]['optimizer']))
            z=model.gate.detach().clone();u=torch.zeros_like(z);rounds=[dict(step=0,**warm[fam]['readout'])]
            updates=0;counts=[];elapsed=time.perf_counter();torch.cuda.reset_peak_memory_stats()
            for offset in (0,2000,4000):
                value,count,stats=train_segment(model,opt,paths,x,z,u,c,offset,name,aux);updates+=count
                count_arrays={k:stats.pop(k) for k in ('visit_counts','accept_counts') if k in stats}
                if count_arrays:counts.append(count_arrays)
                rounds.append(dict(step=offset+2000,objective=value,usage=stats,
                    validation_loss=shared.validation(model,kind,vx,vy),**shared.readout(model,support,z,u)))
            assert updates==188
            checkpoint=folder/f'{name}-c{ci}.pt'
            save_state(checkpoint,dict(model=model.state_dict(),z=z,u=u,c=c,step=6000))
            usage=dict(total_draws=0,accepted_draws=0,visited_unique=0,accepted_unique=0,accepted_classes=[0,0])
            if counts:
                visits=sum(v['visit_counts'] for v in counts);accepted=sum(v['accept_counts'] for v in counts)
                usage=dict(total_draws=int(visits.sum()),accepted_draws=int(accepted.sum()),visited_unique=int((visits>0).sum()),
                    accepted_unique=int((accepted>0).sum()),accepted_classes=[sum(row['usage']['accepted_classes'][k] for row in rounds[1:]) for k in (0,1)])
            r=dict(condition=name,family=fam,c_index=ci,c=c,rounds=rounds,z_updates=updates,usage=usage,
                validation_loss=rounds[-1]['validation_loss'],seconds=time.perf_counter()-elapsed,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                checkpoint=checkpoint.name,checkpoint_sha256=sha(checkpoint),pool_size=0 if aux is None else len(aux[0]))
            write(dest,r);results.append(r)
            print(json.dumps(dict(cell=cell['name'],condition=name,c=ci,seconds=r['seconds'],ranks=rounds[-1]['truth_ranks'],usage=usage)),flush=True)
        best=min(results,key=lambda v:v['validation_loss'])
        summary=dict(condition=name,c_index=best['c_index'],selected_c=best['c'],record=f"{name}-c{best['c_index']}.json")
        evaluation=folder/f'{name}-x-only.json'
        if not evaluation.exists():
            model.load_state_dict(torch.load(folder/best['checkpoint'],map_location='cuda',weights_only=False)['model'])
            with np.load(cell['path'],allow_pickle=False) as d:outer=d['test']
            std=x.std(0).clamp_min(1e-6)
            write(evaluation,dict(selected_checkpoint_sha256=best['checkpoint_sha256'],
                selection='diagnostic only, after C lock',inner=x_only_evaluation(model,vx,vy,name,std),
                outer=x_only_evaluation(model,raw[outer],labels[outer],name,std)))
        write(folder/f'{name}.json',summary);summaries.append(summary)
        del model,opt;gc.collect();torch.cuda.empty_cache()
    result=dict(cell=cell,conditions=summaries);write(folder/'complete.json',result);return result


def main():
    global VIEW_NOISE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path('.tmp/discrete-label-extended-20261219'))
    parser.add_argument('--duration-reference',type=Path,default=Path('.tmp/flow-seeds-duration-2048-20261219'))
    parser.add_argument('--workspace',type=Path)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--wait-for-resource',action='store_true')
    parser.add_argument('--admission-max-utilization',type=float,default=10.,help='At most 35 for verified desktop-only load; never overrides ledger ownership')
    args=parser.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if not 0<args.admission_max_utilization<=35:raise ValueError('Admission utilization must be in (0,35]')
    contract,cells=prepare(args)
    if not args.execute:print(json.dumps(dict(status='prepared_only',cases=len(cells),candidates=864)));return
    if args.workspace is None:raise ValueError('Actual compute workspace required before CUDA')
    job=acquire(args,contract);status='failed'
    try:
        if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
        torch.cuda.set_per_process_memory_fraction(.5)
        write(args.output/'device.json',dict(name=torch.cuda.get_device_name(),pid=os.getpid(),torch=str(torch.__version__),job=job))
        args.phase=dict(phase='CUDA_conformance');conformance(args,cells[0]);gc.collect();torch.cuda.empty_cache()
        args.phase=dict(phase='CUDA_view_noise_equivalence');VIEW_NOISE=noise_storage_check(args.output)
        results=[run_cell(args,c) for c in cells]
        write(args.output/'complete.json',dict(status='complete',cases=results));status='complete'
    except Exception as exc:
        value=dict(type=type(exc).__name__,detail=str(exc),pid=os.getpid(),phase=getattr(args,'phase',None))
        write(args.output/f'failure-{os.getpid()}.json',value);write(args.output/'failure.json',value);raise
    finally:
        torch.cuda.empty_cache();value=dict(status=status,job=job,pid=os.getpid())
        write(args.output/f'exit-{os.getpid()}.json',value);write(args.output/'exit.json',value)
        print(json.dumps(dict(**value,release='coordinator must verify actual process exit then release')),flush=True)


if __name__=='__main__':main()
