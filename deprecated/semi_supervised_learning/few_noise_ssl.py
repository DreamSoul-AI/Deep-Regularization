"""Matched small-label experiments, independent models batched only for GPU execution."""
import json
import math
import os
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from . import ssl_two_columns as s
from . import consistency_two_columns as cs
from .prepare_few_noise_ssl import PREP

INPUT_SHA = '1a0cf8941d8984608917b33f82acfb5980c0a162e7e3cdd3f814269e9438bad4'
CONDS = ((10,0),(5,0),(10,5),(5,5),(10,10),(5,10),(70,5),(70,10))
ARMS = ('plain','fix','soft','soft99','vat','mt','ema')


def inputs(root):
    manifest = root/PREP/'manifest.json'
    if s.sha(manifest) != INPUT_SHA or (s.STEPS,s.BATCH) != (1200,128):
        raise ValueError('Inputs or schedule changed')
    data = json.loads(manifest.read_text(encoding='utf-8'))
    if len({(r['name'],r['k']) for r in data}) != 108 or len(data) != 108:
        raise ValueError('Incomplete redacted inputs')
    for r in data:
        path = root/PREP/r['file']
        if s.sha(path) != r['sha'] or path.resolve().parent != (root/PREP).resolve():
            raise ValueError(path)
        with np.load(path, allow_pickle=False) as f:
            k = r['k']
            if (set(f.files) != {'x','y','aux','test'} or f['y'].shape != (k,) or
                f['x'].shape != (k,12) or f['aux'].shape not in ((705-k,12),(706-k,12))
                or f['test'].shape != (872-k-len(f['aux']),12)):
                raise ValueError(path)
    return data


def initial(seed, d):
    params = [v.detach() for v in s.classifier(seed+3).parameters()]
    if d not in (2,7,12):
        raise ValueError(d)
    if d != 2:
        w, b = params[:2]
        extra = torch.rand(64,10,generator=s.rng(seed+701,'cpu'))*2 - 1
        params[:2] = [torch.cat([w*math.sqrt(2),extra[:,:d-2]],1)/math.sqrt(d),
                      b*math.sqrt(2/d)]
    return params


class ParallelMLP(nn.Module):
    """Every (method, Fold) has its own weights, biases and Adam moments."""
    def __init__(self, params, count):
        super().__init__()
        self.p = nn.ParameterList([nn.Parameter(torch.stack(group).unsqueeze(0).repeat(
            count, *([1]*(group[0].ndim+1)))) for group in zip(*params, strict=True)])

    def forward(self, x, subset=slice(None)):
        weights = self.p[0][subset]
        m,n = weights.shape[:2]
        if x.ndim == 3:
            x = x.unsqueeze(0).expand(m,-1,-1,-1)
        b = x.size(-2)
        x = x.flatten(0,1)
        for j in (0,2,4):
            w = self.p[j][subset].flatten(0,1)
            bias = self.p[j+1][subset].flatten(0,1).unsqueeze(1)
            x = torch.baddbmm(bias,x,w.transpose(1,2))
            if j < 4:
                x = F.silu(x)
        return x.reshape(m,n,b,2)


def soft_weights(p, m, prev, first):
    avg = p.mean(-2)
    marginal, mu, var = prev
    marginal = torch.where(first, avg, m*marginal+(1-m)*avg)
    ratio = p*((.5+1.e-6)/(marginal.unsqueeze(-2)+1.e-6))
    conf = (ratio/ratio.sum(-1,keepdim=True)).amax(-1)
    mu = m*mu + (1-m)*conf.mean(-1,keepdim=True)
    var = m*var + (1-m)*conf.var(-1,keepdim=True,unbiased=True)
    weights = torch.exp(-2*(conf-mu).clamp_max(0).square()/var.clamp_min(1.e-12))
    return weights,(marginal,mu,var)


def ce(z,y):
    return F.cross_entropy(z.reshape(-1,2),y.reshape(-1),reduction='none').reshape(y.shape)


def kl(z,p):
    return F.kl_div(z.log_softmax(-1),p.detach(),reduction='none').sum(-1)


def vat_input(models, weak, std, random, target):
    start = F.normalize(random,dim=-1)
    delta = (cs.XI*start).detach().requires_grad_(True)
    local = kl(models(weak+std*delta, slice(4,5))[0],target).mean(-1).sum()
    grad, = torch.autograd.grad(local,delta)
    small = grad.norm(dim=-1,keepdim=True) <= 1.e-12
    direction = torch.where(small,start,F.normalize(grad,dim=-1))
    return weak + .02*math.sqrt(weak.size(-1))*std*direction,small.sum((-1,-2))


def losses(models, teacher, lx, ly, weak, random, std, state, first):
    with torch.no_grad():
        p = models(weak,slice(1,5)).softmax(-1)
        teacher_target = teacher(weak)[0].softmax(-1)
        fix = (p[0].amax(-1) >= .95).float()
        w1, st1 = soft_weights(p[1],.999,state[0],first)
        w2, st2 = soft_weights(p[2],.99,state[1],first)
        weights = torch.stack([fix,w1,w2])
        strong = weak+.02*std*random
    adv,small = vat_input(models,weak,std,random,p[3])
    z = models(torch.stack([strong,strong,strong,adv,strong]),slice(1,None))
    hard = (ce(z[:3],p[:3].argmax(-1))*weights).mean(-1)
    vat = kl(z[3],p[3]).mean(-1)
    mt = kl(z[4],teacher_target).mean(-1)
    sup = ce(models(lx),ly.unsqueeze(0).expand(6,-1,-1)).mean(-1)
    aux = torch.cat([hard,vat.unsqueeze(0),mt.unsqueeze(0)])
    log = torch.cat([sup.detach(),aux.detach(),weights.mean(-1),small[None].float()]).T
    return sup.sum()+.25*aux.sum(),log,(st1,st2)


def draws(seed,k,n,d,device):
    stream = s.rng(seed+5,device)
    shape = (s.STEPS,s.BATCH)
    li = torch.randint(k,shape,device=device,generator=stream)
    ui = torch.randint(n,shape,device=device,generator=stream)
    rand = torch.randn((*shape,2),device=device,generator=stream)
    if d>2:
        extra = torch.randn((*shape,10),device=device,generator=s.rng(seed+702,device))
        rand = torch.cat([rand,extra[:,:,:d-2]],-1)
    return li,ui,rand


def fit(arrays,seeds,d):
    device = torch.device('cuda')
    params = [initial(seed,d) for seed in seeds]
    models = ParallelMLP(params,6).to(device)
    teacher = ParallelMLP(params,1).to(device).requires_grad_(False)
    opt = s.optimizer(models,.01)
    batches,stats,identities = [],[],[]
    for (x,y,aux),seed,par in zip(arrays,seeds,params,strict=True):
        x,y,aux = [torch.as_tensor(v,device=device) for v in (x,y,aux)]
        li,ui,noise = draws(seed,len(x),len(aux),d,device)
        batches.append((x[li],y[li],aux[ui],noise))
        stats.append(x.std(0).clamp_min(1e-6))
        identities.append(dict(init=s.fingerprint(nn.utils.parameters_to_vector(par).numpy()),
            labeled=s.fingerprint(li.short().cpu().numpy()),hidden=s.fingerprint(ui.short().cpu().numpy()),
            random_xy=s.fingerprint(noise[:,:,:2].contiguous().cpu().numpy())))
    full = tuple(torch.stack(col,1) for col in zip(*batches,strict=True))
    del batches
    std = torch.stack(stats)[:,None,:]
    n = len(seeds)
    state = [(std.new_zeros(n,2),std.new_full((n,1),.5),std.new_ones(n,1)) for _ in range(2)]
    logs = std.new_empty((s.STEPS,n,15))
    index = torch.zeros(1,device=device,dtype=torch.long)

    def backward(capture):
        opt.zero_grad(set_to_none=True)
        data = [col.index_select(0,index).squeeze(0) for col in full]
        obj,log,updated = losses(models,teacher,*data,std,state,index==0)
        obj.backward()
        if capture:
            for prev,nxt in zip(state,updated):
                for a,b in zip(prev,nxt):
                    a.copy_(b)
            logs.index_copy_(0,index,log.unsqueeze(0))

    # Only the recorded graph advances either SoftMatch state. Actual EMA and
    # AdamW steps occur once after each replay, on this same non-default stream.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            backward(False)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            backward(True)
        for step in range(s.STEPS):
            index.fill_(step)
            graph.replay()
            opt.step()
            with torch.no_grad():
                alpha = min(.99,1-1/(step+2))
                for t,v in zip(teacher.p,models.p,strict=True):
                    t.lerp_(v[5:6],1-alpha)
    torch.cuda.current_stream().wait_stream(stream)
    hist = logs.cpu().numpy()
    if (not np.isfinite(hist).all() or not np.allclose(hist[0,:,:6],hist[0,:,:1],atol=1.e-6)
            or not all(int(v['step'].item())==s.STEPS for v in opt.state.values())):
        raise RuntimeError('Non-finite, unmatched or incomplete run')
    return models.eval(),teacher.eval(),hist,identities

def execute(approved,name,rows,job):
    if not job.startswith(f'pid:{os.getpid()}@') or not rows:
        raise RuntimeError('GPU registration missing')
    dest = s.output_path(approved,name)
    dest.mkdir()
    records = []
    config = dict(job=job,train=s.sha(Path(__file__)),model=s.sha(Path(s.__file__)),
                  manifest=INPUT_SHA,arms=ARMS,steps=s.STEPS,batch=s.BATCH,conditions=CONDS,
                  torch=torch.__version__,gpu=torch.cuda.get_device_name())
    s.save_json(dest/'protocol.json',config)
    for k,noise in CONDS:
        d = 2+noise
        cells = [r for r in rows if r['k']==k]
        for pos in range(0,len(cells),12):
            start = time.monotonic()
            group = cells[pos:pos+12]
            data = []
            for row in group:
                path = approved/PREP/row['file']
                if s.sha(path) != row['sha']:
                    raise ValueError(path)
                with np.load(path,allow_pickle=False) as src:
                    data.append((src['x'][:,:d].copy(),src['y'],src['aux'][:,:d].copy()))
            models,teacher,hist,trace = fit(data,[r['seed'] for r in group],d)
            with torch.no_grad():
                tests = []
                for row in group:
                    with np.load(approved/PREP/row['file'],allow_pickle=False) as src:
                        tests.append(src['test'][:,:d])
                tx = torch.as_tensor(np.stack([np.pad(v,((0,167-len(v)),(0,0))) for v in tests]),device='cuda')
                logits = torch.cat([models(tx),teacher(tx)],0).cpu().numpy()
            if not np.isfinite(logits).all():
                raise FloatingPointError('Invalid predictions')
            for i,r in enumerate(group):
                path = dest/f"{r['name']}-k{k}-noise{noise}.npz"
                with path.open('xb') as f:
                    np.savez(f,logits=logits[:,i,:len(tests[i])],losses=hist[:,i])
                records.append(dict(**r,noise=noise,trace=trace[i],result=path.name,output=s.sha(path)))
            s.save_json(dest/f'group-{len(records)}.json',records[-len(group):])
            print(k,noise,len(records),round(time.monotonic()-start,2),flush=True)
            del models,teacher
    if len(records)!=288:
        raise RuntimeError('Incomplete matrix')
    s.save_json(dest/'complete.json',dict(**config,records=records,peak=torch.cuda.max_memory_allocated()))
