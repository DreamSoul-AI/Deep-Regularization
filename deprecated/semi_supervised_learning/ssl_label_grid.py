"""Single final label/width grid. Only supervised, FixMatch, and SoftMatch."""
import json
import math
import os
from pathlib import Path
import time
import torch
import numpy as np

from . import few_noise_ssl as few
from .prepare_ssl_label_grid import INPUTS, NEW, WIDTHS, BUDGETS

s = few.s
MANIFEST = 'dfab2703590e760b58bfd2399e3fa3f0e41bb9e369826738c348c70cd4bab844'
METHODS = ('plain','fix','soft')


def inputs(root):
    path = root/INPUTS/'manifest.json'
    if s.sha(path)!=MANIFEST or (s.STEPS,s.BATCH)!=(1200,128):
        raise ValueError('Frozen input or schedule changed')
    rows = json.loads(path.read_text(encoding='utf-8'))
    if len({(r['name'],r['k']) for r in rows})!=288 or len(rows)!=288:
        raise ValueError('Case coverage')
    for r in rows:
        k = r['k']
        path = root/INPUTS/r['file']
        if path.resolve().parent!=(root/INPUTS).resolve() or s.sha(path)!=r['sha']:
            raise ValueError(path)
        with np.load(path,allow_pickle=False) as a:
            if (set(a.files)!={'x','y','aux','test'} or a['x'].shape!=(k,128) or
                a['y'].shape!=(k,) or len(a['aux'])+k not in (705,706) or
                a['test'].shape!=(872-k-len(a['aux']),128)):
                raise ValueError(r['name'])
    return rows


def initial(seed,d):
    if d<=12:
        return few.initial(seed,d)
    if d not in WIDTHS:
        raise ValueError(d)
    params = few.initial(seed,2)
    w,b = params[:2]
    extra = torch.rand(64,10,generator=s.rng(seed+701,'cpu'))*2-1
    other = torch.rand(64,116,generator=s.rng(seed+703,'cpu'))*2-1
    params[:2] = [torch.cat([w*math.sqrt(2),extra,other[:,:d-12]],1)/math.sqrt(d),
                  b*math.sqrt(2/d)]
    return params


def random_inputs(seed,k,n,d,device):
    li,ui,v = few.draws(seed,k,n,min(d,12),device)
    if d>12:
        tail = torch.randn((s.STEPS,s.BATCH,116),device=device,generator=s.rng(seed+704,device))
        v = torch.cat((v,tail[...,:d-12]),dim=-1)
    return li,ui,v


def objective(model,lx,ly,weak,std,noise,state,first):
    with torch.no_grad():
        p = model(weak,slice(1,None)).softmax(-1)
        fix = (p[0].amax(-1)>=.95).float()
        soft,updated = few.soft_weights(p[1],.999,state,first)
        weights = torch.stack((fix,soft))
        strong = weak+.02*std*noise
    z = model(strong,slice(1,None))
    aux = (few.ce(z,p.argmax(-1))*weights).mean(-1)
    sup = few.ce(model(lx),ly.unsqueeze(0).expand(3,-1,-1)).mean(-1)
    log = torch.cat([sup.detach(),aux.detach(),weights.mean(-1)]).T
    return sup.sum()+.25*aux.sum(),log,updated


def fit(group,d,root):
    device = torch.device('cuda')
    n = len(group)
    k = group[0]['k']
    params = [initial(r['seed'],d) for r in group]
    model = few.ParallelMLP(params,3).to(device)
    opt = s.optimizer(model,.01)
    x = torch.empty(n,k,d,device=device)
    y = torch.empty(n,k,device=device,dtype=torch.long)
    aux = torch.empty(n,706-k,d,device=device)
    li = torch.empty(s.STEPS,n,s.BATCH,device=device,dtype=torch.long)
    ui = torch.empty_like(li)
    noise = x.new_empty((s.STEPS,n,s.BATCH,d))
    trace = []
    for j,r in enumerate(group):
        path = root/INPUTS/r['file']
        if s.sha(path)!=r['sha'] or r['k']!=k:
            raise RuntimeError(path)
        with np.load(path,allow_pickle=False) as a:
            x[j].copy_(torch.from_numpy(a['x'][:,:d]))
            y[j].copy_(torch.from_numpy(a['y']))
            block = torch.from_numpy(a['aux'][:,:d])
            aux[j,:len(block)].copy_(block)
        l,u,v = random_inputs(r['seed'],k,len(block),d,device)
        li[:,j].copy_(l)
        ui[:,j].copy_(u)
        noise[:,j].copy_(v)
        trace.append(dict(init=s.fingerprint(torch.nn.utils.parameters_to_vector(params[j]).numpy()),
                          labeled=s.fingerprint(l.short().cpu().numpy()),hidden=s.fingerprint(u.short().cpu().numpy()),
                          random_xy=s.fingerprint(v[:,:,:2].contiguous().cpu().numpy())))
        del v
    std = x.std(1,keepdim=True).clamp_min(1.e-6)
    index = torch.zeros(1,device=device,dtype=torch.long)
    logs = x.new_empty((s.STEPS,n,7))
    state = (x.new_zeros(n,2),x.new_full((n,1),.5),x.new_ones(n,1))
    batch = torch.arange(n,device=device).unsqueeze(1)

    def backward(capture):
        opt.zero_grad(set_to_none=True)
        l,u,v = [a.index_select(0,index).squeeze(0) for a in (li,ui,noise)]
        loss,log,updated = objective(model,x[batch,l],y[batch,l],aux[batch,u],std,v,state,index==0)
        loss.backward()
        if capture:
            for before,after in zip(state,updated,strict=True):
                before.copy_(after)
            logs.index_copy_(0,index,log.unsqueeze(0))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            backward(False)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            backward(True)
        for step in range(s.STEPS):
            index.fill_(step)
            graph.replay()
            opt.step()
    torch.cuda.current_stream().wait_stream(stream)
    hist = logs.cpu().numpy()
    if (not np.isfinite(hist).all() or not np.allclose(hist[0,:,:3],hist[0,:,:1],atol=1.e-6)
            or not all(int(v['step'].item())==s.STEPS for v in opt.state.values())):
        raise RuntimeError('Invalid training trace')
    return model.eval(),hist,trace


def execute(approved,name,rows,job):
    if not job.startswith(f'pid:{os.getpid()}@') or len(NEW)!=39:
        raise RuntimeError('Job mismatch')
    dest = s.output_path(approved,name)
    dest.mkdir()
    records=[]
    config = dict(job=job,train=s.sha(Path(__file__)),kernel=s.sha(Path(few.__file__)),
                  model=s.sha(Path(s.__file__)),manifest=MANIFEST,arms=METHODS,
                  steps=s.STEPS,batch=s.BATCH,conditions=NEW,torch=torch.__version__,
                  gpu=torch.cuda.get_device_name())
    s.save_json(dest/'protocol.json',config)
    for k,d in NEW:
        start = time.monotonic()
        cases = [r for r in rows if r['k']==k]
        for pos in range(0,len(cases),12):
            group = cases[pos:pos+12]
            model,hist,trace = fit(group,d,approved)
            with torch.no_grad():
                tests = []
                for r in group:
                    with np.load(approved/INPUTS/r['file'],allow_pickle=False) as a:
                        tests.append(a['test'][:,:d])
                tx = torch.as_tensor(np.stack([np.pad(v,((0,167-len(v)),(0,0))) for v in tests]),device='cuda')
                logits = model(tx).cpu().numpy()
            if not np.isfinite(logits).all():
                raise FloatingPointError('Nonfinite predictions')
            for j,r in enumerate(group):
                path = dest/f"{r['name']}-k{k}-d{d}.npz"
                with path.open('xb') as stream:
                    np.savez(stream,logits=logits[:,j,:len(tests[j])],losses=hist[:,j])
                records.append(dict(**r,d=d,trace=trace[j],result=path.name,output=s.sha(path)))
            del model
        s.save_json(dest/f'block-{k}-{d}.json',records[-36:])
        print(k,d,len(records),round(time.monotonic()-start,2),flush=True)
    if len(records)!=1404:
        raise RuntimeError('Incomplete matrix')
    s.save_json(dest/'complete.json',dict(**config,records=records,peak=torch.cuda.max_memory_allocated()))
