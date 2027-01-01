"""GPU paired classification/ranking: CE, Gaussian Y and discrete Y + Auto ADMM."""

import argparse
from copy import deepcopy
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import time

import torch
import numpy as np
from torch import nn
from torch.nn import functional as F

from src.deep_regularization.discrete_label_flow import CategoricalLabelEndpoint, generate_classes, simplex_codes
from . import admm_lr_flow_core as core
from .check_flow_fisher_init import flow_penalties
from .prepare_discrete_label_comparison import prepare


ARMS = ('direct_ce', 'gaussian_endpoint_mse', 'discrete_posterior_ce')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def spatial(x):
    knots = x.new_tensor([-2.5, -1.5, -.65, 0., .65, 1.5, 2.5])
    return torch.cat(((-(x[..., None]-knots).square()/.65).exp(), x[..., None]), -1)


def make_gaussian_model(dimension, classes=2, *, hidden_width=128):
    model = core.ConditionalLabelEndpoint(dimension, hidden_width=hidden_width)
    if classes != 2:
        model.endpoint[0] = nn.Linear(dimension*32+16+classes-1,hidden_width)
        model.endpoint[-1] = nn.Linear(hidden_width,classes-1)
    model.classes = classes
    model.register_buffer('label_codes',simplex_codes(classes))
    return model


def draw_paths(y, steps, dimension, seed, dropout, classes=2):
    # Each source is independent, so adding label-path draws cannot move rows/t/noise/masks.
    row_rng = torch.Generator().manual_seed(seed)
    time_rng = torch.Generator().manual_seed(seed+1)
    noise_rng = torch.Generator().manual_seed(seed+2)
    source_rng = torch.Generator().manual_seed(seed+3)
    path_rng = torch.Generator().manual_seed(seed+4)
    mask_rng = torch.Generator().manual_seed(seed+5)
    rows = torch.randint(len(y), (steps, 256), generator=row_rng)
    times = torch.rand((steps, 256, 1), generator=time_rng)
    target = y.cpu()[rows]
    epsilon = torch.randn((steps, 256, classes-1), generator=noise_rng)
    source = torch.randint(classes, (steps, 256), generator=source_rng)
    uniform = torch.rand((steps, 256), generator=path_rng)
    state = torch.where(uniform < times[..., 0], target, source)
    mask = (torch.rand((steps, dimension), generator=mask_rng) >= dropout).float()/(1-dropout)
    return [v.to(y.device) for v in (rows, times, target, epsilon, state, mask)]


def endpoint_loss(model, arm, basis, times, target, epsilon, state, mask):
    gate = model.gate * mask
    if arm == 'gaussian_endpoint_mse':
        target = model.label_codes[target] if hasattr(model,'label_codes') else target[:, None].float()*2-1
        noisy = torch.lerp(epsilon, target, times)
        prediction = model.predict_from_basis(basis, noisy, times, gate=gate)
        return (prediction-target).square().mean()
    backbone = model.backbone
    packed_x = (basis*gate[:, None]).flatten(1)
    label = model.label_codes[state] if arm == 'discrete_posterior_ce' else torch.zeros_like(epsilon)
    logits = backbone.endpoint(torch.cat((packed_x, backbone.time(times), label), dim=1))
    return F.cross_entropy(logits, target)


def train_segment(model, arm, x, y, optimizer, steps, *, seed, dropout=0., c=0., observe=None):
    """Graph only forward/backward; every requested step has exactly one optimizer update."""
    start = time.perf_counter()
    rows, times, target, epsilon, state, mask = draw_paths(y, steps, x.shape[1], seed, dropout,
                                                        classes=getattr(model,'classes',2))
    spatial_x = spatial(x)
    temporal = core.temporal_basis(times)
    index = torch.zeros(1, dtype=torch.long, device=x.device)
    z = model.gate.detach().clone()
    dual = torch.zeros_like(z)

    def backward():
        ids = rows.index_select(0, index).squeeze(0)
        t = times.index_select(0, index).squeeze(0)
        basis = (spatial_x.index_select(0, ids)[..., None] *
                 temporal.index_select(0, index).reshape(256, 1, 1, 4)).flatten(-2)
        loss = endpoint_loss(model, arm, basis, t, target.index_select(0,index).squeeze(0),
                             epsilon.index_select(0,index).squeeze(0), state.index_select(0,index).squeeze(0),
                             mask.index_select(0,index).squeeze(0))
        if c:
            loss = loss + .5*core.RHO*(model.gate-z+dual).square().sum()
        optimizer.zero_grad(set_to_none=False)
        loss.backward()
        return loss

    # These populate gradients and libraries without optimizer or ADMM updates.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            loss = backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss = backward()
    trace = []
    for step in range(1, steps+1):
        index.fill_(step-1)
        graph.replay()
        optimizer.step()
        if c and (step % core.PROX_INTERVAL == 0 or step == steps):
            core.update_ratio_admm(model,z,dual,c)
        if observe is not None and (step in (32,256,1024,3000) or step == steps):
            trace.append(dict(step=step, **observe(z,dual)))
    torch.cuda.synchronize()
    objective = float(loss.detach())
    if not np.isfinite(objective):
        raise FloatingPointError(f'Non-finite {arm} at C={c}')
    return dict(steps=steps, seconds=time.perf_counter()-start, final_objective=objective,
                trace=trace), z, dual


@torch.no_grad()
def readout(model, support, z=None, dual=None):
    gate = model.gate.detach()
    a = model.column_norm()
    score = a*gate.abs()
    order = score.argsort(descending=True, stable=True)
    ranks = (order.argsort()[support]+1).tolist()
    noise_score = score.clone()
    noise_score[support] = -torch.inf
    result = dict(truth_ranks=ranks, top2_hits=sum(r <= 2 for r in ranks),
                  scores=score.tolist(), gate=gate.tolist(), A=a.tolist(),
                  weakest_truth_minus_strongest_noise=float(score[support].min()-noise_score.max()),
                  top2=order[:2].tolist())
    if z is not None:
        result.update(z=z.tolist(), dual=dual.tolist(), active_z=int(z.count_nonzero()))
    return result


@torch.no_grad()
def validation(model, arm, x, y, *, batch_size=2048):
    # Fixed inner validation draws; never used to compare different loss units across arms.
    total = []
    classes = getattr(model,'classes',2)
    for draw in range(4):
        rng = torch.Generator().manual_seed(691+draw)
        t = torch.rand((len(x),1), generator=rng).to(x)
        epsilon = torch.randn((len(x),classes-1), generator=rng).to(x)
        source = torch.randint(classes, (len(x),), generator=rng).to(y.device)
        uniform = torch.rand((len(x),), generator=rng).to(x)
        state = torch.where(uniform < t[:,0], y, source)
        value = x.new_zeros(())
        basis_fn = model.basis32 if arm == ARMS[1] else model.backbone.basis32
        for start in range(0,len(x),batch_size):
            sl = slice(start,start+batch_size)
            value.add_(endpoint_loss(model,arm,basis_fn(x[sl],t[sl]),t[sl],y[sl],epsilon[sl],state[sl],
                                     torch.ones_like(model.gate))*len(y[sl]))
        total.append(value/len(y))
    return float(torch.stack(total).mean())


@torch.no_grad()
def generate(model, arm, x, y, *, batch_size=1024):
    rng = torch.Generator().manual_seed(908)
    predictions = []
    classes = getattr(model,'classes',2)
    for block in x.split(batch_size):
        if arm == 'discrete_posterior_ce':
            prediction = generate_classes(model,block,rng=rng,steps=32)
        elif arm == 'direct_ce':
            logits = torch.stack([model.direct_logits(block,block.new_full((len(block),1),t)) for t in (0.,.25,.5,.75)])
            prediction = logits.softmax(-1).mean(0).argmax(-1)
        else:
            current = torch.randn((len(block),classes-1), generator=rng).to(block)
            for step in range(32):
                t = block.new_full((len(block),1),step/32)
                clean = model(block,current,t)
                current = current + (clean-current)/(32-step)
            prediction = ((current[:,None]-model.label_codes[None]).square().sum(-1).argmin(-1)
                          if hasattr(model,'label_codes') else (current[:,0]>=0).long())
        predictions.append(prediction)
    prediction = torch.cat(predictions)
    return dict(x_only_label_accuracy=float((prediction==y).float().mean()),
                generated_classes=prediction.tolist(), truth_classes=y.tolist(),
                generation_steps=0 if arm == 'direct_ce' else 32)


def cuda_contracts(output, *, classes=2):
    """On-device interface check, including exact eager/graph update equivalence."""
    torch.manual_seed(29)
    x = torch.randn(40,8,device='cuda')
    y = (torch.arange(40,device='cuda')%classes).long()
    base = make_gaussian_model(8,classes,hidden_width=16).cuda()
    records = []
    for arm in ARMS:
        model = deepcopy(base) if arm == ARMS[1] else CategoricalLabelEndpoint(base,classes).cuda()
        reference = deepcopy(model)
        optimizer = core.cuda_optimizer(model.parameters())
        eager_optimizer = core.cuda_optimizer(reference.parameters())
        paths = draw_paths(y,4,8,seed=71,dropout=.5,classes=classes)
        for step in range(4):
            rows,t,target,epsilon,state,mask = (v[step] for v in paths)
            basis = reference.basis32(x[rows],t) if arm == ARMS[1] else reference.backbone.basis32(x[rows],t)
            loss = endpoint_loss(reference,arm,basis,t,target,epsilon,state,mask)
            eager_optimizer.zero_grad(set_to_none=False)
            loss.backward()
            eager_optimizer.step()
        report,_,_ = train_segment(model,arm,x,y,optimizer,4,seed=71,dropout=.5)
        error = max(float((a.detach()-b.detach()).abs().max()) for a,b in zip(model.parameters(),reference.parameters()))
        if error > 3e-6:
            raise AssertionError(f'{arm}: graph and eager updates differ by {error}')
        # Original proximal path must also run with each categorical adapter on CUDA.
        report_admm,z,u = train_segment(model,arm,x,y,optimizer,4,seed=72,c=.001)
        if not bool(torch.isfinite(z).all() and torch.isfinite(u).all()):
            raise AssertionError('Non-finite CUDA auxiliary state')
        with torch.no_grad():
            calibrated = flow_penalties(model).tolist()
        records.append(dict(arm=arm,eager_graph_max_abs_difference=error,
                            optimizer_steps=int(next(iter(optimizer.state.values()))['step']),
                            auto_c=calibrated,cuda_admm=report_admm))
    write_json(output/f'cuda-contracts-k{classes}.json',dict(device=str(x.device),classes=classes,checks=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',type=Path,default=Path('.tmp/all-baselines-512-20261128/cases'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--fold-limit',type=int,default=6)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('This experiment requires CUDA; no CPU fallback')
    torch.cuda.set_per_process_memory_fraction(.25)
    args.output.mkdir(parents=True,exist_ok=True)
    cuda_contracts(args.output)
    manifest = prepare(args.cases)
    cells = [v for v in manifest['cells'] if v['name'].split('-')[0] in ('ring','xor')]
    # Match only exact task names; combined tasks are a separate benchmark stage.
    cells = [v for v in cells if '+' not in v['name']][:]
    if args.fold_limit < 6:
        cells = cells[:args.fold_limit]
    sources = [Path(__file__),Path(core.__file__),Path('src/deep_regularization/discrete_label_flow.py'),
               Path('studies/feature_ranking/check_flow_fisher_init.py')]
    protocol = dict(state='GPU_running', device=torch.cuda.get_device_name(), python=sys.executable,
                    python_version=platform.python_version(), torch=torch.__version__,numpy=np.__version__,
                    sources={str(p):sha256(p.read_bytes()).hexdigest() for p in sources},
                    cells=cells, arms=ARMS,model_seed=0,head_seed=177,
                    x_steps=core.X_STEPS,y_steps=core.WARMUP,admm_steps=core.STEPS_PER_CANDIDATE,
                    lr=.001,x_lr='existing cosine .001 -> .00003; unchanged X-only pretraining',
                    y_admm_lr='constant .001',feature_dropout={'y_warmup':.5,'admm':0.},
                    rho=core.RHO,prox_interval=core.PROX_INTERVAL,
                    auto='3 geometric points [.25*q10(rho*abs(g)*A),1.05*q90(rho*abs(g)*A)] per arm after Y warmup',
                    selection='minimum inner-validation task loss; no support/test access',
                    score='A*abs(g); no final threshold applied to ranking',
                    update_count='one AdamW per step; one Z/u per32 and final; capture has no optimizer updates')
    write_json(args.output/'protocol.json',protocol)
    all_results = []
    for cell in cells:
        path = Path(cell['path'])
        if sha256(path.read_bytes()).hexdigest() != cell['sha256']:
            raise ValueError('Data source changed')
        with np.load(path,allow_pickle=False) as case:
            x = torch.as_tensor(case['x'][:,case['permutation']],device='cuda',dtype=torch.float32)
            y = torch.as_tensor(case['y'],device='cuda',dtype=torch.long)
            support = torch.as_tensor(case['support'],device='cuda',dtype=torch.long)
            order = np.random.default_rng(15).permutation(case['train'])
            fit,valid,test = order[128:],order[:128],case['test'].copy()
        torch.manual_seed(0)
        base = core.ConditionalLabelEndpoint(x.shape[1]).cuda()
        print(f"{cell['name']} shared X pretraining",flush=True)
        x_report = core.pretrain_x(base,x[fit],x[valid])
        shared_state = deepcopy(base.state_dict())
        for arm in ARMS:
            destination = args.output/(cell['name']+'__'+arm+'.json')
            if destination.exists():
                raise FileExistsError(destination)
            base.load_state_dict(shared_state)
            model = deepcopy(base) if arm == ARMS[1] else CategoricalLabelEndpoint(base,2).cuda()
            parameter_count = sum(p.numel() for p in model.parameters())
            optimizer = core.cuda_optimizer(model.parameters())
            print(f"{cell['name']} {arm} Y warmup",flush=True)
            warm,_,_ = train_segment(model,arm,x[fit],y[fit],optimizer,core.WARMUP,seed=17,dropout=.5)
            warm.update(readout(model,support))
            warm['validation_loss'] = validation(model,arm,x[valid],y[valid])
            warm_state = deepcopy(model.state_dict())
            optimizer_state = deepcopy(optimizer.state_dict())
            candidates = []
            best_loss,best_state,best_aux = float('inf'),None,None
            with torch.no_grad():
                c_grid = flow_penalties(model)
            for c in c_grid:
                model.load_state_dict(warm_state)
                optimizer.load_state_dict(deepcopy(optimizer_state))
                print(f"{cell['name']} {arm} ADMM C={c:.7g}",flush=True)
                trajectory,z,dual = train_segment(model,arm,x[fit],y[fit],optimizer,core.STEPS_PER_CANDIDATE,
                                                  seed=93,c=float(c),observe=lambda z,u:readout(model,support,z,u))
                val = validation(model,arm,x[valid],y[valid])
                candidates.append(dict(c=float(c),validation_loss=val,training=trajectory,**readout(model,support,z,dual)))
                if val < best_loss:
                    best_loss,best_state,best_aux = val,deepcopy(model.state_dict()),(z.clone(),dual.clone())
            selected = min(range(len(candidates)),key=lambda i:candidates[i]['validation_loss'])
            model.load_state_dict(best_state)
            record = dict(cell=cell,arm=arm,parameter_count=parameter_count,shared_x=x_report,warmup=warm,candidates=candidates,
                          selected_index=selected,selected_c=candidates[selected]['c'],
                          selected=candidates[selected],outer_x_only=generate(model,arm,x[test],y[test]))
            torch.save(dict(model=best_state,z=best_aux[0],dual=best_aux[1],cell=cell,arm=arm),
                       args.output/(cell['name']+'__'+arm+'.pt'))
            write_json(destination,record)
            all_results.append(record)
            print(f"DONE {cell['name']} {arm}: selected={selected}, truth ranks={record['selected']['truth_ranks']}",flush=True)
            del model,optimizer,best_state,warm_state,optimizer_state
            torch.cuda.empty_cache()
        del base,shared_state,x,y
    rows = [dict(task=r['cell']['name'],arm=r['arm'],selected_c=r['selected_c'],
                 top2_hits=r['selected']['top2_hits'],truth_ranks=r['selected']['truth_ranks'],
                 x_only_accuracy=r['outer_x_only']['x_only_label_accuracy']) for r in all_results]
    write_json(args.output/'summary.json',dict(completed=len(rows),rows=rows))
    with (args.output/'summary.csv').open('w',encoding='utf-8',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
