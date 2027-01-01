"""Matched GPU three-objective Covertype and 1024/2048-dimensional ranking."""

import argparse
from copy import deepcopy
import gc
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
import numpy as np
from torch import nn

from src.deep_regularization.discrete_label_flow import CategoricalLabelEndpoint
from . import compare_discrete_label_gpu as shared
from . import admm_lr_flow_core as core
from . import run_downstream_baselines as tabular
from . import run_downstream_expansion_matrix as matrix
from . import retrain_downstream_wide_matrix as wide
from . import compare_flow_joint_warmup_fair as fair
from . import compare_downstream_matched_initialization as paired
from .check_flow_fisher_init import flow_penalties
from .prepare_discrete_label_comparison import fingerprint


ARMS = shared.ARMS
CONDITIONS = (('random_feats',.5),('random_feats',.75),('secondorder_feats',.5),('secondorder_feats',.75))


def pretrain(model,x,valid):
    if model.classes == 2:
        return core.pretrain_x(model,x,valid)
    model.gate.requires_grad_(False)
    head = model.endpoint[-1]
    p = model.classes-1
    label_weights = model.endpoint[0].weight[:,-p:].detach().clone()
    torch.manual_seed(30)
    model.endpoint[-1] = nn.Linear(head.in_features,x.shape[1],device=x.device)
    opt = torch.optim.AdamW(model.endpoint.parameters(),lr=.001,weight_decay=.0001,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,core.X_STEPS,eta_min=.00003)
    rng = torch.Generator(device=x.device).manual_seed(71)
    vrng = torch.Generator(device=x.device).manual_seed(72)
    variance = x.var(unbiased=False)

    def predict(target,t,epsilon):
        noisy = torch.lerp(epsilon,target,t)
        std = (variance*t.square()+(1-t).square()).sqrt()
        skip = variance*t*noisy/std.square()
        pack = torch.cat((model.basis32(noisy,t).flatten(1),model.time(t),target.new_zeros(len(target),p)),1)
        return skip+(1-t)*model.endpoint(pack)/std,skip

    vt = torch.rand((len(valid),1),device=x.device,generator=vrng)
    ve = torch.randn(valid.shape,device=x.device,generator=vrng)

    @torch.no_grad()
    def evaluate():
        sums = valid.new_zeros(2)
        for begin in range(0,len(valid),2048):
            sl = slice(begin,begin+2048)
            prediction,skip = predict(valid[sl],vt[sl],ve[sl])
            sums[0].add_((prediction-valid[sl]).square().sum())
            sums[1].add_((skip-valid[sl]).square().sum())
        return dict(mse=float(sums[0]/valid.numel()),skip_mse=float(sums[1]/valid.numel()))

    start = time.perf_counter()
    initial = evaluate()
    samples = []
    for step in range(1,core.X_STEPS+1):
        rows = torch.randint(len(x),(256,),device=x.device,generator=rng)
        target = x[rows]
        t = torch.rand((len(target),1),device=x.device,generator=rng)
        epsilon = torch.randn(target.shape,device=x.device,generator=rng)
        prediction,_ = predict(target,t,epsilon)
        loss = (prediction-target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step in (250,750,core.X_STEPS):
            samples.append(dict(step=step,last_batch_mse=float(loss.detach()),**evaluate()))
    with torch.no_grad():
        if not torch.equal(model.gate,torch.ones_like(model.gate)):
            raise AssertionError('X pretraining changed the gate')
        model.endpoint[0].weight[:,-p:].copy_(label_weights)
    model.endpoint[-1] = head
    model.gate.requires_grad_(True)
    return dict(initial=initial,samples=samples,seconds=time.perf_counter()-start)


@torch.no_grad()
def features_readout(model,budget,support=None,z=None,dual=None):
    if support is not None:
        return shared.readout(model,support,z,dual)
    gate = model.gate.detach()
    a = model.column_norm()
    score = a*gate.abs()
    order = score.argsort(descending=True,stable=True)
    result = dict(gate=gate.tolist(),A=a.tolist(),scores=score.tolist(),columns=sorted(order[:budget].tolist()))
    if z is not None:
        result.update(z=z.tolist(),dual=dual.tolist(),active_z=int(z.count_nonzero()))
    return result


def train_case(folder,x,y,metadata,*,classes,support=None,budget=2):
    folder.mkdir(parents=True,exist_ok=True)
    contract = dict(metadata=metadata,classes=classes,budget=budget,model_seed=0,head_seed=177)
    contract_path = folder/'contract.json'
    if contract_path.exists() and matrix.read(contract_path) != contract:
        raise ValueError(f'Changed case: {folder}')
    shared.write_json(contract_path,contract)
    # Completed folds are reusable only after their frozen contract is checked.
    if all((folder/f'{arm}.json').exists() for arm in ARMS):
        return {arm:matrix.read(folder/f'{arm}.json') for arm in ARMS}
    print(f'{folder.name}: shared X pretraining; classes={classes}',flush=True)
    torch.manual_seed(0)
    base = shared.make_gaussian_model(x['train'].shape[1],classes).cuda()
    x_pretrain = pretrain(base,x['train'],x['val'])
    initial = deepcopy(base.state_dict())
    results = {}
    for arm in ARMS:
        path = folder/f'{arm}.json'
        if path.exists():
            results[arm] = matrix.read(path)
            continue
        base.load_state_dict(initial)
        model = deepcopy(base) if arm == ARMS[1] else CategoricalLabelEndpoint(base,classes).cuda()
        optimizer = core.cuda_optimizer(model.parameters())
        print(f'{folder.name} {arm}: Y warmup',flush=True)
        warm,_,_ = shared.train_segment(model,arm,x['train'],y['train'],optimizer,core.WARMUP,seed=17,dropout=.5)
        warm.update(features_readout(model,budget,support))
        warm['validation_loss'] = shared.validation(model,arm,x['val'],y['val'])
        checkpoint = deepcopy(model.state_dict())
        opt_state = deepcopy(optimizer.state_dict())
        with torch.no_grad():
            grid = flow_penalties(model).tolist()
        candidates = []
        best_val,best_state,best_aux = float('inf'),None,None
        for c in grid:
            model.load_state_dict(checkpoint)
            optimizer.load_state_dict(deepcopy(opt_state))
            print(f'{folder.name} {arm}: C={c:.7g}',flush=True)
            training,z,u = shared.train_segment(model,arm,x['train'],y['train'],optimizer,
                                                core.STEPS_PER_CANDIDATE,seed=93,c=c,
                                                observe=lambda z,u:features_readout(model,budget,support,z,u))
            val = shared.validation(model,arm,x['val'],y['val'])
            candidate = dict(c=c,validation_loss=val,training=training,**features_readout(model,budget,support,z,u))
            candidates.append(candidate)
            if val < best_val:
                best_val,best_state,best_aux = val,deepcopy(model.state_dict()),(z.clone(),u.clone())
        chosen = min(range(len(candidates)),key=lambda j:candidates[j]['validation_loss'])
        model.load_state_dict(best_state)
        record = dict(contract=contract,arm=arm,parameter_count=sum(p.numel() for p in model.parameters()),
                      shared_x=x_pretrain,warmup=warm,candidates=candidates,selected_index=chosen,
                      selected_c=grid[chosen],selected=candidates[chosen],
                      outer_x_only=shared.generate(model,arm,x['test'],y['test']))
        torch.save(dict(model=best_state,z=best_aux[0],dual=best_aux[1],contract=contract,arm=arm),folder/f'{arm}.pt')
        shared.write_json(path,record)
        results[arm] = record
        print(f"DONE {folder.name} {arm}: C={grid[chosen]:.7g}; ranks={record['selected'].get('truth_ranks')}",flush=True)
        del optimizer,model,checkpoint,opt_state,best_state,best_aux
        gc.collect()
        torch.cuda.empty_cache()
    return results


def common_downstream(folder,x,y,meta,selections,baseline_root):
    output = folder/'downstream'
    output.mkdir(exist_ok=True)
    records = []
    for seed in (1,2,3):
        original_init = baseline_root/f'init-{seed}.pt'
        if not original_init.exists():
            raise FileNotFoundError(f'Missing shared historical downstream initialization: {original_init}')
        state = torch.load(original_init,map_location='cpu',weights_only=True)
        init_hash = paired.tensor_stamp(state)
        baseline = matrix.read(baseline_root/f'all-seed{seed}.json')
        if baseline['contract']['init'] != init_hash:
            raise ValueError('Downstream initial state does not match old all-column reference')
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        expected_streams = None
        for arm in ARMS:
            path = output/f'{arm}-seed{seed}.json'
            cols = selections[arm]['selected']['columns']
            contract = dict(seed=seed,initial_weights_sha256=init_hash,columns=cols,
                            metadata=meta,epochs=list(fair.LONG_EPOCHS),batch=fair.LONG_BATCH,
                            lr=wide.PEAK_LR,warmup_epochs=wide.WARMUP_EPOCHS,
                            source_init=original_init.as_posix())
            if path.exists():
                result = matrix.read(path)
                if result['contract'] != contract:
                    raise ValueError('Stale downstream branch')
            else:
                print(f'{folder.name}: common downstream {arm} seed={seed}',flush=True)
                with torch.cuda.stream(stream):
                    model = fair.wide_model(meta['expanded_width'],7).cuda()
                    record = wide.train(model,state,x,y,meta,cols,seed,stream)
                torch.cuda.current_stream().wait_stream(stream)
                result = dict(arm=arm,contract=contract,**record)
                shared.write_json(path,result)
                del model
                torch.cuda.empty_cache()
            streams = [(point['batch_rng'],point['dropout']) for point in result['validation']]
            if expected_streams is None:
                expected_streams = streams
            elif streams != expected_streams:
                raise AssertionError('Downstream random streams are not paired')
            records.append(result)
        del state
    shared.write_json(output/'summary.json',dict(records=records))


def covertype(args):
    for expansion,fraction in CONDITIONS:
        name = f'covtype-{expansion}-{int(fraction*100)}'
        folder = args.output/name
        print(f'LOAD {name}',flush=True)
        raw_x,raw_y,meta = tabular.load_case(args.data_root,'covtype',expansion=expansion,fraction=fraction)
        old = matrix.read(args.real_baseline/name/'flow.json')
        for key in ('source_sha1','split_sha256','expanded_width','split_sizes'):
            if meta[key] != old[key]:
                raise ValueError(f'Real-data reference changed: {key}')
        meta['array_sha256'] = dict(x={k:fingerprint(v) for k,v in raw_x.items()},
                                    y={k:fingerprint(v) for k,v in raw_y.items()})
        x = {k:torch.from_numpy(v).cuda() for k,v in raw_x.items()}
        y = {k:torch.as_tensor(v,device='cuda',dtype=torch.long) for k,v in raw_y.items()}
        del raw_x,raw_y
        gc.collect()
        selections = train_case(folder,x,y,meta,classes=7,budget=meta['original_width'])
        common_downstream(folder,x,y,meta,selections,args.downstream_baseline/name)
        del x,y,selections
        gc.collect()
        torch.cuda.empty_cache()


def synthetic(args):
    for dimension in (1024,2048):
        for task,task_index in (('ring',1),('xor',0)):
            # A common 2048-column noise stock makes 512/1024/2048 nested in raw-column order.
            rng = np.random.default_rng(np.random.SeedSequence([0,512,task_index]))
            stock = (2*rng.random((1000,1536))-1).astype(np.float32)
            for fold in range(6):
                source = args.synthetic_root/f'{task}-fold{fold}.npz'
                folder = args.output/f'{task}-{dimension}-fold{fold}'
                with np.load(source,allow_pickle=False) as case:
                    original = case['x'].astype(np.float32)
                    raw = np.column_stack((original,stock[:,:dimension-512]))
                    permutation = np.random.default_rng(np.random.SeedSequence([0,dimension,fold,task_index,1219])).permutation(dimension)
                    fit_order = np.random.default_rng(15).permutation(case['train'])
                    split = dict(train=fit_order[128:],val=fit_order[:128],test=case['test'].copy())
                    labels = case['y'].copy()
                    support = np.flatnonzero(permutation<2)
                    metadata = dict(task=task,dimension=dimension,data_seed=0,fold=fold,
                                    source_512=source.as_posix(),source_sha256=matrix.stamp(source),
                                    raw_x_sha256=fingerprint(raw),y_sha256=fingerprint(labels),
                                    split_sha256={k:fingerprint(v) for k,v in split.items()},
                                    permutation=permutation.tolist(),support=support.tolist(),
                                    nested_noise_stock='seed sequence [0,512,task_index], 1000x1536, prefix',
                                    split_sizes={k:len(v) for k,v in split.items()})
                folder.mkdir(parents=True,exist_ok=True)
                shared.write_json(folder/'data-identity.json',metadata)
                all_x = torch.from_numpy(raw[:,permutation].copy()).cuda()
                all_y = torch.as_tensor(labels,device='cuda',dtype=torch.long)
                x = {k:all_x[v] for k,v in split.items()}
                y = {k:all_y[v] for k,v in split.items()}
                train_case(folder,x,y,metadata,classes=2,support=torch.as_tensor(support,device='cuda'))
                del x,y,all_x,all_y,raw,original
                gc.collect()
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data-root',type=Path,default=Path('.tmp/downstream-baselines-auto-20261211/data'))
    parser.add_argument('--real-baseline',type=Path,default=Path('.tmp/downstream-expansion-matrix-20261217'))
    parser.add_argument('--downstream-baseline',type=Path,default=Path('.tmp/downstream-wide-matrix-20261217'))
    parser.add_argument('--synthetic-root',type=Path,default=Path('.tmp/all-baselines-512-20261128/cases'))
    parser.add_argument('--stage',choices=('all','real','synthetic'),default='all')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback')
    torch.cuda.set_per_process_memory_fraction(.6)
    args.output.mkdir(parents=True,exist_ok=True)
    files = [Path(__file__),Path(shared.__file__),Path(core.__file__),Path(tabular.__file__),
             Path(wide.__file__),Path(fair.__file__),Path('src/deep_regularization/discrete_label_flow.py')]
    protocol = dict(stage=args.stage,arms=ARMS,device=torch.cuda.get_device_name(),torch=torch.__version__,
                    sources={p.as_posix():matrix.stamp(p) for p in files},classes=7,
                    covertype_conditions=CONDITIONS,synthetic_dimensions=[1024,2048],folds=list(range(6)),
                    data_seed=0,model_seed=0,downstream_seeds=[1,2,3],
                    x_steps=1500,y_steps=3000,admm_steps=6000,c_candidates=3,
                    selection='minimum own task loss on inner validation; never use outer labels or truth',
                    score='A*abs(g)',warmup_dropout=.5,admm_dropout=0.,lr=.001,
                    downstream='same historical 384/256/128 MLP, identical saved initial weights, batch/dropout streams',
                    synthetic_reference_512='.tmp/discrete-label-gpu-20261219-r2',
                    noise_extension='nested extra columns; original 512 values, Y, train/val/test unchanged')
    protocol = json.loads(json.dumps(protocol))
    path = args.output/'protocol.json'
    if path.exists() and matrix.read(path) != protocol:
        raise ValueError('Cannot resume with a changed protocol or source')
    shared.write_json(path,protocol)
    shared.cuda_contracts(args.output,classes=2)
    shared.cuda_contracts(args.output,classes=7)
    if args.stage in ('all','real'):
        covertype(args)
    if args.stage in ('all','synthetic'):
        synthetic(args)
    shared.write_json(args.output/'completed.json',dict(stage=args.stage,status='completed'))


if __name__ == '__main__':
    main()
