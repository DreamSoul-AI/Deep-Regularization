"""18 paired Fold at 2048D: original positive Auto C, then 6000->12000 continuation."""

import argparse
from copy import deepcopy
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import torch
import numpy as np

from src.deep_regularization.discrete_label_flow import CategoricalLabelEndpoint
from . import admm_lr_flow_core as core
from . import compare_discrete_label_gpu as shared
from . import compare_discrete_label_extended as extended
from . import compare_flow_postwarm_paired as paired
from .check_flow_fisher_init import flow_penalties
from .prepare_discrete_label_comparison import fingerprint
from .ranking_seed_sweep import generate_cases


ARMS=shared.ARMS


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save_checkpoint(path,value):
    if path.exists():
        raise FileExistsError(path)
    temporary=path.with_suffix(f'.{os.getpid()}.partial')
    torch.save(value,temporary)
    temporary.replace(path)


def continue_segment(model,arm,x,y,opt,initial_aux,*,offset=6000,steps=6000,seed=93,c,observe=None):
    """Carry optimizer/Z/u; continue independent random streams instead of resetting them."""
    start=time.perf_counter()
    full=shared.draw_paths(y,offset+steps,x.shape[1],seed,0.,classes=getattr(model,'classes',2))
    rows,times,target,epsilon,state,mask=[v[offset:].clone() for v in full]
    del full
    spatial=shared.spatial(x)
    temporal=core.temporal_basis(times)
    index=torch.zeros(1,dtype=torch.long,device=x.device)
    z,u=(v.detach().clone() for v in initial_aux)

    def backward():
        ids=rows.index_select(0,index).squeeze(0)
        t=times.index_select(0,index).squeeze(0)
        basis=(spatial.index_select(0,ids)[...,None]*temporal.index_select(0,index).reshape(256,1,1,4)).flatten(-2)
        loss=shared.endpoint_loss(model,arm,basis,t,target.index_select(0,index).squeeze(0),
                                  epsilon.index_select(0,index).squeeze(0),state.index_select(0,index).squeeze(0),
                                  mask.index_select(0,index).squeeze(0))
        loss=loss+.5*core.RHO*(model.gate-z+u).square().sum()
        opt.zero_grad(set_to_none=False)
        loss.backward()
        return loss

    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            loss=backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        loss=backward()
    trace=[]
    for step in range(1,steps+1):
        index.fill_(step-1)
        graph.replay()
        opt.step()
        if step%core.PROX_INTERVAL==0 or step==steps:
            core.update_ratio_admm(model,z,u,c)
        if observe is not None and (step in (32,256,1024,3000) or step==steps):
            trace.append(dict(step=offset+step,**observe(z,u)))
    torch.cuda.synchronize()
    value=float(loss.detach())
    if not np.isfinite(value):
        raise FloatingPointError('Non-finite continuation')
    return dict(steps=steps,offset=offset,seconds=time.perf_counter()-start,final_objective=value,trace=trace),z,u


def cuda_contracts(output, *, classes=2):
    """Compare continuation with eager tail updates and verify six random-stream prefixes."""
    torch.manual_seed(81)
    x=torch.randn(40,8,device='cuda')
    y=(torch.arange(40,device='cuda')%classes).long()
    short=shared.draw_paths(y,6000,8,93,0.,classes=classes)
    long=shared.draw_paths(y,12000,8,93,0.,classes=classes)
    prefix=[bool(torch.equal(a,b[:6000])) for a,b in zip(short,long)]
    if not all(prefix):
        raise AssertionError('6000/12000 random paths have a different prefix')
    del short,long
    checks=[]
    for arm in ARMS:
        torch.manual_seed(81)
        base=shared.make_gaussian_model(8,classes,hidden_width=16).cuda()
        model=deepcopy(base) if arm==ARMS[1] else CategoricalLabelEndpoint(base,classes).cuda()
        opt=core.cuda_optimizer(model.parameters())
        _,z,u=shared.train_segment(model,arm,x,y,opt,8,seed=93,c=.001)
        reference=deepcopy(model)
        ref_opt=core.cuda_optimizer(reference.parameters())
        ref_opt.load_state_dict(deepcopy(opt.state_dict()))
        rz,ru=z.clone(),u.clone()
        paths=shared.draw_paths(y,16,8,93,0.,classes=classes)
        for step in range(8,16):
            rows,t,target,epsilon,state,mask=(v[step] for v in paths)
            basis_fn=reference.basis32 if arm==ARMS[1] else reference.backbone.basis32
            loss=shared.endpoint_loss(reference,arm,basis_fn(x[rows],t),t,target,epsilon,state,mask)
            loss=loss+.5*core.RHO*(reference.gate-rz+ru).square().sum()
            ref_opt.zero_grad(set_to_none=False)
            loss.backward()
            ref_opt.step()
        core.update_ratio_admm(reference,rz,ru,.001)
        _,z2,u2=continue_segment(model,arm,x,y,opt,(z,u),offset=8,steps=8,seed=93,c=.001)
        delta=max(float((a.detach()-b.detach()).abs().max()) for a,b in zip(model.parameters(),reference.parameters()))
        aux=max(float((z2-rz).abs().max()),float((u2-ru).abs().max()))
        if max(delta,aux)>3e-6:
            raise AssertionError('Continuation differs from eager tail')
        step_values={float(s['step']) for s in opt.state.values()}
        if step_values!={16.}:
            raise AssertionError('Optimizer moments or step counter reset')
        checks.append(dict(arm=arm,model_max_abs=delta,auxiliary_max_abs=aux,optimizer_steps=16))
    filename = 'cuda-continuation-contracts.json' if classes == 2 else f'cuda-continuation-k{classes}.json'
    shared.write_json(output/filename,dict(prefix_equal=prefix,checks=checks))


def cases(reference):
    for data_seed in (0,1,2):
        for task,index in (('ring',1),('xor',0)):
            if data_seed==0:
                for fold in range(6):
                    x,y,support,old_contract=paired.data_case(reference,task,fold)
                    yield data_seed,task,fold,x,y,support,old_contract['metadata']
            else:
                stock=(2*np.random.default_rng(np.random.SeedSequence([data_seed,512,index])).random((1000,1536))-1).astype(np.float32)
                for fold,case in enumerate(generate_cases(data_seed,task,512)):
                    raw=np.column_stack((case['x'].astype(np.float32),stock))
                    permutation=np.random.default_rng(np.random.SeedSequence([data_seed,2048,fold,index,1219])).permutation(2048)
                    order=np.random.default_rng(15).permutation(case['train'])
                    parts=dict(train=order[128:],val=order[:128],test=case['test'])
                    support=np.flatnonzero(permutation<2)
                    meta=dict(task=task,dimension=2048,data_seed=data_seed,fold=fold,
                              raw_x_sha256=fingerprint(raw),y_sha256=fingerprint(case['y']),
                              split_sha256={k:fingerprint(v) for k,v in parts.items()},
                              permutation=permutation.tolist(),support=support.tolist(),
                              split_sizes={k:len(v) for k,v in parts.items()},
                              generator='existing generate_cases(seed,task,512), same Ring/XOR definitions; nested extra 1536 columns')
                    all_x=torch.from_numpy(raw[:,permutation].copy()).cuda()
                    all_y=torch.as_tensor(case['y'],device='cuda',dtype=torch.long)
                    yield data_seed,task,fold,{k:all_x[v] for k,v in parts.items()},\
                        {k:all_y[v] for k,v in parts.items()},torch.as_tensor(support,device='cuda'),meta


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path('.tmp/discrete-label-extended-20261219'))
    parser.add_argument('--warm-reference',type=Path,default=Path('.tmp/flow-postwarm-paired-20261219'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.cuda.set_per_process_memory_fraction(.6)
    args.output.mkdir(parents=True,exist_ok=True)
    for path,digest in read(args.reference/'protocol.json')['sources'].items():
        if sha256(Path(path).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Frozen reference dependency changed: {path}')
    source_paths=[Path(__file__),Path(shared.__file__),Path(extended.__file__),Path(paired.__file__),Path(core.__file__),
                  Path('src/deep_regularization/feature_selection_data.py'),Path('studies/feature_ranking/ranking_seed_sweep.py')]
    protocol=dict(dimension=2048,data_seeds=[0,1,2],model_seeds='matched to data seed; paired across objectives',folds=list(range(6)),
                  arms=list(ARMS),head_seed='177 + data_seed',warmup=[1500,3000],warmup_feature_dropout=.5,
                  X_learning_rate='unchanged cosine .001 to .00003',Y_and_ADMM_learning_rate='constant .001',
                  admm_budgets=[6000,12000],first_budget_auto='original three positive C; minimum native inner validation',
                  second_budget='lock the C chosen at 6000; continue same model/AdamW/Z/u with fresh tail RNG',
                  cadence='each 6000-step segment updates Z/u every32 and at its end, preserving old 6000 endpoint',
                  no_C0_or_warm_guard_in_main_selection=True,feature_score='A*abs(g)',lr=.001,rho=.03,
                  sample_sizes='1000 total; 705/706 fitting,128 inner validation,166/167 outer test',
                  seed0='original six Fold, raw short results reused; selected path replay needed because terminal optimizer was not saved',
                  sources={str(p):sha256(p.read_bytes()).hexdigest() for p in source_paths})
    p=args.output/'protocol.json'
    if p.exists() and read(p)!=protocol:
        raise ValueError('Changed duration protocol')
    shared.write_json(p,protocol)
    cuda_contracts(args.output)
    summaries=[]
    for seed,task,fold,x,y,support,meta in cases(args.reference):
        name=f'seed{seed}-{task}-2048-fold{fold}'
        folder=args.output/name
        folder.mkdir(exist_ok=True)
        if all((folder/f'{arm}.json').exists() for arm in ARMS):
            for arm in ARMS:
                r=read(folder/f'{arm}.json')
                if r['metadata']!=meta:
                    raise ValueError('Changed completed data case')
                summaries.append(dict(case=name,arm=arm,short=r['short']['top2_hits'],long=r['long']['top2_hits']))
            continue
        base=None
        x_report=None
        if seed!=0:
            torch.manual_seed(seed)
            base=shared.make_gaussian_model(2048,2).cuda()
            xp=folder/'shared-X.pt'
            if xp.exists():
                saved=torch.load(xp,map_location='cuda',weights_only=True)
                if saved['metadata']!=meta: raise ValueError('Changed X checkpoint')
                base.load_state_dict(saved['model']); x_report=saved['report']
                del saved
            else:
                print(f'{name}: shared X pretraining',flush=True)
                x_report=extended.pretrain(base,x['train'],x['val'])
                save_checkpoint(xp,dict(model=base.state_dict(),metadata=meta,report=x_report))
        for arm in ARMS:
            destination=folder/f'{arm}.json'
            if destination.exists():
                r=read(destination)
                if r['metadata']!=meta: raise ValueError('Changed completed branch')
                summaries.append(dict(case=name,arm=arm,short=r['short']['top2_hits'],long=r['long']['top2_hits']))
                continue
            torch.manual_seed(seed)
            template=shared.make_gaussian_model(2048,2).cuda() if seed==0 else deepcopy(base)
            model=template if arm==ARMS[1] else CategoricalLabelEndpoint(template,2,head_seed=177+seed).cuda()
            opt=core.cuda_optimizer(model.parameters())
            warm_path=(args.warm_reference/f'{task}-2048-fold{fold}'/f'{arm}-warm.pt') if seed==0 else folder/f'{arm}-warm.pt'
            if seed==0 and not warm_path.exists():
                raise FileNotFoundError(f'Required original warm checkpoint missing: {warm_path}')
            if warm_path.exists():
                if seed==0:
                    old_pair=read(args.warm_reference/f'{task}-2048-fold{fold}'/f'{arm}.json')
                    if sha256(warm_path.read_bytes()).hexdigest()!=old_pair['warm_checkpoint_sha256']:
                        raise ValueError('Original warm checkpoint hash changed')
                warm_saved=torch.load(warm_path,map_location='cuda',weights_only=True)
                model.load_state_dict(warm_saved['model']); opt.load_state_dict(warm_saved['optimizer'])
                if seed!=0 and warm_saved['metadata']!=meta: raise ValueError('Changed warm checkpoint')
                del warm_saved
            else:
                print(f'{name} {arm}: Y warmup',flush=True)
                shared.train_segment(model,arm,x['train'],y['train'],opt,3000,seed=17,dropout=.5)
                save_checkpoint(warm_path,dict(model=model.state_dict(),optimizer=opt.state_dict(),metadata=meta,arm=arm))
            warm=shared.readout(model,support)
            warm['validation_loss']=shared.validation(model,arm,x['val'],y['val'])
            initial=deepcopy(model.state_dict()); initial_opt=deepcopy(opt.state_dict())
            old=read(args.reference/f'{task}-2048-fold{fold}'/f'{arm}.json') if seed==0 else None
            grid=[c['c'] for c in old['candidates']] if old else None
            if grid is None:
                with torch.no_grad(): grid=flow_penalties(model).tolist()
            short_checkpoint=folder/f'{arm}-6000.pt'
            selection_path=folder/f'{arm}-selection.json'
            if short_checkpoint.exists():
                saved=torch.load(short_checkpoint,map_location='cuda',weights_only=True)
                if saved['metadata']!=meta: raise ValueError('Changed short checkpoint data')
                selection=read(selection_path) if selection_path.exists() else saved['selection']
                if not selection_path.exists(): shared.write_json(selection_path,selection)
                model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
                z,u=saved['z'],saved['dual']
                short=selection['short']; candidates=selection['candidates']; c=selection['c']
                replay=selection.get('seed0_replay')
                del saved
            else:
                candidates=[]; best=None; best_loss=float('inf'); replay=None
                indices=[old['selected_index']] if old else list(range(3))
                for index in indices:
                    c=grid[index]
                    model.load_state_dict(initial); opt.load_state_dict(deepcopy(initial_opt))
                    print(f'{name} {arm}: Auto trial {index}, C={c:.7g}, 6000 steps',flush=True)
                    trace,z,u=shared.train_segment(model,arm,x['train'],y['train'],opt,6000,seed=93,c=c,
                                                  observe=lambda z,u:shared.readout(model,support,z,u))
                    result=dict(c=c,validation_loss=shared.validation(model,arm,x['val'],y['val']),
                                training=trace,**shared.readout(model,support,z,u))
                    if old:
                        replay=paired.compare_checkpoint(model,z,u,args.reference/f'{task}-2048-fold{fold}'/f'{arm}.pt')
                        replay['readout']=paired.differences(result,old['selected'],('gate','A','scores','z','dual'))
                        if not replay['within_tolerance'] or not replay['readout']['within_tolerance']:
                            raise AssertionError('Seed0 short prefix failed reproduction; retained output, no pooling')
                        candidates=old['candidates']
                    else:
                        candidates.append(result)
                    if result['validation_loss']<best_loss:
                        best_loss=result['validation_loss']
                        best=dict(model=deepcopy(model.state_dict()),optimizer=deepcopy(opt.state_dict()),
                                  z=z.clone(),dual=u.clone(),c=c,short=result)
                chosen=min(range(3),key=lambda i:candidates[i]['validation_loss'])
                c=grid[chosen]
                if best['c']!=c: raise AssertionError('C selection differs from native validation minimum')
                model.load_state_dict(best['model']);opt.load_state_dict(best['optimizer']);z,u=best['z'],best['dual']
                short=candidates[chosen]
                selection=dict(c=c,candidates=candidates,short=short,seed0_replay=replay)
                save_checkpoint(short_checkpoint,dict(model=model.state_dict(),optimizer=opt.state_dict(),z=z,dual=u,metadata=meta,c=c,selection=selection))
                shared.write_json(selection_path,selection)
                del best
            print(f'{name} {arm}: continue locked C={c:.7g} to 12000',flush=True)
            trace,z,u=continue_segment(model,arm,x['train'],y['train'],opt,(z,u),c=c,
                                       observe=lambda z,u:shared.readout(model,support,z,u))
            long=dict(c=c,validation_loss=shared.validation(model,arm,x['val'],y['val']),
                      training=trace,**shared.readout(model,support,z,u))
            save_checkpoint(folder/f'{arm}-12000.pt',dict(model=model.state_dict(),optimizer=opt.state_dict(),z=z,dual=u,metadata=meta,c=c))
            record=dict(seed=seed,model_seed=seed,task=task,fold=fold,arm=arm,metadata=meta,warm=warm,
                        warm_reference=warm_path.as_posix(),grid=grid,selected_c=c,candidates=candidates,
                        short=short,long=long,seed0_replay=replay,x_pretraining=x_report)
            shared.write_json(destination,record)
            summaries.append(dict(case=name,arm=arm,short=short['top2_hits'],long=long['top2_hits']))
            print(f"DONE {name} {arm}: 6000={short['truth_ranks']};12000={long['truth_ranks']}",flush=True)
            del model,opt,template,initial,initial_opt,record
            gc.collect();torch.cuda.empty_cache()
        del base,x,y
        gc.collect();torch.cuda.empty_cache()
    shared.write_json(args.output/'completed.json',dict(status='completed',models=len(summaries),rows=summaries))


if __name__=='__main__':
    main()
