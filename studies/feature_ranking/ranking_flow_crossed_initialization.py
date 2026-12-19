"""Full crossed data/initialization study; default is a no-training preflight.

--execute additionally requires a running GPU registration for this exact PID.
The existing model, Auto C, optimization and continuation functions are reused.
"""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

from . import flow_crossed_data as contract


def preflight(plan,output):
    jobs,cases,locks=contract.load_plan(plan)
    accepted=contract.read(Path(plan)/'independent-acceptance.json')
    assert accepted['status']=='accepted'
    proof=dict(status='preflight_only',training_started=False,jobs=len(jobs),reused=108,new=216,
               data_cases=len(cases),evaluation_cases=len(locks),lease_required_for_execute=True,
               sources={str(p):contract.digest(p) for p in (Path(__file__),Path(contract.__file__))},
               execution_validation='not GPU-run in this preparation stage')
    output.mkdir(parents=True,exist_ok=True)
    (output/'preflight.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
    return jobs,cases,locks


def execute(args,jobs,cases):
    # Gate before importing ML code or initializing CUDA.
    contract.progress(args.output,phase='verify_live_GPU_registration')
    lease=contract.validate_lease(args.lease_receipt,os.getpid())
    frozen=contract.read(args.plan/'engineering-sources.json')
    for p,h in frozen.items():assert contract.digest(p)==h,'Execution preparation source changed'
    import torch
    from copy import deepcopy
    import gc
    from . import compare_discrete_label_gpu as shared
    from . import compare_discrete_label_extended as extended
    from . import admm_lr_flow_core as core
    from .ranking_flow_seed_duration import continue_segment,save_checkpoint,cuda_contracts
    from .check_flow_fisher_init import flow_penalties
    from src.deep_regularization.discrete_label_flow import CategoricalLabelEndpoint

    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required for training')
    torch.cuda.set_per_process_memory_fraction(.6)
    baseline=contract.read(args.reference/'protocol.json')
    for p,h in baseline['sources'].items():assert contract.digest(p)==h
    for entry in contract.read(args.reference/'source-snapshots.json'):
        assert contract.digest(entry['source'])==entry['sha256'],'Frozen baseline dependency changed'
    protocol=dict(plan_sha256=contract.digest(args.plan/'protocol.json'),jobs_sha256=contract.digest(args.plan/'jobs.csv'),
                  source_sha256=contract.digest(Path(__file__)),adapter_sha256=contract.digest(Path(contract.__file__)),
                  baseline_protocol_sha256=contract.digest(args.reference/'protocol.json'),
                  objective='original full crossed initialization study; all 324 selectors',
                  dimension=2048,seeds=[0,1,2],budgets=[6000,12000],feature_score='A*abs(g)',
                  auto='three original positive C after each Y warmup; native inner validation; lock chosen C for tail',
                  shared_training_streams=dict(Y=17,ADMM=93),initialization='independent data_seed and model seed',
                  auxiliary_cadence='32 and at each 6000 segment end',warmup=[1500,3000],dropout=.5)
    path=args.output/'protocol.json'
    if path.exists():assert contract.read(path)==protocol,'Changed execution protocol'
    else:shared.write_json(path,protocol)
    shared.write_json(args.output/'actual-lease.json',lease)
    cuda_contracts(args.output)
    # Reused terminal states must still match the original full-hash receipts.
    with (args.plan/'reused-checkpoints.csv').open() as f:
        import csv
        for entry in csv.DictReader(f):assert contract.digest(entry['path'])==entry['sha256']
    groups=defaultdict(list)
    for row in jobs:groups[row['case'],int(row['initialization_seed'])].append(row)
    completed=[]
    for (case_key,init_seed),rows in groups.items():
        meta=cases[case_key];data_seed=meta['data_seed']
        contract.progress(args.output,phase='case',case=case_key,initialization_seed=init_seed)
        folder=contract.index_path(args.output,rows[0]).parent;folder.mkdir(exist_ok=True)
        if init_seed==data_seed:
            for row in rows:
                source=Path(row['reusable_result']);old=contract.read(source)
                assert contract.digest(source)==row['reusable_result_sha256'] and old['metadata']==meta
                index=dict(status='reused',data_seed=data_seed,initialization_seed=init_seed,arm=row['arm'],
                           task=meta['task'],fold=meta['fold'],metadata=meta,
                           result=source.as_posix(),result_sha256=contract.digest(source),
                           checkpoints={stage:row[f'{stage}_checkpoint'] for stage in ('warm','short','long')})
                index['checkpoint_sha256']={k:contract.digest(v) for k,v in index['checkpoints'].items()}
                shared.write_json(contract.index_path(args.output,row),index);completed.append(index)
            continue
        if all(contract.index_path(args.output,r).exists() for r in rows):
            for row in rows:
                index=contract.read(contract.index_path(args.output,row))
                assert index['metadata']==meta and index['initialization_seed']==init_seed
                assert contract.digest(index['result'])==index['result_sha256']
                completed.append(index)
            continue
        ax,ay=contract.load_arrays(meta)
        x={k:torch.from_numpy(v).cuda() for k,v in ax.items()}
        y={k:torch.from_numpy(v).cuda() for k,v in ay.items()}
        support=torch.tensor(meta['support'],device='cuda')
        del ax,ay
        torch.manual_seed(init_seed)
        base=shared.make_gaussian_model(2048,2).cuda()
        xp=folder/'shared-X.pt'
        if xp.exists():
            cp=torch.load(xp,map_location='cuda',weights_only=True)
            assert cp['metadata']==meta and cp['initialization_seed']==init_seed
            base.load_state_dict(cp['model']);x_report=cp['report'];del cp
        else:
            x_report=extended.pretrain(base,x['train'],x['val'])
            save_checkpoint(xp,dict(model=base.state_dict(),metadata=meta,initialization_seed=init_seed,report=x_report))
        for row in rows:
            index_path=contract.index_path(args.output,row)
            if index_path.exists():
                index=contract.read(index_path);assert index['metadata']==meta and index['initialization_seed']==init_seed
                assert contract.digest(index['result'])==index['result_sha256']
                completed.append(index);continue
            arm=row['arm'];torch.manual_seed(init_seed)
            contract.progress(args.output,phase='Y_warmup',case=case_key,initialization_seed=init_seed,arm=arm)
            template=deepcopy(base)
            model=template if arm==shared.ARMS[1] else CategoricalLabelEndpoint(template,2,head_seed=177+init_seed).cuda()
            opt=core.cuda_optimizer(model.parameters())
            warm_path=folder/f'{arm}-warm.pt'
            if warm_path.exists():
                cp=torch.load(warm_path,map_location='cuda',weights_only=True)
                assert cp['metadata']==meta and cp['initialization_seed']==init_seed
                model.load_state_dict(cp['model']);opt.load_state_dict(cp['optimizer']);del cp
            else:
                shared.train_segment(model,arm,x['train'],y['train'],opt,3000,seed=17,dropout=.5)
                save_checkpoint(warm_path,dict(model=model.state_dict(),optimizer=opt.state_dict(),metadata=meta,initialization_seed=init_seed))
            warm=dict(validation_loss=shared.validation(model,arm,x['val'],y['val']),**shared.readout(model,support))
            short_path=folder/f'{arm}-6000.pt';long_path=folder/f'{arm}-12000.pt'
            if short_path.exists():
                cp=torch.load(short_path,map_location='cuda',weights_only=True)
                assert cp['metadata']==meta and cp['initialization_seed']==init_seed
                selection=cp['selection'];model.load_state_dict(cp['model']);opt.load_state_dict(cp['optimizer'])
                z,u=cp['z'],cp['dual'];del cp
            else:
                initial=deepcopy(model.state_dict());initial_opt=deepcopy(opt.state_dict())
                with torch.no_grad():grid=flow_penalties(model).tolist()
                candidates=[];best=None;best_value=float('inf')
                for c in grid:
                    contract.progress(args.output,phase='positive_C_trial',case=case_key,initialization_seed=init_seed,arm=arm,c=c)
                    model.load_state_dict(initial);opt.load_state_dict(deepcopy(initial_opt))
                    trace,z,u=shared.train_segment(model,arm,x['train'],y['train'],opt,6000,seed=93,c=c,
                                                  observe=lambda z,u:shared.readout(model,support,z,u))
                    result=dict(c=c,validation_loss=shared.validation(model,arm,x['val'],y['val']),training=trace,
                                **shared.readout(model,support,z,u))
                    candidates.append(result)
                    if result['validation_loss']<best_value:
                        best_value=result['validation_loss'];best=(deepcopy(model.state_dict()),deepcopy(opt.state_dict()),z.clone(),u.clone())
                chosen=min(range(3),key=lambda i:candidates[i]['validation_loss'])
                model.load_state_dict(best[0]);opt.load_state_dict(best[1]);z,u=best[2:]
                selection=dict(grid=grid,candidates=candidates,short=candidates[chosen],c=grid[chosen])
                save_checkpoint(short_path,dict(model=model.state_dict(),optimizer=opt.state_dict(),z=z,dual=u,
                                               metadata=meta,initialization_seed=init_seed,selection=selection))
                del initial,initial_opt,best
            c=selection['c']
            if long_path.exists():
                cp=torch.load(long_path,map_location='cuda',weights_only=True)
                assert cp['metadata']==meta and cp['initialization_seed']==init_seed
                assert cp['selected_c']==c
                long=cp['result'];del cp
            else:
                contract.progress(args.output,phase='locked_C_tail',case=case_key,initialization_seed=init_seed,arm=arm,c=c)
                trace,z,u=continue_segment(model,arm,x['train'],y['train'],opt,(z,u),c=c,
                                           observe=lambda z,u:shared.readout(model,support,z,u))
                long=dict(c=c,validation_loss=shared.validation(model,arm,x['val'],y['val']),training=trace,
                          **shared.readout(model,support,z,u))
                save_checkpoint(long_path,dict(model=model.state_dict(),optimizer=opt.state_dict(),z=z,dual=u,
                                              metadata=meta,initialization_seed=init_seed,selected_c=c,result=long))
            result_path=folder/f'{arm}.json'
            result=dict(seed=data_seed,model_seed=init_seed,data_seed=data_seed,initialization_seed=init_seed,
                        task=meta['task'],fold=meta['fold'],arm=arm,metadata=meta,warm=warm,
                        warm_reference=warm_path.as_posix(),selected_c=c,grid=selection['grid'],
                        candidates=selection['candidates'],short=selection['short'],long=long,x_pretraining=x_report)
            shared.write_json(result_path,result)
            index=dict(status='trained',data_seed=data_seed,initialization_seed=init_seed,arm=arm,
                       task=meta['task'],fold=meta['fold'],metadata=meta,
                       result=result_path.as_posix(),result_sha256=contract.digest(result_path),
                       checkpoints=dict(warm=warm_path.as_posix(),short=short_path.as_posix(),long=long_path.as_posix()))
            index['checkpoint_sha256']={k:contract.digest(v) for k,v in index['checkpoints'].items()}
            shared.write_json(index_path,index);completed.append(index)
            print(f"DONE {meta['task']}/data{data_seed}/init{init_seed}/Fold{meta['fold']}/{arm}",flush=True)
            del model,opt,template,result;gc.collect();torch.cuda.empty_cache()
        del base,x,y;gc.collect();torch.cuda.empty_cache()
    assert len(completed)==324
    shared.write_json(args.output/'completed.json',dict(status='completed',selectors=324,reused=108,trained=216,index=completed))
    contract.progress(args.output,phase='completed',selectors=324,reused=108,trained=216)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('.tmp/flow-crossed-init-plan-20261219'))
    p.add_argument('--reference',type=Path,default=Path('.tmp/flow-seeds-duration-2048-20261219'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    p.add_argument('--lease-receipt',type=Path)
    args=p.parse_args()
    jobs,cases,_=preflight(args.plan,args.output)
    if not args.execute:
        print(json.dumps(dict(status='preflight_only',jobs=len(jobs),training_started=False)));return
    try:execute(args,jobs,cases)
    except Exception as error:
        contract.failure(args.output,error);raise


if __name__=='__main__':main()
