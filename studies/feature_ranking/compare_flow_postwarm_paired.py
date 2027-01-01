"""2048D Ring/XOR: reconstruct fixed warm starts and pair C=0 with locked Auto C."""

import argparse
from copy import deepcopy
import gc
from hashlib import sha256
import json
from pathlib import Path

import torch
import numpy as np

from src.deep_regularization.discrete_label_flow import CategoricalLabelEndpoint
from . import compare_discrete_label_gpu as shared
from . import compare_discrete_label_extended as extended
from . import admm_lr_flow_core as core
from .prepare_discrete_label_comparison import fingerprint


ARMS=shared.ARMS
TOLERANCE=1e-6


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def differences(fresh,old,fields=('gate','A','scores')):
    values={field:float(np.max(np.abs(np.asarray(fresh[field])-np.asarray(old[field])))) for field in fields}
    values['same_truth_ranks']=fresh['truth_ranks']==old['truth_ranks']
    values['within_tolerance']=all(values[field]<=TOLERANCE for field in fields) and values['same_truth_ranks']
    return values


@torch.no_grad()
def x_only_validation(model,arm,x,y):
    """Diagnostic conditional-Y risk from an independent source at t=0; not used to select C."""
    t=x.new_zeros((len(x),1))
    basis_fn=model.basis32 if arm==ARMS[1] else model.backbone.basis32
    basis=basis_fn(x,t)
    mask=torch.ones_like(model.gate)
    if arm==ARMS[1]:
        rng=torch.Generator().manual_seed(880)
        errors=[shared.endpoint_loss(model,arm,basis,t,y,
                                     torch.randn((len(x),1),generator=rng).to(x),
                                     torch.zeros_like(y),mask) for _ in range(4)]
    elif arm==ARMS[2]:
        errors=[shared.endpoint_loss(model,arm,basis,t,y,torch.zeros_like(t),
                                     torch.full_like(y,state),mask) for state in (0,1)]
    else:
        errors=[shared.endpoint_loss(model,arm,basis,t,y,torch.zeros_like(t),torch.zeros_like(y),mask)]
    return float(torch.stack(errors).mean())


def data_case(reference,task,fold):
    folder=reference/f'{task}-2048-fold{fold}'
    contract=read(folder/'contract.json')
    meta=contract['metadata']
    source=Path(meta['source_512'])
    if sha256(source.read_bytes()).hexdigest()!=meta['source_sha256']:
        raise ValueError('Original data file changed')
    with np.load(source,allow_pickle=False) as case:
        stock=(2*np.random.default_rng(np.random.SeedSequence([0,512,1 if task=='ring' else 0])).random((1000,1536))-1).astype(np.float32)
        raw=np.column_stack((case['x'].astype(np.float32),stock))
        labels=case['y'].copy()
        order=np.random.default_rng(15).permutation(case['train'])
        parts=dict(train=order[128:],val=order[:128],test=case['test'].copy())
    if (fingerprint(raw)!=meta['raw_x_sha256'] or fingerprint(labels)!=meta['y_sha256']
        or {k:fingerprint(v) for k,v in parts.items()}!=meta['split_sha256']):
        raise ValueError('Reconstructed data or row split differs')
    permutation=np.asarray(meta['permutation'])
    all_x=torch.from_numpy(raw[:,permutation].copy()).cuda()
    all_y=torch.as_tensor(labels,device='cuda',dtype=torch.long)
    return ({k:all_x[v] for k,v in parts.items()},
            {k:all_y[v] for k,v in parts.items()},
            torch.as_tensor(meta['support'],device='cuda',dtype=torch.long),contract)


@torch.no_grad()
def compare_checkpoint(model,z,dual,path):
    original=torch.load(path,map_location='cuda',weights_only=True)
    current=model.state_dict()
    if set(current)!=set(original['model']):
        raise ValueError('Different model state keys')
    delta={key:float((current[key]-value).abs().max()) for key,value in original['model'].items()}
    result=dict(model_max_abs=max(delta.values()),model_bitwise_equal=all(v==0 for v in delta.values()),
                z_max_abs=float((z-original['z']).abs().max()),
                dual_max_abs=float((dual-original['dual']).abs().max()),
                original_checkpoint_sha256=sha256(Path(path).read_bytes()).hexdigest())
    result['within_tolerance']=max(result['model_max_abs'],result['z_max_abs'],result['dual_max_abs'])<=TOLERANCE
    return result


def policies(old,warm,unregularized):
    positive=[dict(name=f'positive_{i}',c=c['c'],validation_loss=c['validation_loss'],
                   top2_hits=c['top2_hits'],truth_ranks=c['truth_ranks']) for i,c in enumerate(old['candidates'])]
    initial=dict(name='warmup',c=0.,validation_loss=warm['validation_loss'],
                 top2_hits=warm['top2_hits'],truth_ranks=warm['truth_ranks'])
    zero=dict(name='C0_6000',c=0.,validation_loss=unregularized['validation_loss'],
              top2_hits=unregularized['top2_hits'],truth_ranks=unregularized['truth_ranks'])
    pools=dict(original_auto=positive,add_C0=[*positive,zero],add_warmup=[initial,*positive],
               add_both=[initial,*positive,zero])
    actual={key:min(pool,key=lambda item:item['validation_loss']) for key,pool in pools.items()}
    return dict(actual=actual,candidate_pool=[initial,*positive,zero],
                any_five_candidate_both=any(item['top2_hits']==2 for item in [initial,*positive,zero]),
                selection_rule='minimum native inner validation; stable stated pool order; no truth access')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=Path('.tmp/discrete-label-extended-20261219'))
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU training fallback')
    torch.cuda.set_per_process_memory_fraction(.6)
    args.output.mkdir(parents=True,exist_ok=True)
    old_protocol=read(args.reference/'protocol.json')
    for name,digest in old_protocol['sources'].items():
        if sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Frozen dependency changed: {name}')
    paths=[Path(__file__),Path(shared.__file__),Path(extended.__file__),Path(core.__file__)]
    locked=[]
    for task in ('ring','xor'):
        for fold in range(6):
            for arm in ARMS:
                p=args.reference/f'{task}-2048-fold{fold}'/f'{arm}.json'
                r=read(p)
                locked.append(dict(task=task,fold=fold,arm=arm,c=r['selected_c'],sha256=sha256(p.read_bytes()).hexdigest()))
    protocol=dict(task_key='deep-generative-selection|paired-postwarmup-diagnosis-20261219-01',
                  sources={str(p):sha256(p.read_bytes()).hexdigest() for p in paths},
                  original_protocol_sha256=sha256((args.reference/'protocol.json').read_bytes()).hexdigest(),
                  locked=locked,dimension=2048,data_seed=0,model_seed=0,folds=list(range(6)),
                  x_pretrain=1500,y_pretrain=3000,post_steps=6000,lr=.001,rho=.03,prox_interval=32,
                  reconstruction='old files lack warm model/optimizer; rebuild 36 warm starts; save full checkpoint',
                  required_replays='only 36 originally selected positive-C paths, verify full terminal state; other 72 paths reused',
                  controls='36 C0 paths: same warm model and AdamW moments, same rows/t/noise, no Z/u or quadratic loss',
                  reconstruction_tolerance=TOLERANCE,
                  policies='old positive-3; +C0; +warmup; +both; minimum native inner validation, never truth',
                  policy_cost='adding C0 costs one extra 6000-step trial; warmup checkpoint is earlier/lower-budget',
                  x_only_diagnostic='t=0; direct CE; posterior CE averaged over 2 uniform source classes; Gaussian MSE 4 independent noises seed880; not used for selection')
    protocol=json.loads(json.dumps(protocol))
    p=args.output/'protocol.json'
    if p.exists() and read(p)!=protocol:
        raise ValueError('Changed paired contract')
    shared.write_json(p,protocol)
    shared.cuda_contracts(args.output,classes=2)
    all_results=[]
    for task in ('ring','xor'):
        for fold in range(6):
            name=f'{task}-2048-fold{fold}'
            folder=args.output/name
            folder.mkdir(exist_ok=True)
            x,y,support,contract=data_case(args.reference,task,fold)
            torch.manual_seed(0)
            base=shared.make_gaussian_model(2048,2).cuda()
            print(f'{name}: reconstruct shared X pretraining',flush=True)
            x_report=extended.pretrain(base,x['train'],x['val'])
            initial=deepcopy(base.state_dict())
            for arm in ARMS:
                destination=folder/f'{arm}.json'
                if destination.exists():
                    existing=read(destination)
                    if existing['contract']!=contract:
                        raise ValueError('Existing paired result has a different data contract')
                    all_results.append(existing)
                    continue
                old_path=args.reference/name/f'{arm}.json'
                old=read(old_path)
                base.load_state_dict(initial)
                model=deepcopy(base) if arm==ARMS[1] else CategoricalLabelEndpoint(base,2).cuda()
                opt=core.cuda_optimizer(model.parameters())
                print(f'{name} {arm}: reconstruct Y warmup',flush=True)
                warm_training,_,_=shared.train_segment(model,arm,x['train'],y['train'],opt,3000,seed=17,dropout=.5)
                warm=shared.readout(model,support)
                warm.update(validation_loss=shared.validation(model,arm,x['val'],y['val']),
                            x_only_validation=x_only_validation(model,arm,x['val'],y['val']))
                reconstruction=differences(warm,old['warmup'])
                reconstruction['validation_abs_difference']=abs(warm['validation_loss']-old['warmup']['validation_loss'])
                reconstruction['within_tolerance'] &= reconstruction['validation_abs_difference']<=TOLERANCE
                warm_state=deepcopy(model.state_dict())
                opt_state=deepcopy(opt.state_dict())
                warm_path=folder/f'{arm}-warm.pt'
                if warm_path.exists():
                    raise FileExistsError(f'Incomplete branch checkpoint retained; use a new output directory: {warm_path}')
                torch.save(dict(model=warm_state,optimizer=opt_state,contract=contract,arm=arm),warm_path)
                warm_hash=sha256(warm_path.read_bytes()).hexdigest()
                branches={}
                for branch,c in (('locked_admm',old['selected_c']),('no_admm',0.)):
                    model.load_state_dict(warm_state)
                    opt.load_state_dict(deepcopy(opt_state))
                    print(f'{name} {arm}: {branch}, C={c:.7g}',flush=True)
                    training,z,u=shared.train_segment(model,arm,x['train'],y['train'],opt,6000,seed=93,c=c,
                                                      observe=lambda z,u:shared.readout(model,support,z,u))
                    end=shared.readout(model,support,z,u) if c else shared.readout(model,support)
                    end.update(validation_loss=shared.validation(model,arm,x['val'],y['val']),
                               x_only_validation=x_only_validation(model,arm,x['val'],y['val']),training=training)
                    if c:
                        replay=compare_checkpoint(model,z,u,args.reference/name/f'{arm}.pt')
                        replay['readout']=differences(end,old['selected'],fields=('gate','A','scores','z','dual'))
                        replay['validation_abs_difference']=abs(end['validation_loss']-old['selected']['validation_loss'])
                        replay['within_tolerance'] &= replay['readout']['within_tolerance'] and replay['validation_abs_difference']<=TOLERANCE
                        end['replay_check']=replay
                        end['model_reference']=(args.reference/name/f'{arm}.pt').as_posix()
                        if not replay['within_tolerance']:
                            replay_path=folder/f'{arm}-replay-not-matched.pt'
                            torch.save(dict(model=model.state_dict(),z=z,dual=u,contract=contract,arm=arm),replay_path)
                            end['model_reference']=replay_path.as_posix()
                    else:
                        zero_path=folder/f'{arm}-C0.pt'
                        if zero_path.exists():
                            raise FileExistsError(zero_path)
                        torch.save(dict(model=model.state_dict(),contract=contract,arm=arm),zero_path)
                        end['model_reference']=zero_path.as_posix()
                    branches[branch]=end
                record=dict(task=task,fold=fold,arm=arm,contract=contract,original_json_sha256=sha256(old_path.read_bytes()).hexdigest(),
                            original_c=old['selected_c'],original_selected=old['selected'],
                            reconstructed_x=x_report,warm_training=warm_training,warm=warm,
                            warm_checkpoint_sha256=warm_hash,reconstruction_check=reconstruction,
                            branches=branches,policies=policies(old,warm,branches['no_admm']))
                record['historical_pool_verified']=reconstruction['within_tolerance'] and branches['locked_admm']['replay_check']['within_tolerance']
                shared.write_json(destination,record)
                all_results.append(record)
                print(f"DONE {name} {arm}: warm={warm['truth_ranks']}; C0={branches['no_admm']['truth_ranks']}; ADMM={branches['locked_admm']['truth_ranks']}; replay={record['historical_pool_verified']}",flush=True)
                del model,opt,warm_state,opt_state,record,branches
                gc.collect()
                torch.cuda.empty_cache()
            del base,initial,x,y
            gc.collect()
            torch.cuda.empty_cache()
    shared.write_json(args.output/'completed.json',dict(status='completed',paired_results=len(all_results),
                                                      historical_pool_verified=sum(r['historical_pool_verified'] for r in all_results)))


if __name__=='__main__':
    main()
