"""Generic Ring/XOR diagnosis of the full crossed study; preflight by default."""

import argparse
import json
from pathlib import Path

from . import flow_crossed_data as contract

CURRENT_OUTPUT=None


def main():
    global CURRENT_OUTPUT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('.tmp/flow-crossed-init-plan-20261219'))
    p.add_argument('--training-output',type=Path)
    p.add_argument('--reference-diagnostic',type=Path,default=Path('.tmp/flow-xor-label-permutation-20261219/run'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    jobs,cases,locks=contract.load_plan(args.plan)
    args.output.mkdir(parents=True,exist_ok=True)
    CURRENT_OUTPUT=args.output
    preflight=dict(status='preflight_only',model_forward_started=False,jobs=324,states=972,reusable_XOR_states=162,
                   new_states=810,sources={str(f):contract.digest(f) for f in (Path(__file__),Path(contract.__file__))})
    (args.output/'preflight.json').write_text(json.dumps(preflight,indent=2),encoding='utf-8')
    if not args.execute:
        print(json.dumps(preflight));return
    if args.training_output is None:raise RuntimeError('A complete crossed training output is required')
    completed=contract.read(args.training_output/'completed.json')
    assert completed['status']=='completed' and completed['selectors']==324
    accepted=contract.read(args.plan/'independent-acceptance.json');assert accepted['status']=='accepted'
    for path,h in contract.read(args.plan/'engineering-sources.json').items():assert contract.digest(path)==h
    import torch
    import gc
    from . import compare_discrete_label_gpu as shared
    from .diagnose_flow_label_permutations import diagnose,noise_pair
    from .prepare_discrete_label_comparison import fingerprint
    from src.deep_regularization.discrete_label_flow import CategoricalLabelEndpoint
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    protocol=dict(jobs_sha256=contract.digest(args.plan/'jobs.csv'),source_sha256=contract.digest(Path(__file__)),
                  adapter_sha256=contract.digest(Path(contract.__file__)),
                  probe_sha256=contract.digest(Path('studies/feature_ranking/diagnose_flow_label_permutations.py')),
                  training_completed_sha256=contract.digest(args.training_output/'completed.json'),
                  evaluation_lock_sha256=contract.digest(args.plan/'evaluation-lock.json'),
                  device='cpu',threads=1,states=972,criterion='unchanged accepted XOR protocol',
                  full_forward_check='first8 rows/firstdraw/firsttruthpair-order per state and regime')
    path=args.output/'protocol.json'
    if path.exists():assert contract.read(path)==protocol
    else:shared.write_json(path,protocol)
    all_records=[];data_cache={}
    for row in jobs:
        meta=cases[row['case']];lock=locks[row['case']]
        d,i,f=int(row['data_seed']),int(row['initialization_seed']),int(row['fold'])
        index=contract.read(contract.index_path(args.training_output,row))
        assert index['metadata']==meta and index['initialization_seed']==i
        assert contract.digest(index['result'])==index['result_sha256']
        result=contract.read(index['result'])
        for stage in ('warm','short','long'):
            name=f"{row['task']}-data{d}-init{i}-fold{f}-{row['arm']}-{stage}"
            contract.progress(args.output,phase='diagnostic',case=name)
            dest=args.output/f'{name}.json'
            cp_path=Path(index['checkpoints'][stage]);cp_hash=contract.digest(cp_path)
            assert cp_hash==index['checkpoint_sha256'][stage]
            if dest.exists():
                old=contract.read(dest);assert old['checkpoint_sha256']==cp_hash
                all_records.append(dict(path=dest.as_posix(),sha256=contract.digest(dest)));continue
            if row['task']=='xor' and d==i:
                previous=args.reference_diagnostic/f"seed{d}-fold{f}-{row['arm']}-{stage}.json"
                record=contract.read(previous)
                assert record['metadata']==meta and record['checkpoint_sha256']==cp_hash
                assert record['fixed_noise']==lock['common_high_noise_positions']
                reused=dict(status='reused',reference=previous.as_posix(),reference_sha256=contract.digest(previous),
                            checkpoint_sha256=cp_hash,data_seed=d,initialization_seed=i,task=row['task'],fold=f,arm=row['arm'],stage=stage)
                shared.write_json(dest,reused)
            else:
                # Bound the cache to one dataset/Fold; all initializations still use the same arrays.
                if row['case'] not in data_cache:
                    data_cache.clear();ax,ay=contract.load_arrays(meta)
                    data_cache[row['case']]=(torch.from_numpy(ax['test']),torch.from_numpy(ay['test']))
                x,y=data_cache[row['case']]
                cp=torch.load(cp_path,map_location='cpu',weights_only=True)
                saved_meta=cp.get('metadata',cp.get('contract',{}).get('metadata'))
                assert saved_meta==meta
                base=shared.make_gaussian_model(2048,2)
                model=base if row['arm']==shared.ARMS[1] else CategoricalLabelEndpoint(base,2)
                model.load_state_dict(cp['model']);model.eval();del cp,base
                state=result[stage];assert model.gate.detach().tolist()==state['gate']
                pairs=contract.noise_pairs(meta,lock)
                responses,error=diagnose(model,row['arm'],x,y,meta['support'],lock['common_high_noise_positions'],
                                         noise_pair(state['scores'],meta['support']),pairs)
                record=dict(status='diagnosed',data_seed=d,initialization_seed=i,task=row['task'],fold=f,
                            arm=row['arm'],stage=stage,metadata=meta,checkpoint=cp_path.as_posix(),checkpoint_sha256=cp_hash,
                            result_sha256=index['result_sha256'],truth_ranks=state['truth_ranks'],top2_hits=state['top2_hits'],
                            test_x_sha256=fingerprint(x.numpy()),test_y_sha256=fingerprint(y.numpy()),test_rows=len(x),
                            cached_full_max_abs=error,results=responses)
                shared.write_json(dest,record);del model,record;gc.collect()
            all_records.append(dict(path=dest.as_posix(),sha256=contract.digest(dest)))
            print('DONE',name,flush=True)
    assert len(all_records)==972
    shared.write_json(args.output/'completed.json',dict(status='completed',states=972,reused=162,new=810,index=all_records))
    contract.progress(args.output,phase='completed',states=972)


if __name__=='__main__':
    try:main()
    except Exception as error:
        if CURRENT_OUTPUT is not None:contract.failure(CURRENT_OUTPUT,error)
        raise
