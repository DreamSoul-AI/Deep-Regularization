"""No-training checks of the complete crossed-study preparation and adapters."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from . import flow_crossed_data as contract


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=Path('.tmp/flow-crossed-init-plan-20261219'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    jobs,cases,locks=contract.load_plan(args.plan)
    assert len(jobs)==324 and sum(bool(r['reusable_result']) for r in jobs)==108
    try:contract.validate_lease(None,123)
    except RuntimeError:pass
    else:raise AssertionError('Missing GPU lease was accepted')
    wrong=args.output/'wrong-process-lease.json'
    wrong.write_text(json.dumps(dict(decision='running',record=dict(state='running',pool='local',job='pid:456@fixture'))))
    try:contract.validate_lease(wrong,123)
    except AssertionError:pass
    else:raise AssertionError('Another process GPU registration was accepted')
    cli=[]
    for module in ('ranking_flow_crossed_initialization','diagnose_flow_crossed_initialization','report_flow_crossed_initialization'):
        directory=args.output/module
        result=subprocess.run([sys.executable,'-B','-m',f'studies.feature_ranking.{module}',
                               '--plan',str(args.plan),'--output',str(directory)],capture_output=True,text=True)
        assert result.returncode==0,result.stderr
        value=contract.read(directory/'preflight.json')
        assert value['status']=='preflight_only'
        assert not (directory/'completed.json').exists() and not (directory/'protocol.json').exists()
        cli.append(dict(module=module,exit_code=0,status=value['status']))
    denied=args.output/'unregistered-execution'
    result=subprocess.run([sys.executable,'-B','-m','studies.feature_ranking.ranking_flow_crossed_initialization',
                           '--plan',str(args.plan),'--output',str(denied),'--execute'],capture_output=True,text=True)
    assert result.returncode!=0 and 'requires a live shared-GPU registration' in result.stderr
    assert not (denied/'protocol.json').exists() and not list(denied.glob('*.pt'))
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from .prepare_discrete_label_comparison import fingerprint
    records=[];materialized={}
    # A real NN forward or backpropagation would fail this check immediately.
    with patch.object(torch.nn.Module,'_call_impl',side_effect=AssertionError('NN forward forbidden in preparation')):
        with patch.object(torch.Tensor,'backward',side_effect=AssertionError('Backprop forbidden in preparation')):
            for key,meta in cases.items():
                x,y=contract.load_arrays(meta);pairs=contract.noise_pairs(meta,locks[key])
                assert len(pairs)==8 and len({j for pair in pairs for j in pair})==16
                assert not set(meta['support'])&{j for pair in pairs for j in pair}
                assert {k:len(v) for k,v in x.items()}==meta['split_sizes']
                xhash,yhash=fingerprint(x['test']),fingerprint(y['test'])
                if meta['task']=='xor':
                    previous=contract.read(Path('.tmp/flow-xor-label-permutation-20261219/run')/
                                           f"seed{meta['data_seed']}-fold{meta['fold']}-direct_ce-warm.json")
                    assert (xhash,yhash)==(previous['test_x_sha256'],previous['test_y_sha256'])
                records.append(dict(case=key,task=meta['task'],test_x_sha256=xhash,test_y_sha256=yhash,
                                    rows={k:len(v) for k,v in x.items()},matched_existing_XOR=meta['task']=='xor'))
                materialized[key]=dict(**locks[key],materialized_random_noise_pairs=pairs)
    assert len(records)==36 and sum(r['matched_existing_XOR'] for r in records)==18
    proof=dict(status='passed',selectors=324,reused=108,new_planned=216,data_cases=36,
               Ring_cases=18,XOR_cases=18,matched_existing_XOR_cases=18,materialized_control_lists=36,
               default_cli_preflights=cli,unregistered_execute_rejected=True,
               model_forward_calls=0,training_calls=0,new_GPU_jobs=0,
               coverage='data and orchestration contracts only; actual GPU training and Ring model-forward runtime untested')
    (args.output/'data-checks.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    (args.output/'materialized-evaluation-lock.json').write_text(json.dumps(materialized,indent=2),encoding='utf-8')
    (args.output/'contracts.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
    print(json.dumps(proof))


if __name__=='__main__':main()
