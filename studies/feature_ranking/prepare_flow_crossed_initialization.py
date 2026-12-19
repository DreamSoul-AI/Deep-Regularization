"""Read-only preparation of a data-seed x initialization-seed paired study.

Only standard-library I/O is used. This program cannot train or acquire a GPU.
"""

import argparse
import csv
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil

ARMS=('direct_ce','gaussian_endpoint_mse','discrete_posterior_ce')
SEEDS=(0,1,2)
TASKS=('ring','xor')


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    h=sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    temp=path.with_suffix('.json.partial')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    temp.replace(path)


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('.tmp/flow-seeds-duration-2048-20261219'))
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    baseline_protocol=read(args.input/'protocol.json')
    assert baseline_protocol['dimension']==2048 and baseline_protocol['data_seeds']==list(SEEDS)
    for path,h in baseline_protocol['sources'].items():assert digest(Path(path))==h
    manifest_path=Path('docs/研究记录 Research Record/20261219-flow-seed-duration/checkpoints-manifest.csv')
    with manifest_path.open() as f:terminal={r['path']:r for r in csv.DictReader(f)}
    diagnostic_manifest=Path('docs/研究记录 Research Record/20261219-flow-xor-label-permutation/source-manifest.csv')
    with diagnostic_manifest.open() as f:
        old_probes={str(Path(r['checkpoint']).resolve()):r['checkpoint_sha256'] for r in csv.DictReader(f)}
    jobs=[];cases={};files=[];initial_sizes=[]
    for task in TASKS:
        for data_seed in SEEDS:
            for fold in range(6):
                case_key=f'{task}-data{data_seed}-fold{fold}'
                folder=args.input/f'seed{data_seed}-{task}-2048-fold{fold}'
                canonical=read(folder/f'{ARMS[0]}.json')['metadata']
                assert (canonical['task'],canonical['data_seed'],canonical['fold'],canonical['dimension'])==(task,data_seed,fold,2048)
                cases[case_key]=canonical
                case_hash=sha256(json.dumps(canonical,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                existing={}
                for arm in ARMS:
                    result_path=folder/f'{arm}.json';r=read(result_path)
                    assert r['metadata']==canonical and r['model_seed']==data_seed
                    references={}
                    for stage,budget in (('warm',0),('short',6000),('long',12000)):
                        path=Path(r['warm_reference']) if stage=='warm' else folder/f'{arm}-{budget}.pt'
                        assert path.is_file(),f'Missing fixed checkpoint: {path}'
                        size=path.stat().st_size
                        if stage!='warm':
                            prior=terminal[path.relative_to(args.input).as_posix()]
                            assert size==int(prior['bytes'])
                            h=prior['sha256'];how='prior full-hash receipt; current existence and size'
                        elif str(path.resolve()) in old_probes:
                            h=old_probes[str(path.resolve())];how='prior diagnostic full-hash receipt; current existence'
                        elif data_seed==0:
                            previous=read(path.parent/f'{arm}.json')
                            h=previous['warm_checkpoint_sha256'];how='prior paired-warm full-hash receipt; current existence'
                        else:
                            h=digest(path);how='full SHA-256 read during this preparation'
                        references[stage]=dict(path=path.as_posix(),sha256=h,bytes=size)
                        files.append(dict(case=case_key,arm=arm,stage=stage,path=path.as_posix(),sha256=h,
                                          bytes=size,verification=how,full_sha_required_before_training=True))
                    existing[arm]=dict(result=result_path.as_posix(),result_sha256=digest(result_path),
                                       selected_c=r['selected_c'],checkpoints=references)
                xp=folder/'shared-X.pt'
                if xp.exists():initial_sizes.append(xp.stat().st_size)
                for init_seed in SEEDS:
                    for arm in ARMS:
                        reuse=data_seed==init_seed
                        jobs.append(dict(case=case_key,task=task,data_seed=data_seed,initialization_seed=init_seed,
                                         fold=fold,arm=arm,dimension=2048,head_seed=177+init_seed,
                                         metadata_sha256=case_hash,train_rows=canonical['split_sizes']['train'],
                                         validation_rows=canonical['split_sizes']['val'],test_rows=canonical['split_sizes']['test'],
                                         state='reuse_diagonal' if reuse else 'planned_off_diagonal_not_started',
                                         training_enabled=False,
                                         reusable_result=existing[arm]['result'] if reuse else '',
                                         reusable_result_sha256=existing[arm]['result_sha256'] if reuse else '',
                                         warm_checkpoint=existing[arm]['checkpoints']['warm']['path'] if reuse else '',
                                         short_checkpoint=existing[arm]['checkpoints']['short']['path'] if reuse else '',
                                         long_checkpoint=existing[arm]['checkpoints']['long']['path'] if reuse else '',
                                         auto_c='reused' if reuse else 'original 3 positive candidates calibrated after this cell Y warmup',
                                         initialization='reuse exact trained cell' if reuse else 'fresh all-one gate and torch seed; redo X/Y on this data'))
    assert len(cases)==36 and len(jobs)==324 and len(files)==324
    assert sum(r['state']=='reuse_diagonal' for r in jobs)==108
    assert len({(r['task'],r['data_seed'],r['initialization_seed'],r['fold'],r['arm']) for r in jobs})==324
    assert all(not r['reusable_result'] and not r['warm_checkpoint'] for r in jobs if r['data_seed']!=r['initialization_seed'])
    # Both initialization and data are varied only through this full factorial grid.
    for task in TASKS:
        for arm in ARMS:
            for d in SEEDS:
                for i in SEEDS:
                    assert len([r for r in jobs if (r['task'],r['arm'],r['data_seed'],r['initialization_seed'])==(task,arm,d,i)])==6
    static=dict(status='prepared_not_executable_training',training_enabled=False,dimension=2048,
                data_seeds=list(SEEDS),initialization_seeds=list(SEEDS),folds=list(range(6)),tasks=list(TASKS),arms=list(ARMS),
                selectors=324,reused_selectors=108,planned_new_selectors=216,
                existing_checkpoint_states=324,
                source_sha256=digest(Path(__file__)),baseline_protocol_sha256=digest(args.input/'protocol.json'),
                checkpoint_manifest_sha256=digest(manifest_path),
                dependency='diagnostic grouping and prioritization pending independent audit; no audit acceptance inferred',
                runner_status='future crossed training runner and generic Ring probe not implemented',
                forbidden='no fitting, inference, optimizer calls, GPU registration, seed expansion or checkpoint write')
    protocol_path=args.output/'protocol.json'
    if protocol_path.exists():assert read(protocol_path)==static,'Changed preparation contract'
    write_json(protocol_path,static)
    write_json(args.output/'data-cases.json',cases)
    write_csv(args.output/'jobs.csv',jobs)
    write_csv(args.output/'reused-checkpoints.csv',files)
    # Estimate storage from real files, not from parameter counts alone.
    max_sizes={stage:max(r['bytes'] for r in files if r['stage']==stage) for stage in ('warm','short','long')}
    extra_bytes=216*sum(max_sizes.values())+72*max(initial_sizes)
    previous_elapsed=read(args.input/'exit.json')['elapsed_seconds']
    workload=dict(new_X_warmups=72,X_steps_each=1500,new_Y_warmups=216,Y_steps_each=3000,
                  new_positive_C_paths=648,C_steps_each=6000,new_locked_tail_paths=216,tail_steps_each=6000,
                  planned_new_optimizer_steps=5940000,previous_actual_optimizer_steps=2412000,
                  prior_actual_seconds=previous_elapsed,
                  rough_seconds_by_update_ratio=previous_elapsed*5940000/2412000,
                  runtime_note='rough scaling from same-device measured phase; not a reservation or latency guarantee',
                  additional_checkpoint_bytes_from_existing_maxima=extra_bytes,
                  proposed_disk_reserve_bytes=int(extra_bytes*1.2),
                  storage_note='20% proposed headroom for JSON and temporary writes; no old artifact deletion',
                  selected_state_diagnostics=972,reusable_XOR_diagnostic_states_if_audit_passes=162,
                  planned_additional_diagnostic_states=810,
                  diagonal_unselected_weights='missing; native/rank candidate JSON can be reused, predictive-use oracle unavailable')
    write_json(args.output/'workload.json',workload)
    write_json(args.output/'preflight.json',dict(status='preparation_passed_training_blocked',
               checked_at=datetime.now(timezone.utc).isoformat(),jobs=len(jobs),data_cases=len(cases),
               reusable_checkpoints=len(files),planned_new_jobs=216,missing=[],
               storage_available_bytes=shutil.disk_usage(args.input.resolve()).free,
               checks='full factorial; paired metadata; paths; terminal sizes; reused hash provenance; no training calls',
               blockers=['independent diagnostic audit pending','training runner not implemented or verified',
                         'Ring data/probe adapter not implemented','future GPU dispatch and live resource check required']))
    print(json.dumps(dict(status=static['status'],jobs=len(jobs),reused=108,planned_new=216,training_started=False)))


if __name__=='__main__':main()
