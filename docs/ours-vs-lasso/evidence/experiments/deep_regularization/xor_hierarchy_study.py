"""Frozen XOR512 hierarchical-coupling transfer comparison."""
import argparse
import json
from pathlib import Path
import shutil
import sys

SOURCE_ROOT=Path(__file__).resolve().parents[2]
for p in (SOURCE_ROOT,SOURCE_ROOT/'src',SOURCE_ROOT/'vendor'):sys.path.insert(0,str(p))
import numpy as np
from deep_regularization.runner import write_json
from experiments.deep_regularization import adaptive_study as base, study as common
from experiments.deep_regularization.round2_data import make_arrays, _seed_values
from experiments.deep_regularization.study_data import generate_dataset, array_sha256, PROVENANCE

STUDY_ID='xor_hierarchy_20261110_v1'
PROTOCOL='docs/plans/PLAN_20261110_XOR_HIERARCHY_V1.md'
ARMS=('current','uncoupled','hierarchy_M10','hierarchy_M1')
CONTRASTS=(('hierarchy_M10','uncoupled','coupling_M10'),('hierarchy_M1','uncoupled','coupling_M1'),
 ('hierarchy_M10','current','transfer_M10'),('hierarchy_M1','current','transfer_M1'),
 ('uncoupled','current','parameterization'),('hierarchy_M1','hierarchy_M10','strength'))
SEEDS=(3066111000,3166111000,3266111000,3466111000,3566111000,3666111000)


def jobs_from_records(records):
    jobs=[]
    for arm in ARMS:
        for r in records:
            jobs.append(dict(job_id=f'xor512_i{r["instance"]}_{arm}',arm=arm,instance=r['instance'],
                seed=r['init_seed'],sampler_seed=r['sampler_seed'],input=r['input'],input_sha256=r['input_sha256'],
                p=512,k=2,n_train=720,epochs=2400,batch_size=72,updates=24000,hidden_dims=[32,32],
                device='cuda:0',C=.01,rho=1.,lr=.001, M=10. if arm=='hierarchy_M10' else 1. if arm=='hierarchy_M1' else None,
                study_id=STUDY_ID,protocol_ref=PROTOCOL))
    return jobs


def prepare(root,verification):
    _,proofs=common.validate_verification(verification,'local')
    if root.exists():raise FileExistsError('Never overwrite an existing study')
    priors=sorted((SOURCE_ROOT/'results/studies').glob('*/inputs/manifest.json'))
    old=[base.read(p) for p in priors]
    old_seeds=set().union(*(set(_seed_values(d)) for d in old))
    proposed=[b+i*10000 for b in SEEDS for i in (1,2)]
    if len(set(proposed))!=12 or old_seeds.intersection(proposed):raise ValueError('Seed overlap')
    sampler={SEEDS[-1]+i*10000+e for i in (1,2) for e in range(2400)}
    if sampler.intersection(old_seeds) or sampler.intersection(set(proposed)-{SEEDS[-1]+i*10000 for i in (1,2)}):raise ValueError('Sampler seed overlap')
    prior_designs=sorted((SOURCE_ROOT/'results/studies').glob('*/study.json'))
    for path in prior_designs:
        for job in base.read(path).get('jobs',[]):
            if 'sampler_seed' in job:
                used=range(job['sampler_seed'],job['sampler_seed']+job['epochs'])
                if any(seed in used for seed in sampler|set(proposed)):raise ValueError('Prior sampler range overlap')
    generator=SOURCE_ROOT/PROVENANCE['source']
    if common.sha(generator)!=PROVENANCE['sha256']:raise ValueError('Generator changed')
    raw_seen={d['raw_sha256'] for p in old for d in p.get('datasets',[]) if 'raw_sha256' in d}
    root.mkdir(parents=True)
    for f in ('inputs','jobs','accepted','logs','source_snapshot','preflight','figures','prior_inputs','prior_designs','reference'):(root/f).mkdir()
    for p in (Path(verification),*proofs.values()):shutil.copy2(p,root/'preflight'/p.name)
    for i,p in enumerate(priors):shutil.copy2(p,root/'prior_inputs'/f'{i}_{p.parents[1].name}.json')
    for i,p in enumerate(prior_designs):shutil.copy2(p,root/'prior_designs'/f'{i}_{p.parent.name}.json')
    shutil.copy2(generator,root/'reference/generator.py')
    records=[]
    for i in (1,2):
        seeds=dict(zip(('data_seed','init_seed','permutation_seed','split_seed','validation_seed','sampler_seed'),(b+i*10000 for b in SEEDS)))
        raw,y=generate_dataset('xor',seeds['data_seed'],1000,512)
        if array_sha256(raw) in raw_seen:raise ValueError('Duplicate data')
        raw_seen.add(array_sha256(raw))
        arrays=make_arrays(raw,y,stage='skip',**{k:seeds[k] for k in ('permutation_seed','split_seed','validation_seed')})
        name=f'xor512_i{i}.npz';np.savez_compressed(root/'inputs'/name,**arrays)
        records.append(dict(instance=i,task='xor',p=512,**seeds,input=name,input_sha256=common.sha(root/'inputs'/name),
                            raw_sha256=array_sha256(raw),array_sha256={k:array_sha256(v) for k,v in arrays.items()}))
    write_json(root/'inputs/manifest.json',dict(study_id=STUDY_ID,datasets=records,provenance=PROVENANCE,seed_intersection=[]))
    sources=list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))+list((SOURCE_ROOT/'experiments/deep_regularization').glob('*.py'))
    sources += [SOURCE_ROOT/PROTOCOL,SOURCE_ROOT/'pyproject.toml',SOURCE_ROOT/'tests/study/test_xor_hierarchy.py']
    for p in sources:
        dst=root/'source_snapshot'/p.relative_to(SOURCE_ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    import lassonet
    package=Path(lassonet.__file__).parent
    for p in package.rglob('*.py'):
        dst=root/'source_snapshot/vendor/lassonet'/p.relative_to(package);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    license_path=SOURCE_ROOT/'results/studies/xor_path_20261109_v1/source_snapshot/vendor/lassonet/LICENSE'
    shutil.copy2(license_path,root/'source_snapshot/vendor/lassonet/LICENSE')
    protocol=dict(study_id=STUDY_ID,jobs=jobs_from_records(records),runtime=common.runtime_identity(),execution_target='local',
                  budget_seconds=7200,training_deadline_seconds=6900,reserve_seconds=300,report_every=2,
                  objective='Recall@2 only; no truth used by training or stopping',controlled_recipe='Independent selector with exact hierarchy projection; RatioNorm ADMM retained; not original LassoNet')
    write_json(root/'study.json',protocol)
    write_json(root/'freeze.json',dict(files={p.relative_to(root).as_posix():common.sha(p) for p in root.rglob('*') if p.is_file()}))
    freeze=common.sha(root/'freeze.json')
    write_json(root/'run_status.json',dict(status='prepared',completed_jobs=0,total_jobs=8,freeze_sha256=freeze))
    report(root,protocol,'prepared')
    return freeze


def verify(root,expected):
    if common.sha(root/'freeze.json')!=expected:raise ValueError('Freeze differs')
    for name,sha in base.read(root/'freeze.json')['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or common.sha(path)!=sha:raise ValueError(f'Frozen file changed: {name}')
    p=base.read(root/'study.json');records=base.read(root/'inputs/manifest.json')['datasets']
    if p['study_id']!=STUDY_ID or len(records)!=2 or {r['instance'] for r in records}!={1,2} or p['jobs']!=jobs_from_records(records):raise ValueError('Design differs')
    return p


def validate_job(root,job,*,replay=True,reference_root=None):
    import torch
    from experiments.deep_regularization.xor_components_worker import order_for_epoch, digest
    from experiments.deep_regularization.xor_hierarchy_worker import evaluate
    d=root/'jobs'/job['job_id'];c=base.read(d/'completion.json');r=base.read(d/'result.json')
    config=base.read(d/'worker_config.json')
    if c['job_id']!=job['job_id'] or config['job']!=job or r['input_sha256']!=job['input_sha256']:raise ValueError('Identity differs')
    for name,sha in c['files'].items():
        if common.sha(d/name)!=sha:raise ValueError(f'Artifact changed: {name}')
    if r['status']!='complete_audited' or r['updates']!=job['updates'] or r['completed_epochs']!=job['epochs']:raise ValueError('Update budget differs')
    orders=base.read(d/'batch_orders.json')
    if len(orders)!=job['epochs']:raise ValueError('Missing sampler record')
    reference=(reference_root or root)/'jobs'/f'xor512_i{job["instance"]}_current'
    if reference!=d:
        if base.read(reference/'batch_orders.json')!=orders:raise ValueError('Minibatches not paired')
        if base.read(reference/'initialization.json')!=base.read(d/'initialization.json'):raise ValueError('Base initialization differs')
        a=torch.load(reference/'base_initial.pt',map_location='cpu',weights_only=False)
        b=torch.load(d/'base_initial.pt',map_location='cpu',weights_only=False)
        for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    else:
        expected=[digest(order_for_epoch(job['n_train'],job['batch_size'],job['sampler_seed']+e)[0]) for e in range(job['epochs'])]
        if orders!=expected:raise ValueError('Sampler reconstruction differs')
    with np.load(root/'inputs'/job['input'],allow_pickle=False) as a:ids=a['original_feature_ids'];support=a['support']
    if r['original_feature_ids']!=ids.tolist():raise ValueError('Feature identity differs')
    h=[json.loads(s) for s in (d/'history.jsonl').read_text().splitlines()]
    if len(h)!=job['epochs'] or h[-1]['global_step']!=job['updates'] or r['audit']['status']!='pass':raise ValueError('Incomplete audit/history')
    if any(row['C']!=job['C'] or row['rho']!=job['rho'] for row in h):raise ValueError('Parameters changed')
    initial=torch.load(d/'initial.pt',map_location='cpu',weights_only=False)
    final=torch.load(d/'final.pt',map_location='cpu',weights_only=False)
    if not replay:
        # Numerical audit was already performed at acceptance. Recheck hashes,
        # identities, pairing and scores without replaying all 2,400 prox steps.
        audit=r['audit']
    elif job['arm']=='current':
        from experiments.deep_regularization.adaptive_worker import audit_run
        audit=audit_run(initial,final,h,config['shared_config'],{**job,'multiplier':0})
    else:
        from experiments.deep_regularization.xor_hierarchy_worker import audit_independent
        samples=torch.load(d/'projection_samples.pt',map_location='cpu',weights_only=False)
        audit=audit_independent(initial,final,h,config['shared_config'],job,samples)
    if audit!=r['audit']:raise ValueError('Saved audit differs from replay')
    scores=np.abs(h[-1]['g'])
    np.testing.assert_array_equal(scores,r['scores'])
    if r['evaluation']!=evaluate(scores,ids,support):raise ValueError('Recovery differs')
    if r['projection_calls']!=(job['updates'] if job['M'] is not None else 0):raise ValueError('Projection count differs')
    if r['changed_column_events']!=sum(row.get('hierarchy',{}).get('changed_columns',0) for row in h):raise ValueError('Intervention count differs')
    return r


def summary(root,p,status,*,results=None):
    rows=[]
    for j in p['jobs']:
        if results is not None:
            if j['job_id'] not in results:continue
            r=results[j['job_id']]
        else:
            if not (root/'accepted'/f'{j["job_id"]}.json').exists():continue
            r=validate_job(root,j,replay=False)
        rows.append(dict(job_id=j['job_id'],arm=j['arm'],instance=j['instance'],**r['evaluation'],updates=r['updates'],
                         projection_calls=r['projection_calls'],changed_column_events=r['changed_column_events']))
    pairs=[]
    for a,b,label in CONTRASTS:
        for i in (1,2):
            x=next((r for r in rows if (r['arm'],r['instance'])==(a,i)),None);y=next((r for r in rows if (r['arm'],r['instance'])==(b,i)),None)
            if x and y:pairs.append(dict(contrast=label,instance=i,delta=x['recall_at_k']-y['recall_at_k'],
                lower=x['recall_at_k_lower']-y['recall_at_k_upper'],upper=x['recall_at_k_upper']-y['recall_at_k_lower']))
    return dict(status=status,rows=rows,paired_differences=pairs)


def report(root,p,status,*,results=None):
    s=summary(root,p,status,results=results);write_json(root/'summary.json',s)
    text=['# XOR512: hierarchical coupling transfer','',f'Status: **{status}**; {len(s["rows"])}/8 accepted jobs.','',
          'Recall@2 only. Two fresh datasets, 720 fit rows, batch72, 2,400 epochs, 24,000 Adam updates and 1,728,000 examples per arm. Affine/local-square inputs; C=.01,rho=1,lr=.001. Continuous weights, Adam moments and z/u.','',
          '| Arm | Instance 1 Recall@2 [tie bounds] | Instance 2 | Mean |','|---|---:|---:|---:|']
    for arm in ARMS:
        rr=[next((r for r in s['rows'] if (r['arm'],r['instance'])==(arm,i)),None) for i in (1,2)]
        v=[f"{r['recall_at_k']:.0%} [{r['recall_at_k_lower']:.0%},{r['recall_at_k_upper']:.0%}]" if r else 'pending' for r in rr]
        mean=f"{sum(r['recall_at_k'] for r in rr)/2:.0%}" if all(rr) else 'pending'
        text.append(f'| {arm} | {v[0]} | {v[1]} | {mean} |')
    text+=['','| Paired contrast | Instance | Delta (pp) | Tie interval (pp) |','|---|---:|---:|---:|']
    for r in s['paired_differences']:text.append(f"| {r['contrast']} | {r['instance']} | {100*r['delta']:+.0f} | [{100*r['lower']:+.0f},{100*r['upper']:+.0f}] |")
    text+=['','M=10 is the primary transfer; M=1 is a predeclared strength check, not outcome-selected tuning.',
           'The current arm uses final |g| with g=s||W_j||F. Experimental arms use independent theta and direct neural weight blocks A; final |theta| is the predeclared readout. Initial predictor functions match within float32 rounding, not identical optimization geometry. No additive skip is introduced.',
           'Only hierarchy versus uncoupled holds the new parameterization/readout fixed. Uncoupled theta has no supervised-gradient connection to A: it is a deliberate negative control, not a competitive selector. Compare each coupled arm to the current baseline as a whole-transfer test. A coupling benefit over this disconnected control does not by itself establish improvement over our current method.',
           'Hierarchy: max|A_j|<=M|theta_j|, over both raw/square channels. Euclidean projection after every Adam step, with unchanged moments, followed by unchanged signed RatioNorm z/dual updates once per epoch. This is an experimental projected-Adam heuristic, not the original LassoNet optimizer or a global convergence/recovery guarantee.',
           'Package nonzero-only Top-K is shared across all arms: fewer than K positive scores selects fewer features; all-zero scores give Recall@2=0. Exact positive-score boundary ties retain their bounds; ID tie-breaking is not learned recovery. No path-based readout or post-outcome epoch/readout selection. Only two independent instances; no universal best M/default promotion. Equal updates/examples do not equal FLOPs or wall time.','',
           '| Job | Projection calls | Changed-column events |','|---|---:|---:|']
    for r in s['rows']:text.append(f"| {r['job_id']} | {r['projection_calls']} | {r['changed_column_events']} |")
    text+=['','Projection events are intervention checks, not success metrics.','']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4.8))
    for i,marker in ((1,'o'),(2,'s')):
        rr=[next((r for r in s['rows'] if (r['arm'],r['instance'])==(a,i)),None) for a in ARMS]
        if not any(rr):continue
        v=np.array([r['recall_at_k'] if r else np.nan for r in rr]);lo=np.array([r['recall_at_k_lower'] if r else np.nan for r in rr]);hi=np.array([r['recall_at_k_upper'] if r else np.nan for r in rr])
        ax.errorbar(np.arange(4)+(i-1.5)*.08,v,yerr=[v-lo,hi-v],fmt=marker,capsize=4,label=f'Fresh instance {i}')
    ax.set(xticks=range(4),xticklabels=['Current baseline','Independent, uncoupled','Hierarchy M=10','Hierarchy M=1'],ylim=(-.05,1.05),ylabel='Recall@2',title='XOR512: 24,000 updates; exact-score tie bounds')
    if ax.get_legend_handles_labels()[0]:ax.legend()
    ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(root/'figures/recall.png',dpi=160);plt.close(fig)
    text+=['![Recall@2](figures/recall.png)','']
    (root/'SUMMARY.md').write_text('\n'.join(text),encoding='utf-8')
    return s


def verify_completion(root,expected):
    p=verify(root,expected);c=base.read(root/'completion.json')
    if c['freeze_sha256']!=expected or c['completed_jobs']!=8:raise ValueError('Incomplete completion')
    for name,sha in c['files'].items():
        if common.sha(root/name)!=sha:raise ValueError(f'Output changed: {name}')
    s=summary(root,p,'complete')
    if len(s['rows'])!=8 or len(s['paired_differences'])!=12 or s!=base.read(root/'summary.json'):raise ValueError('Summary differs')
    for j in p['jobs']:
        if base.read(root/'accepted'/f'{j["job_id"]}.json')!=dict(job_id=j['job_id'],freeze_sha256=expected,completion_sha256=common.sha(root/'jobs'/j['job_id']/'completion.json')):raise ValueError('Acceptance differs')
    return dict(status='verified',completed_jobs=8,freeze_sha256=expected)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run','worker','verify'))
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--verification',type=Path);parser.add_argument('--freeze');parser.add_argument('--job');parser.add_argument('--deadline',type=float)
    a=parser.parse_args();r=a.root.resolve()
    if a.action=='prepare':print(prepare(r,a.verification))
    elif a.action=='verify':print(json.dumps(verify_completion(r,a.freeze)))
    elif a.action=='run':base.run(r,a.freeze,entrypoint=__file__,verifier=verify,reporter=report,completion_verifier=verify_completion,job_validator=validate_job)
    else:
        p=verify(r,a.freeze);state=base.read(r/'run_status.json')
        if not Path(__file__).resolve().is_relative_to(r/'source_snapshot') or state['status']!='running' or state['current_job']!=a.job:raise RuntimeError('Matching frozen controller required')
        j=next(j for j in p['jobs'] if j['job_id']==a.job)
        from experiments.deep_regularization.xor_hierarchy_worker import run_job
        run_job(r/'inputs'/j['input'],r/'jobs'/j['job_id'],j,a.deadline)


if __name__=='__main__':main()


