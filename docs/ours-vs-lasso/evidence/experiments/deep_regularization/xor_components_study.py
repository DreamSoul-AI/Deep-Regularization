"""Frozen 24,000-update XOR512 component and scaling-transfer comparison."""
import argparse
import hashlib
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

STUDY_ID='xor_components_20261109_v1'
PROTOCOL='docs/plans/PLAN_20261109_XOR_COMPONENTS_V1.md'
ARMS=('lasso_reference','lasso_affine','lasso_no_skip','lasso_no_hierarchy','lasso_reset_optimizer','lasso_cold_restart','current_affine','current_zscore')
CONTRASTS=(('lasso_affine','lasso_reference','remove_zscore'),('lasso_no_skip','lasso_reference','remove_skip'),
 ('lasso_no_hierarchy','lasso_reference','remove_hierarchy'),('lasso_reset_optimizer','lasso_reference','reset_momentum'),
 ('lasso_cold_restart','lasso_reset_optimizer','remove_weight_continuation'),('current_zscore','current_affine','transfer_zscore'),
 ('lasso_reference','current_affine','whole_pipeline_gap'))
SEEDS=(2066110900,2166110900,2266110900,2466110900,2566110900,2666110900)


def jobs_from_records(records):
    jobs=[]
    for arm in ARMS:
        for r in records:
            current=arm.startswith('current')
            j=dict(job_id=f'xor512_i{r["instance"]}_{arm}',arm=arm,instance=r['instance'],method='current' if current else 'lassonet',
                   seed=r['init_seed'],sampler_seed=r['sampler_seed'],input=r['input'],input_sha256=r['input_sha256'],
                   p=512,k=2,n_train=720,epochs=2400,batch_size=72,updates=24000,hidden_dims=[32,32],
                   scaling='affine' if arm.endswith('affine') else 'zscore',device='cuda:0' if current else 'cpu',
                   study_id=STUDY_ID,protocol_ref=PROTOCOL)
            if current:j.update(C=.01,rho=1.,lr=.001)
            else:j.update(dense_epochs=30,epochs_per_point=6,lambdas=[3.2768*1.02**i for i in range(395)],
                          skip_prediction=arm!='lasso_no_skip',hierarchy=arm!='lasso_no_hierarchy',
                          reset_optimizer=arm in ('lasso_reset_optimizer','lasso_cold_restart'),cold_weights=arm=='lasso_cold_restart')
            jobs.append(j)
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
    generator=SOURCE_ROOT/PROVENANCE['source']
    if common.sha(generator)!=PROVENANCE['sha256']:raise ValueError('Generator changed')
    raw_seen={d['raw_sha256'] for p in old for d in p.get('datasets',[]) if 'raw_sha256' in d}
    root.mkdir(parents=True)
    for f in ('inputs','jobs','accepted','logs','source_snapshot','preflight','figures','prior_inputs','reference'):(root/f).mkdir()
    for p in (Path(verification),*proofs.values()):shutil.copy2(p,root/'preflight'/p.name)
    for i,p in enumerate(priors):shutil.copy2(p,root/'prior_inputs'/f'{i}_{p.parents[1].name}.json')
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
    sources += [SOURCE_ROOT/PROTOCOL,SOURCE_ROOT/'pyproject.toml',SOURCE_ROOT/'tests/study/test_xor_components.py']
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
                  objective='Recall@2 only; no truth used by training or stopping',controlled_recipe='Official LassoNet model/prox, fixed-update experimental loop; not original early-stopped path')
    write_json(root/'study.json',protocol)
    write_json(root/'freeze.json',dict(files={p.relative_to(root).as_posix():common.sha(p) for p in root.rglob('*') if p.is_file()}))
    freeze=common.sha(root/'freeze.json')
    write_json(root/'run_status.json',dict(status='prepared',completed_jobs=0,total_jobs=16,freeze_sha256=freeze))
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


def validate_job(root,job):
    from experiments.deep_regularization.xor_components_worker import evaluate
    d=root/'jobs'/job['job_id'];c=base.read(d/'completion.json');r=base.read(d/'result.json')
    if c['job_id']!=job['job_id'] or base.read(d/'worker_config.json')['job']!=job or r['input_sha256']!=job['input_sha256']:raise ValueError('Identity differs')
    for name,sha in c['files'].items():
        if common.sha(d/name)!=sha:raise ValueError(f'Artifact changed: {name}')
    if r['status']!='complete_audited' or r['updates']!=24000 or r['completed_epochs']!=2400:raise ValueError('Update budget differs')
    orders=base.read(d/'batch_orders.json')
    if len(orders)!=2400:raise ValueError('Missing sampler record')
    reference=root/'jobs'/f'xor512_i{job["instance"]}_lasso_reference'
    if reference!=d and base.read(reference/'batch_orders.json')!=orders:raise ValueError('Minibatches not paired')
    init_ref=reference if job['method']=='lassonet' else root/'jobs'/f'xor512_i{job["instance"]}_current_affine'
    if init_ref!=d and base.read(init_ref/'initialization.json')!=base.read(d/'initialization.json'):raise ValueError('Initialization not paired')
    with np.load(root/'inputs'/job['input'],allow_pickle=False) as a:ids=a['original_feature_ids'];support=a['support']
    if r['original_feature_ids']!=ids.tolist():raise ValueError('Feature identity differs')
    if job['method']=='current':
        h=[json.loads(s) for s in (d/'history.jsonl').read_text().splitlines()]
        if len(h)!=2400 or h[-1]['global_step']!=24000 or r['audit']['status']!='pass':raise ValueError('Incomplete current history')
        if any(row['C']!=.01 or row['rho']!=1. for row in h):raise ValueError('Current parameters changed')
        scores=np.abs(h[-1]['g'])
    else:
        h=[json.loads(s) for s in (d/'path.jsonl').read_text().splitlines()]
        if len(h)!=395:raise ValueError('Incomplete scheduled path')
        removed=np.zeros(512,dtype=int);last=np.zeros(512)
        dense_hashes=base.read(d/'dense_parameters.json')
        previous=dense_hashes
        for point,row in enumerate(h):
            if row['point']!=point or row['lambda_']!=job['lambdas'][point] or row['updates']!=(30+6*(point+1))*10:raise ValueError('Path schedule differs')
            norm=np.asarray(row['norm']);removed[(removed==0)&(norm==0)]=point+1
            if np.any(norm):last=norm
            if removed.tolist()!=row['removed']:raise ValueError('Removal trace differs')
            if job['hierarchy'] and row['hierarchy_violation']>2e-5:raise ValueError('Hierarchy violated')
            if row['start_parameters']!=(dense_hashes if job['cold_weights'] else previous):raise ValueError('Weight continuation differs')
            expected_entries=0 if point==0 or job['reset_optimizer'] else len(dense_hashes)
            if row['start_optimizer_entries']!=expected_entries:raise ValueError('Optimizer continuation differs')
            previous=row['end_parameters']
        scores=np.where(removed==0,396,removed)
        if r['censored_features']!=int((removed==0).sum()) or r['last_nonempty_scores']!=last.tolist() or r['last_nonempty_recall']!=evaluate(last,ids,support):raise ValueError('Secondary readout differs')
    np.testing.assert_array_equal(scores,r['scores'])
    if r['evaluation']!=evaluate(scores,ids,support,current=job['method']=='current'):raise ValueError('Recovery differs')
    return r


def summary(root,p,status):
    rows=[]
    for j in p['jobs']:
        if not (root/'accepted'/f'{j["job_id"]}.json').exists():continue
        r=validate_job(root,j)
        rows.append(dict(job_id=j['job_id'],arm=j['arm'],instance=j['instance'],**r['evaluation'],
                         updates=r['updates'],guard_activations=r['guard_activations'],censored_features=r['censored_features'],
                         secondary_readout=r.get('last_nonempty_recall')))
    pairs=[]
    for a,b,label in CONTRASTS:
        for i in (1,2):
            x=next((r for r in rows if (r['arm'],r['instance'])==(a,i)),None);y=next((r for r in rows if (r['arm'],r['instance'])==(b,i)),None)
            if x and y:pairs.append(dict(contrast=label,instance=i,delta=x['recall_at_k']-y['recall_at_k'],
                lower=x['recall_at_k_lower']-y['recall_at_k_upper'],upper=x['recall_at_k_upper']-y['recall_at_k_lower']))
    return dict(status=status,rows=rows,paired_differences=pairs)


def report(root,p,status):
    s=summary(root,p,status);write_json(root/'summary.json',s)
    text=['# XOR512: components at equal update budgets','',f'Status: **{status}**; {len(s["rows"])}/16 accepted jobs.','',
          'Two fresh datasets, 720 fit rows, batch72, exactly24,000 updates and1,728,000 examples per completed arm. No validation/support-driven stopping. Current: C=.01,rho1,lr.001.','',
          '| Arm | Instance1 Recall@2 [tie bounds] | Instance2 | Mean |','|---|---:|---:|---:|']
    for arm in ARMS:
        rr=[next((r for r in s['rows'] if (r['arm'],r['instance'])==(arm,i)),None) for i in (1,2)]
        v=[f"{r['recall_at_k']:.0%} [{r['recall_at_k_lower']:.0%},{r['recall_at_k_upper']:.0%}]" if r else 'pending' for r in rr]
        mean=f"{sum(r['recall_at_k'] for r in rr)/2:.0%}" if all(rr) else 'pending'
        text.append(f'| {arm} | {v[0]} | {v[1]} | {mean} |')
    text+=['','| Paired intervention minus control | Instance | Delta (pp) | Tie interval (pp) |','|---|---:|---:|---:|']
    for r in s['paired_differences']:text.append(f"| {r['contrast']} | {r['instance']} | {100*r['delta']:+.0f} | [{100*r['lower']:+.0f},{100*r['upper']:+.0f}] |")
    text+=['','All LassoNet arms use official0.0.20 model/prox plus the unchanged zero-norm guard in a NEW fixed-budget loop:30 dense Adam epochs and395 points with6 SGD epochs each. Lambda=3.2768*1.02^point. No early stopping/backtracking; continue scheduled updates after zero support. This is not the original full-path reference. Equal updates/examples do not equal FLOPs/wall time; architectures and primary readouts differ across method families.',
           'No-skip retains selection/hierarchy. No-hierarchy keeps group-L1 on skip coefficients but leaves nonlinear input weights unconstrained. Reset-optimizer resets SGD at each path point. Cold-restart additionally restores the same dense weights: compare it to reset-optimizer to isolate weight continuation.',
           'Primary LassoNet readout: first-removal point; unremoved features tie above removed features (censored). Current: final absolute effective gate. Secondary LassoNet readout below is last nonempty path-point skip norm, selected without truth. Do not pick the better readout after outcomes. Incomplete/tied contrasts cannot establish superiority. Component necessity is interpretable only if the controlled reference recovers on that instance. Two fresh instances do not establish a general law or defaults.','',
           '| LassoNet job | Primary Recall@2 | Last-nonempty Recall@2 [bounds] | Censored | Adapter activations |','|---|---:|---:|---:|---:|']
    for r in s['rows']:
        if r['secondary_readout']:
            e=r['secondary_readout'];text.append(f"| {r['job_id']} | {r['recall_at_k']:.0%} | {e['recall_at_k']:.0%} [{e['recall_at_k_lower']:.0%},{e['recall_at_k_upper']:.0%}] | {r['censored_features']} | {r['guard_activations']} |")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,5))
    for i,marker in ((1,'o'),(2,'s')):
        rr=[next((r for r in s['rows'] if (r['arm'],r['instance'])==(a,i)),None) for a in ARMS]
        if not any(rr):continue
        v=np.array([r['recall_at_k'] if r else np.nan for r in rr]);lo=np.array([r['recall_at_k_lower'] if r else np.nan for r in rr]);hi=np.array([r['recall_at_k_upper'] if r else np.nan for r in rr])
        ax.errorbar(np.arange(8)+(i-1.5)*.08,v,yerr=[v-lo,hi-v],fmt=marker,capsize=4,label=f'Fresh instance {i}')
    ax.set(xticks=range(8),xticklabels=[a.replace('lasso_','L: ').replace('current_','Current: ').replace('_',' ') for a in ARMS],ylim=(-.05,1.05),ylabel='Recall@2',title='24,000 updates per arm; bars show exact-score tie bounds')
    ax.tick_params(axis='x',labelrotation=25)
    if ax.get_legend_handles_labels()[0]:ax.legend()
    ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(root/'figures/recall.png',dpi=160);plt.close(fig)
    text+=['','![Recall@2](figures/recall.png)','']
    (root/'SUMMARY.md').write_text('\n'.join(text),encoding='utf-8')
    return s


def verify_completion(root,expected):
    p=verify(root,expected);c=base.read(root/'completion.json')
    if c['freeze_sha256']!=expected or c['completed_jobs']!=16:raise ValueError('Incomplete completion')
    for name,sha in c['files'].items():
        if common.sha(root/name)!=sha:raise ValueError(f'Output changed: {name}')
    s=summary(root,p,'complete')
    if len(s['rows'])!=16 or len(s['paired_differences'])!=14 or s!=base.read(root/'summary.json'):raise ValueError('Summary differs')
    for j in p['jobs']:
        if base.read(root/'accepted'/f'{j["job_id"]}.json')!=dict(job_id=j['job_id'],freeze_sha256=expected,completion_sha256=common.sha(root/'jobs'/j['job_id']/'completion.json')):raise ValueError('Acceptance differs')
    return dict(status='verified',completed_jobs=16,freeze_sha256=expected)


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
        from experiments.deep_regularization.xor_components_worker import run_job
        run_job(r/'inputs'/j['input'],r/'jobs'/j['job_id'],j,a.deadline)


if __name__=='__main__':main()
