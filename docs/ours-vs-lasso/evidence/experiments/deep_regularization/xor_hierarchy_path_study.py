"""Controlled hierarchy x RatioNorm penalty-path follow-up on observed XOR512 data."""
import argparse
import json
from pathlib import Path
import shutil
import sys

SOURCE_ROOT=Path(__file__).resolve().parents[2]
for path in (SOURCE_ROOT,SOURCE_ROOT/'src',SOURCE_ROOT/'vendor'):sys.path.insert(0,str(path))
import numpy as np
import torch
from deep_regularization.runner import write_json
from experiments.deep_regularization import adaptive_study as base, study as common
from experiments.deep_regularization import xor_hierarchy_study as parent_study
from experiments.deep_regularization import xor_hierarchy_continuation as preservation
from experiments.deep_regularization import xor_hierarchy_path_worker as worker

STUDY_ID='xor_hierarchy_path_20261112_v1'
PROTOCOL='docs/plans/PLAN_20261112_XOR_HIERARCHY_PATH_V1.md'
PARENT_FREEZE=preservation.PARENT_FREEZE
NEW_ARMS=('hierarchy_ramp','hierarchy_fixed1','current_ramp','current_fixed1')
ARMS=('current_C001','hierarchy_C001','current_fixed1','hierarchy_fixed1','current_ramp','hierarchy_ramp')
CONTRASTS=(('hierarchy_ramp','hierarchy_fixed1','hierarchy_schedule'),
 ('current_ramp','current_fixed1','current_schedule'),
 ('hierarchy_ramp','current_ramp','whole_transfer_ramp'),
 ('hierarchy_fixed1','current_fixed1','whole_transfer_fixed1'),
 ('hierarchy_ramp','hierarchy_C001','hierarchy_recipe'),
 ('current_ramp','current_C001','current_recipe'),
 ('hierarchy_fixed1','hierarchy_C001','hierarchy_strength'),
 ('current_fixed1','current_C001','current_strength'))


def schedule():
    return [0.]*360+np.geomspace(.0001,1.,1800).tolist()+[1.]*240


def jobs_from_records(records):
    jobs=[]
    for arm in NEW_ARMS:
        family='hierarchy' if arm.startswith('hierarchy') else 'current'
        for r in records:
            jobs.append(dict(job_id=f'xor512_i{r["instance"]}_{arm}',arm=arm,family=family,instance=r['instance'],
                seed=r['init_seed'],sampler_seed=r['sampler_seed'],input=r['input'],input_sha256=r['input_sha256'],
                p=512,k=2,n_train=720,epochs=2400,batch_size=72,updates=24000,hidden_dims=[32,32],device='cuda:0',
                C=1.,rho=1.,lr=.001,M=10. if family=='hierarchy' else None,
                C_schedule=schedule() if arm.endswith('ramp') else [1.]*2400,
                study_id=STUDY_ID,protocol_ref=PROTOCOL))
    return jobs


def prepare(root,parent,verification):
    if root.exists() or root.is_relative_to(parent):raise FileExistsError('New separate study required')
    checked,proofs=common.validate_verification(verification,'local')
    pp=parent_study.verify(parent,PARENT_FREEZE);preservation.parent_state(parent,pp)
    before=preservation.inventory(parent);identity=preservation.numerical_identity(parent)
    reused=[j for j in pp['jobs'] if j['arm'] in ('current','hierarchy_M10')]
    for j in reused:preservation.accepted_result(parent,j,PARENT_FREEZE)
    records=base.read(parent/'inputs/manifest.json')['datasets']
    if preservation.inventory(parent)!=before:raise ValueError('Parent changed')
    root.mkdir(parents=True)
    for f in ('source_snapshot','jobs','accepted','logs','figures','preflight'):(root/f).mkdir()
    shutil.copytree(parent/'inputs',root/'inputs')
    for f in (Path(verification),*proofs.values()):shutil.copy2(f,root/'preflight'/f.name)
    sources=list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))+list((SOURCE_ROOT/'experiments/deep_regularization').glob('*.py'))
    sources += [SOURCE_ROOT/PROTOCOL,SOURCE_ROOT/'pyproject.toml',SOURCE_ROOT/'tests/study/test_xor_hierarchy_path.py']
    for path in sources:
        name=path.relative_to(SOURCE_ROOT).as_posix()
        expected=checked['test_hashes'] if name.startswith('tests/') else checked['source_hashes']
        if path.suffix=='.py' and expected.get(name)!=common.sha(path):raise ValueError(f'Unverified source {name}')
        target=root/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    shutil.copytree(parent/'source_snapshot/vendor',root/'source_snapshot/vendor')
    write_json(root/'parent_evidence.json',dict(files=before,numerical_identity=identity,parent_freeze_sha256=PARENT_FREEZE))
    p=dict(study_id=STUDY_ID,jobs=jobs_from_records(records),reused=reused,parent_root=str(parent),
        runtime=common.runtime_identity(),execution_target='local',budget_seconds=7200,training_deadline_seconds=6900,
        report_every=100,total_evaluations=12,reused_evaluations=4,regularizer='ratio_norm_v1',standalone_L1=False)
    write_json(root/'study.json',p)
    write_json(root/'freeze.json',dict(files=preservation.inventory(root)))
    freeze=common.sha(root/'freeze.json')
    write_json(root/'run_status.json',dict(status='prepared',completed_jobs=0,total_jobs=8,reused_jobs=4,freeze_sha256=freeze))
    report(root,p,'prepared')
    return dict(freeze_sha256=freeze,frozen_files=len(base.read(root/'freeze.json')['files']),new_jobs=8,reused_jobs=4)


def verify(root,expected):
    if common.sha(root/'freeze.json')!=expected:raise ValueError('Freeze differs')
    for name,digest in base.read(root/'freeze.json')['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or common.sha(path)!=digest:raise ValueError(f'Frozen file differs: {name}')
    p=base.read(root/'study.json');parent=Path(p['parent_root']);proof=base.read(root/'parent_evidence.json')
    if common.sha(parent/'freeze.json')!=PARENT_FREEZE or preservation.inventory(parent)!=proof['files']:
        raise ValueError('Parent evidence changed')
    pp=base.read(parent/'study.json');preservation.parent_state(parent,pp)
    records=base.read(root/'inputs/manifest.json')['datasets']
    if (p['study_id']!=STUDY_ID or p['jobs']!=jobs_from_records(records)
        or p['reused']!=[j for j in pp['jobs'] if j['arm'] in ('current','hierarchy_M10')]
        or p['budget_seconds']!=7200 or p['training_deadline_seconds']!=6900
        or p['regularizer']!='ratio_norm_v1' or p['standalone_L1'] is not False):raise ValueError('Design differs')
    for name,digest in proof['numerical_identity'].items():
        if common.sha(root/'source_snapshot'/name)!=digest:raise ValueError('Underlying numerical module changed')
    for path in (parent/'inputs').iterdir():
        if common.sha(root/'inputs'/path.name)!=common.sha(path):raise ValueError('Reused input changed')
    return p


def validate_job(root,job,*,replay=True,parent=None):
    parent=Path(parent or base.read(root/'study.json')['parent_root'])
    d=root/'jobs'/job['job_id'];c=base.read(d/'completion.json');r=base.read(d/'result.json');cfg=base.read(d/'worker_config.json')
    for name,digest in c['files'].items():
        if common.sha(d/name)!=digest:raise ValueError(f'Artifact changed: {name}')
    if c['job_id']!=job['job_id'] or cfg['job']!=job or r['input_sha256']!=job['input_sha256']:raise ValueError('Job identity differs')
    if r['status']!='complete_audited' or r['updates']!=job['updates'] or r['completed_epochs']!=job['epochs']:raise ValueError('Incomplete fit')
    ref=parent/'jobs'/f'xor512_i{job["instance"]}_current'
    if base.read(ref/'batch_orders.json')!=base.read(d/'batch_orders.json'):raise ValueError('Minibatches differ')
    if base.read(ref/'initialization.json')!=base.read(d/'initialization.json'):raise ValueError('Initialization differs')
    a=torch.load(ref/'base_initial.pt',map_location='cpu',weights_only=False)
    b=torch.load(d/'base_initial.pt',map_location='cpu',weights_only=False)
    for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    h=[json.loads(s) for s in (d/'history.jsonl').read_text().splitlines()]
    if (len(h)!=job['epochs'] or [row['C'] for row in h]!=job['C_schedule']
        or h[-1]['global_step']!=job['updates'] or r['audit']['status']!='pass'):raise ValueError('Schedule/progress differs')
    initial=torch.load(d/'initial.pt',map_location='cpu',weights_only=False)
    final=torch.load(d/'final.pt',map_location='cpu',weights_only=False)
    worker.audit_schedule(initial,final,job)
    if replay:
        if job['family']=='current':
            audit=worker.audit_run(initial,final,h,cfg['shared_config'],{**job,'multiplier':0},
                expected_cs=job['C_schedule'],expected_algorithm_id=worker.ScheduledCurrentADMM.algorithm_id)
        else:
            samples=torch.load(d/'projection_samples.pt',map_location='cpu',weights_only=False)
            audit=worker.audit_independent(initial,final,h,cfg['shared_config'],job,samples)
        if audit!=r['audit']:raise ValueError('Numerical replay differs')
    scores=np.abs(h[-1]['g']);np.testing.assert_array_equal(scores,r['scores'])
    with np.load(root/'inputs'/job['input'],allow_pickle=False) as data:ids=data['original_feature_ids'];support=data['support']
    if r['original_feature_ids']!=ids.tolist() or r['evaluation']!=worker.evaluate(scores,ids,support):raise ValueError('Recall differs')
    actual=r['actual_algorithm'];wanted=worker.ScheduledHierarchyADMM if job['family']=='hierarchy' else worker.ScheduledCurrentADMM
    if (actual!=cfg['actual_algorithm'] or actual['algorithm']!=wanted.algorithm_id or actual['regularizer']!='ratio_norm_v1'
        or actual['standalone_L1'] is not False or actual['C_schedule']!=job['C_schedule']):raise ValueError('Actual algorithm differs')
    if r['projection_calls']!=(job['updates'] if job['M'] else 0):raise ValueError('Projection count differs')
    if r['changed_column_events']!=sum(row.get('hierarchy',{}).get('changed_columns',0) for row in h):raise ValueError('Intervention count differs')
    return r


def summary(root,p,status):
    rows=[];parent=Path(p['parent_root'])
    for j in p['reused']:
        r=preservation.accepted_result(parent,j,PARENT_FREEZE)
        rows.append(dict(job_id=j['job_id'],instance=j['instance'],arm='current_C001' if j['arm']=='current' else 'hierarchy_C001',
            origin='reused',**r['evaluation'],updates=r['updates'],projection_calls=r['projection_calls'],changed_column_events=r['changed_column_events']))
    for j in p['jobs']:
        receipt=root/'accepted'/f'{j["job_id"]}.json'
        if not receipt.exists():continue
        expected=dict(job_id=j['job_id'],freeze_sha256=common.sha(root/'freeze.json'),completion_sha256=common.sha(root/'jobs'/j['job_id']/'completion.json'))
        if base.read(receipt)!=expected:raise ValueError('Acceptance receipt differs')
        r=validate_job(root,j,replay=False,parent=parent)
        rows.append(dict(job_id=j['job_id'],instance=j['instance'],arm=j['arm'],origin='new',**r['evaluation'],
            updates=r['updates'],projection_calls=r['projection_calls'],changed_column_events=r['changed_column_events']))
    lookup={(r['arm'],r['instance']):r for r in rows};pairs=[]
    for a,b,name in CONTRASTS:
        for i in (1,2):
            if (a,i) in lookup and (b,i) in lookup:
                x,y=lookup[a,i],lookup[b,i]
                pairs.append(dict(contrast=name,instance=i,delta=x['recall_at_k']-y['recall_at_k'],
                    lower=x['recall_at_k_lower']-y['recall_at_k_upper'],upper=x['recall_at_k_upper']-y['recall_at_k_lower']))
    for i in (1,2):
        a=next((x for x in pairs if x['contrast']=='hierarchy_schedule' and x['instance']==i),None)
        b=next((x for x in pairs if x['contrast']=='current_schedule' and x['instance']==i),None)
        if a and b:pairs.append(dict(contrast='whole_transfer_by_schedule',instance=i,delta=a['delta']-b['delta'],lower=a['lower']-b['upper'],upper=a['upper']-b['lower']))
    means=[dict(arm=arm,instances=[lookup[arm,i]['recall_at_k'] for i in (1,2)],
        mean_recall=sum(lookup[arm,i]['recall_at_k'] for i in (1,2))/2)
        for arm in ARMS if all((arm,i) in lookup for i in (1,2))]
    return dict(status=status,rows=rows,paired_differences=pairs,means=means)


def report(root,p,status):
    s=summary(root,p,status);write_json(root/'summary.json',s)
    lines=['# XOR512: hierarchy plus increasing RatioNorm penalty','',f'Status: **{status}**; {len(s["rows"])-4}/8 new fits and 4 reused controls.','',
        'Recall@2 only. The same two previously observed datasets; no new independent confirmation. Each arm has24,000 updates,2400epochs,batch72,rho1,lr.001. M10 remains primary; no M selection.',
        'Penalty is C(t)*RatioNorm(z), with the original signed prox, not standalone L1. RatioNorm itself is ||z||1/||z||2 (R(0)=1). All weights, Adam moments and z/u continue.',
        'Ramp: C=0 for360epochs (consensus and hierarchy remain);1800 log-spaced values .0001 to1;240epochs at1. Fixed-endpoint control: C=1 throughout. No truth-driven stopping or path readout.','',
        '| Arm | Instance1 Recall@2 [bounds] | Instance2 | Mean |','|---|---:|---:|---:|']
    for arm in ARMS:
        rr=[next((x for x in s['rows'] if (x['arm'],x['instance'])==(arm,i)),None) for i in (1,2)]
        text=[f"{x['recall_at_k']:.0%} [{x['recall_at_k_lower']:.0%},{x['recall_at_k_upper']:.0%}]" if x else 'pending' for x in rr]
        mean=f"{sum(x['recall_at_k'] for x in rr)/2:.0%}" if all(rr) else 'pending'
        lines.append(f'| {arm} | {text[0]} | {text[1]} | {mean} |')
    lines+=['','| Contrast | Instance | Delta (pp) | Tie bounds (pp) |','|---|---:|---:|---:|']
    for x in s['paired_differences']:lines.append(f"| {x['contrast']} | {x['instance']} | {100*x['delta']:+.0f} | [{100*x['lower']:+.0f},{100*x['upper']:+.0f}] |")
    lines+=['','The primary within-hierarchy contrast is ramp minus fixed1. Whole-transfer comparisons also change parameterization/readout: current final|g| versus hierarchy final|theta|. Their difference-in-differences is not a pure hierarchy interaction.',
        'All-zero scores select no features; exact positive ties retain bounds. Incomplete/tied evidence cannot establish a definitive ranking. Two observed instances and one schedule cannot establish a general law, best schedule or defaults. Equal updates do not equal FLOPs/time. Original studies and plots remain unchanged.','',
        '| Job | Projection calls | Changed-column events |','|---|---:|---:|']
    for x in s['rows']:lines.append(f"| {x['job_id']} | {x['projection_calls']} | {x['changed_column_events']} |")
    lines+=['','Projection activity is an intervention check, not a success metric.','', '![Recall@2](figures/recall.png)','', '![Predetermined schedules](figures/schedules.png)']
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,5))
    for i,marker,offset in ((1,'o',-.06),(2,'s',.06)):
        for n,arm in enumerate(ARMS):
            r=next((x for x in s['rows'] if (x['arm'],x['instance'])==(arm,i)),None)
            if r:ax.errorbar(n+offset,r['recall_at_k'],yerr=[[r['recall_at_k']-r['recall_at_k_lower']],[r['recall_at_k_upper']-r['recall_at_k']]],fmt=marker,color=f'C{i-1}',capsize=4,label=f'Observed instance {i}' if n==0 else None)
    ax.set_xticks(range(len(ARMS)),['Current\nC=.01 (reused)','Hierarchy\nC=.01 (reused)','Current\nC=1','Hierarchy\nC=1','Current\nramp','Hierarchy\nramp'])
    ax.set(ylabel='Recall@2',ylim=(-.05,1.05),title='XOR512: increasing RatioNorm penalty; 24,000 updates')
    ax.legend();ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(root/'figures/recall.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.plot(range(1,2401),schedule(),label='Ramp');ax.axhline(1,color='C1',label='Fixed C=1');ax.axhline(.01,color='C2',ls='--',label='Reused C=.01')
    ax.set(xlabel='Epoch',ylabel='RatioNorm C',yscale='symlog',title='Frozen penalty schedule (linear near zero)');ax.legend();fig.tight_layout();fig.savefig(root/'figures/schedules.png',dpi=150);plt.close(fig)
    return s


def verify_completion(root,expected):
    p=verify(root,expected);c=base.read(root/'completion.json')
    if c['freeze_sha256']!=expected or c['completed_jobs']!=8:raise ValueError('Incomplete study')
    for name,digest in c['files'].items():
        if common.sha(root/name)!=digest:raise ValueError(f'Changed output {name}')
    s=summary(root,p,'complete')
    if s!=base.read(root/'summary.json') or len(s['rows'])!=12 or len(s['paired_differences'])!=18 or len(s['means'])!=6:raise ValueError('Report differs')
    return dict(status='verified',new_jobs=8,reused_jobs=4,report_rows=12,contrasts=18,freeze_sha256=expected)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run','worker','verify'))
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--parent',type=Path);parser.add_argument('--verification',type=Path)
    parser.add_argument('--freeze');parser.add_argument('--job');parser.add_argument('--deadline',type=float)
    args=parser.parse_args();root=args.root.resolve()
    if args.action=='prepare':print(json.dumps(prepare(root,args.parent.resolve(),args.verification)))
    elif args.action=='verify':print(json.dumps(verify_completion(root,args.freeze)))
    elif args.action=='run':base.run(root,args.freeze,entrypoint=Path(__file__).resolve(),verifier=verify,reporter=report,completion_verifier=verify_completion,job_validator=validate_job)
    else:
        p=verify(root,args.freeze);state=base.read(root/'run_status.json')
        if not Path(__file__).resolve().is_relative_to(root/'source_snapshot') or state['status']!='running' or state['current_job']!=args.job:
            raise RuntimeError('Active frozen worker identity required')
        j=next(j for j in p['jobs'] if j['job_id']==args.job)
        worker.run_job(root/'inputs'/j['input'],root/'jobs'/args.job,j,args.deadline)


if __name__=='__main__':main()
