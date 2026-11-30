"""One-shot XOR512 duration/C-schedule comparison and LassoNet reference."""
import argparse
from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

SOURCE_ROOT=Path(__file__).resolve().parents[2]
for path in (SOURCE_ROOT,SOURCE_ROOT/'src',SOURCE_ROOT/'vendor'):sys.path.insert(0,str(path))
import numpy as np
from deep_regularization.runner import write_json
from experiments.deep_regularization import adaptive_study as base, study as common
from experiments.deep_regularization.round2_data import make_arrays,_seed_values
from experiments.deep_regularization.study_data import generate_dataset,array_sha256,PROVENANCE
from experiments.deep_regularization.lassonet_reference import BENCHMARK_PROFILE,boundary_tie_diagnostics,rank_features

STUDY_ID='xor_path_20261109_v1'
PROTOCOL='docs/plans/PLAN_20261109_XOR_PATH_V1.md'
ARMS=('baseline_120','fixed_01_800','fixed_10_800','ramp_800','lassonet')
LABELS=('C=.01,120ep','C=.01,800ep','C=.1,800ep','C ramp,800ep','LassoNet')
SEED_BASES=(2056110900,2156110900,2256110900,2456110900,2556110900)
CONTRASTS=(('fixed_01_800','baseline_120','duration'),('fixed_10_800','fixed_01_800','strength'),
           ('ramp_800','fixed_10_800','schedule'),('ramp_800','fixed_01_800','combined_recipe'),
           ('lassonet','baseline_120','whole_pipeline_reference'))


def c_schedule(arm):
    if arm=='baseline_120':return [.01]*120
    if arm=='fixed_01_800':return [.01]*800
    if arm=='fixed_10_800':return [.1]*800
    if arm=='ramp_800':return [0.]*120+np.geomspace(.0001,.1,600).tolist()+[.1]*80
    raise ValueError('Unknown current-method arm')


def jobs_from_records(records):
    jobs=[]
    # Both short baselines first, then both references, then the longer pairs.
    for arm in ('baseline_120','lassonet','fixed_01_800','fixed_10_800','ramp_800'):
        for r in records:
            j=dict(job_id=f"xor512_i{r['instance']}_{arm}",instance=r['instance'],arm=arm,input=r['input'],
                   input_sha256=r['input_sha256'],seed=r['init_seed'],p=512,k=2,task='xor',n_train=720,
                   baseline_job_id=f"xor512_i{r['instance']}_baseline_120",study_id=STUDY_ID,protocol_ref=PROTOCOL)
            if arm=='lassonet':
                j.update(method='lassonet',config=dict(seed=r['init_seed'],device='cpu',runtime_profile='cpu_reference_v1',
                    max_sparse_points=1000,profile=deepcopy(BENCHMARK_PROFILE),skip_prediction=True))
            else:
                seq=c_schedule(arm)
                j.update(method='current',C=seq[-1],rho=1.,lr=.001,device='cuda:0',epochs=len(seq),C_schedule=seq,
                         batch_size=64,hidden_dims=[32,32],checkpoint_every=len(seq))
            jobs.append(j)
    return jobs


def prepare(root,verification):
    _,proofs=common.validate_verification(verification,'local')
    if root.exists():raise FileExistsError('Study already exists; never overwrite preparation')
    prior_paths=sorted((SOURCE_ROOT/'results/studies').glob('*/inputs/manifest.json'))
    priors=[base.read(p) for p in prior_paths]
    prior_seeds=set().union(*(set(_seed_values(p)) for p in priors))
    proposed=[b+i*10 for b in SEED_BASES for i in (1,2)]
    if len(set(proposed))!=10 or prior_seeds.intersection(proposed):raise ValueError('Fresh seed collision')
    raw_seen={d['raw_sha256'] for p in priors for d in p.get('datasets',[]) if 'raw_sha256' in d}
    generator=SOURCE_ROOT/PROVENANCE['source']
    if common.sha(generator)!=PROVENANCE['sha256']:raise ValueError('Generator identity differs')
    root.mkdir(parents=True)
    for name in ('inputs','jobs','accepted','logs','source_snapshot','preflight','figures','prior_inputs','reference'):(root/name).mkdir()
    for p in (Path(verification),*proofs.values()):shutil.copy2(p,root/'preflight'/p.name)
    shutil.copy2(generator,root/'reference/generator.py')
    for i,p in enumerate(prior_paths):shutil.copy2(p,root/'prior_inputs'/f'{i}_{p.parents[1].name}.json')
    records=[]
    for i in (1,2):
        seeds=dict(zip(('data_seed','init_seed','permutation_seed','split_seed','validation_seed'),(b+i*10 for b in SEED_BASES)))
        raw,y=generate_dataset('xor',seeds['data_seed'],1000,512);digest=array_sha256(raw)
        if digest in raw_seen:raise ValueError('Duplicate raw data')
        raw_seen.add(digest)
        arrays=make_arrays(raw,y,stage='skip',**{k:seeds[k] for k in ('split_seed','validation_seed','permutation_seed')})
        name=f'xor512_i{i}.npz';np.savez_compressed(root/'inputs'/name,**arrays)
        records.append(dict(instance=i,task='xor',p=512,**seeds,input=name,input_sha256=common.sha(root/'inputs'/name),
                            raw_sha256=digest,array_sha256={k:array_sha256(v) for k,v in arrays.items()}))
    write_json(root/'inputs/manifest.json',dict(study_id=STUDY_ID,datasets=records,generator_provenance=PROVENANCE,
        split_sizes=dict(train=720,val=80,test=200),fresh_seed_intersection=[]))
    sources=list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))+list((SOURCE_ROOT/'experiments/deep_regularization').glob('*.py'))
    sources += [SOURCE_ROOT/PROTOCOL,SOURCE_ROOT/'pyproject.toml',SOURCE_ROOT/'tests/study/test_xor_path.py']
    for p in sources:
        dest=root/'source_snapshot'/p.relative_to(SOURCE_ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    import lassonet
    package=Path(lassonet.__file__).parent
    for p in package.rglob('*.py'):
        dest=root/'source_snapshot/vendor/lassonet'/p.relative_to(package);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    dist=importlib.metadata.distribution('lassonet')
    for name in dist.files or []:
        if Path(name).name.upper()=='LICENSE':shutil.copy2(dist.locate_file(name),root/'source_snapshot/vendor/lassonet/LICENSE')
    protocol=dict(study_id=STUDY_ID,jobs=jobs_from_records(records),execution_target='local',runtime=common.runtime_identity(),
                  budget_seconds=7200,training_deadline_seconds=6900,reserve_seconds=300,report_every=2,
                  metric='Final Recall@2 only',policy='One launch, first failure stops, no retry/resume/extension',
                  current_pairing='Same inputs, model initialization, continuous Adam and minibatch RNG; equal 9600 updates across long arms',
                  reference_boundary='LassoNet has different preprocessing, readout, optimizer and compute; positive reference, not causal component attribution')
    write_json(root/'study.json',protocol)
    write_json(root/'freeze.json',dict(files={p.relative_to(root).as_posix():common.sha(p) for p in root.rglob('*') if p.is_file()}))
    digest=common.sha(root/'freeze.json')
    write_json(root/'run_status.json',dict(status='prepared',completed_jobs=0,total_jobs=10,freeze_sha256=digest))
    report(root,protocol,'prepared')
    return digest


def verify(root,expected):
    if common.sha(root/'freeze.json')!=expected:raise ValueError('Freeze mismatch')
    for name,digest in base.read(root/'freeze.json')['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or common.sha(p)!=digest:raise ValueError(f'Frozen file differs: {name}')
    records=base.read(root/'inputs/manifest.json')['datasets'];p=base.read(root/'study.json')
    if len(records)!=2 or {r['instance'] for r in records}!={1,2} or p['study_id']!=STUDY_ID or p['jobs']!=jobs_from_records(records):
        raise ValueError('Job design differs')
    return p


def validate_job(root,job):
    directory=root/'jobs'/job['job_id'];completion=base.read(directory/'completion.json')
    if completion['job_id']!=job['job_id']:raise ValueError('Job identity differs')
    for name,digest in completion['files'].items():
        if common.sha(directory/name)!=digest:raise ValueError(f'Artifact differs: {name}')
    r=base.read(directory/'result.json');cfg=base.read(directory/'worker_config.json')
    if cfg['job']!=job or r['input_sha256']!=job['input_sha256'] or r['status']!='complete_audited':raise ValueError('Result identity differs')
    with np.load(root/'inputs'/job['input'],allow_pickle=False) as data:ids=data['original_feature_ids'];support=set(data['support'].tolist())
    if job['method']=='current':
        h=[json.loads(s) for s in (directory/'history.jsonl').read_text().splitlines()]
        if len(h)!=job['epochs'] or r['completed_epochs']!=job['epochs'] or r['audit']['status']!='pass':raise ValueError('Epoch/audit mismatch')
        if [x['C'] for x in h]!=job['C_schedule']:raise ValueError('C schedule differs')
        if h[-1]['global_step']!=job['epochs']*12:raise ValueError('Update budget differs')
        scores=np.asarray(r['scores_in_model_order'])
        np.testing.assert_array_equal(scores,np.abs(h[-1]['g']))
        np.testing.assert_array_equal(r['original_feature_ids'],ids)
        if job['arm']!='baseline_120':
            bd=root/'jobs'/job['baseline_job_id'];bh=[json.loads(s) for s in (bd/'history.jsonl').read_text().splitlines()]
            if base.read(bd/'initialization.json')!=base.read(directory/'initialization.json'):raise ValueError('Initialization not paired')
            if [x['sampler_rng_sha256'] for x in h[:120]]!=[x['sampler_rng_sha256'] for x in bh]:raise ValueError('Prefix minibatches not paired')
            if job['arm']=='fixed_01_800' and h[:120]!=bh:raise ValueError('Long baseline differs from 120-epoch prefix')
            long=root/'jobs'/f"xor512_i{job['instance']}_fixed_01_800"
            if long!=directory and (long/'completion.json').exists():
                lh=[json.loads(s) for s in (long/'history.jsonl').read_text().splitlines()]
                if [x['sampler_rng_sha256'] for x in h]!=[x['sampler_rng_sha256'] for x in lh]:raise ValueError('Long-arm minibatches not paired')
    else:
        ref=directory/'reference';rr=base.read(ref/'result.json');rc=base.read(ref/'completion.json')
        for name,digest in rc['artifact_hashes'].items():
            if common.sha(ref/name)!=digest:raise ValueError('Reference artifact mismatch')
        if rr['status']!='completed' or rr['config']!=job['config'] or rr['last_selected_count']!=0 or rr['evaluation']!=r['evaluation']:
            raise ValueError('Reference identity/path mismatch')
        if rr['preprocessing']['n_fit']!=720:raise ValueError('Reference scaler trained on incorrect rows')
        for name,digest in rr['package']['sources'].items():
            if common.sha(root/'source_snapshot/vendor/lassonet'/name)!=digest:raise ValueError('Reference package differs from freeze')
        with np.load(ref/'scores.npz',allow_pickle=False) as saved:
            scores=saved['scores'];np.testing.assert_array_equal(saved['original_feature_ids'],ids)
        paths=[json.loads(s) for s in (ref/'path.jsonl').read_text().splitlines()]
        np.testing.assert_array_equal(scores,np.array(paths[-1]['first_removal_lambda']))
    if not np.isfinite(scores).all():raise ValueError('Nonfinite scores')
    if job['method']=='current':
        from deep_regularization.readouts import FeatureScores
        from deep_regularization.evaluation import evaluate_features
        from experiments.deep_regularization.current_method import _tie_diagnostics
        fs=FeatureScores(scores,tuple(map(int,ids)),'abs_effective_gate_v1','gated_mlp_v1')
        recall=evaluate_features(fs,2,support)['recall_at_k'];ties=_tie_diagnostics(fs,support,2)
    else:
        recall=len(set(ids[rank_features(scores,ids)[:2]])&support)/2
        ties=boundary_tie_diagnostics(scores,ids,support)
    if r['evaluation']['recall_at_k']!=recall:raise ValueError('Recall differs from scores')
    for key in ('recall_at_k_lower','recall_at_k_upper','boundary_crossed_by_tie'):
        if r['evaluation'][key]!=ties[key]:raise ValueError('Tie bounds differ')
    return r


def summary(root,protocol,status):
    rows=[]
    for j in protocol['jobs']:
        if not (root/'accepted'/f"{j['job_id']}.json").exists():continue
        r=validate_job(root,j);e=r['evaluation']
        rows.append(dict(job_id=j['job_id'],instance=j['instance'],arm=j['arm'],recall=e['recall_at_k'],
            lower=e['recall_at_k_lower'],upper=e['recall_at_k_upper'],ambiguous=e['boundary_crossed_by_tie'],
            updates=r.get('optimizer_steps',r.get('audit',{}).get('neural_steps')),elapsed_seconds=r['elapsed_seconds'],
            guard_activations=r.get('prox_boundary_guard',{}).get('fallback_calls',0)))
    contrasts=[]
    for aa,bb,name in CONTRASTS:
        for i in (1,2):
            a=next((r for r in rows if (r['arm'],r['instance'])==(aa,i)),None);b=next((r for r in rows if (r['arm'],r['instance'])==(bb,i)),None)
            if a and b:contrasts.append(dict(name=name,instance=i,difference=a['recall']-b['recall'],lower=a['lower']-b['upper'],upper=a['upper']-b['lower']))
    means=[dict(arm=a,mean_recall=sum(r['recall'] for r in rows if r['arm']==a)/2,
                instances=[r['recall'] for r in rows if r['arm']==a]) for a in ARMS if sum(r['arm']==a for r in rows)==2]
    return dict(status=status,rows=rows,paired_differences=contrasts,means=means)


def report(root,protocol,status):
    s=summary(root,protocol,status);write_json(root/'summary.json',s)
    lines=['# XOR512: training duration and predetermined C schedule','',f"Status: **{status}**; accepted {len(s['rows'])}/10 jobs.",'',
        'Two fresh independent datasets, shared720/80/200 train/validation/test rows. Recall@2 only. Current arms: rho1,lr.001,square32/32,restored-default-weight initialization.',
        'The C ramp has120 zero-ratio epochs,600 log-spaced proximal weights C=.0001 to.1,then80 epochs at.1. Adam/z/u are continuous. The zero-ratio warmup retains neural consensus; it is not BCE-only pretraining.','',
        '| Arm | Instance1 | Instance2 | Mean Recall@2 |','|---|---:|---:|---:|']
    for arm in ARMS:
        vals=[next((r for r in s['rows'] if (r['arm'],r['instance'])==(arm,i)),None) for i in (1,2)]
        texts=[f"{r['recall']:.1%}"+(f" [{r['lower']:.1%},{r['upper']:.1%}]" if r['ambiguous'] else '') if r else 'pending' for r in vals]
        mean=f"{sum(r['recall'] for r in vals)/2:.1%}" if all(r is not None for r in vals) else 'pending'
        lines.append(f'| {arm} | '+ ' | '.join(texts)+f' | {mean} |')
    lines+=['','| Contrast (first minus second) | Instance | Recall difference (pp) |','|---|---:|---:|']
    lines += [f"| {r['name']} | {r['instance']} | {100*r['difference']:+.1f} |" for r in s['paired_differences']]
    lines+=['','All long current arms receive9600 updates; the short baseline receives1440. The long C=.01 run must exactly reproduce the short baseline prefix.',
        'LassoNet is a whole-pipeline positive reference with train-only z-scoring, official0.0.20 plus the same zero-norm radial adapter, hierarchy, full path and first-removal readout. Its actual update budget differs; it is not a matched-compute component comparison.',
        'Two instances support limited replication only. No epoch selection by true support, no default promotion, no incomplete/tied definitive rankings. Original studies and plots remain closed.','',
        '| Job | Updates | Adapter activations |','|---|---:|---:|']
    lines += [f"| {r['job_id']} | {r['updates']} | {r['guard_activations']} |" for r in s['rows']]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4.4))
    for i,m in ((1,'o'),(2,'s')):
        v=[next((r for r in s['rows'] if (r['arm'],r['instance'])==(a,i)),None) for a in ARMS]
        if not any(x is not None for x in v):continue
        y=np.array([r['recall'] if r else np.nan for r in v]);lo=np.array([r['lower'] if r else np.nan for r in v]);hi=np.array([r['upper'] if r else np.nan for r in v])
        ax.errorbar(np.arange(5)+(i-1.5)*.035,y,yerr=[y-lo,hi-y],marker=m,capsize=3,label=f'Fresh instance{i}')
    ax.set(xticks=range(5),xticklabels=LABELS,ylim=(-.05,1.05),ylabel='Recall@2',title='XOR512: fixed final endpoints')
    if ax.get_legend_handles_labels()[0]:ax.legend()
    ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig(root/'figures/recall.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for arm in ARMS[:-1]:ax.plot(np.arange(len(c_schedule(arm)))+1,c_schedule(arm),label=arm)
    ax.set_yscale('symlog',linthresh=.0001);ax.set(xlabel='Epoch',ylabel='Predetermined C',title='Frozen schedules; rho=1');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(root/'figures/schedules.png',dpi=160);plt.close(fig)
    lines+=['','![Recall@2](figures/recall.png)','','![Predetermined schedules](figures/schedules.png)','']
    (root/'SUMMARY.md').write_text('\n'.join(lines),encoding='utf-8')
    return s


def verify_completion(root,expected):
    p=verify(root,expected);c=base.read(root/'completion.json')
    if c['freeze_sha256']!=expected or c['completed_jobs']!=10:raise ValueError('Incomplete completion')
    for name,digest in c['files'].items():
        if common.sha(root/name)!=digest:raise ValueError(f'Changed output: {name}')
    s=summary(root,p,'complete')
    if len(s['rows'])!=10 or len(s['paired_differences'])!=10 or s!=base.read(root/'summary.json'):raise ValueError('Report differs from saved jobs')
    for j in p['jobs']:
        if base.read(root/'accepted'/f"{j['job_id']}.json")!=dict(job_id=j['job_id'],freeze_sha256=expected,completion_sha256=common.sha(root/'jobs'/j['job_id']/'completion.json')):
            raise ValueError('Accepted identity mismatch')
    return dict(status='verified',completed_jobs=10,freeze_sha256=expected)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run','worker','verify'))
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--verification',type=Path)
    parser.add_argument('--freeze');parser.add_argument('--job');parser.add_argument('--deadline',type=float)
    a=parser.parse_args();root=a.root.resolve()
    if a.action=='prepare':print(prepare(root,a.verification))
    elif a.action=='verify':print(json.dumps(verify_completion(root,a.freeze)))
    elif a.action=='run':base.run(root,a.freeze,entrypoint=__file__,verifier=verify,reporter=report,completion_verifier=verify_completion,job_validator=validate_job)
    else:
        p=verify(root,a.freeze);state=base.read(root/'run_status.json')
        if not Path(__file__).resolve().is_relative_to(root/'source_snapshot') or state['status']!='running' or state['current_job']!=a.job:raise RuntimeError('Matching frozen controller required')
        j=next(j for j in p['jobs'] if j['job_id']==a.job)
        from experiments.deep_regularization.xor_path_worker import run_current,run_reference
        (run_current if j['method']=='current' else run_reference)(root/'inputs'/j['input'],root/'jobs'/j['job_id'],j,a.deadline)


if __name__=='__main__':main()
