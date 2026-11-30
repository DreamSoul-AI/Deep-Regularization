"""First bounded minimal-change round: optimizer policy or feedback frequency."""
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
from experiments.deep_regularization import xor_components_study as parent_study
from experiments.deep_regularization import xor_update_worker as worker
from experiments.deep_regularization.xor_raw_study import inventory, accepted_parent, trajectories, PARENT_FREEZE

STUDY_ID='xor_update_20261119_v1'
PROTOCOL='docs/plans/PLAN_20261119_XOR_UPDATE_V1.md'
ARMS=('baseline','optimizer','feedback')


def jobs_from_parent(jobs):
    controls=[j for j in jobs if j['arm']=='current_affine']
    return [dict(j,job_id=f'xor512_i{j["instance"]}_{arm}',arm=arm,parent_job_id=j['job_id'],
                 per_batch=arm=='feedback',switch_epoch=30 if arm=='optimizer' else None,
                 batch_count=j['n_train']//j['batch_size'],study_id=STUDY_ID,protocol_ref=PROTOCOL)
            for arm in ('optimizer','feedback') for j in controls]


def prepare(root,parent,verification):
    if root.exists() or root.is_relative_to(parent):raise FileExistsError('Separate new study required')
    checked,proofs=common.validate_verification(verification,'local')
    pp=parent_study.verify(parent,PARENT_FREEZE)
    if base.read(parent/'run_status.json')['status']!='complete':raise ValueError('Parent not complete')
    controls=[j for j in pp['jobs'] if j['arm']=='current_affine']
    if len(controls)!=2 or {j['instance'] for j in controls}!={1,2}:raise ValueError('Wrong controls')
    before=inventory(parent)
    for j in controls:accepted_parent(parent,j)
    numerical=list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))
    numerical += [SOURCE_ROOT/'experiments/deep_regularization'/name for name in
                  ('current_method.py','adaptive_worker.py','xor_components_worker.py','lassonet_reference.py')]
    identity={p.relative_to(SOURCE_ROOT).as_posix():common.sha(p) for p in numerical}
    for name,digest in identity.items():
        if common.sha(parent/'source_snapshot'/name)!=digest:raise ValueError(f'Parent numerical source changed: {name}')
    if inventory(parent)!=before:raise ValueError('Parent changed during preparation')
    root.mkdir(parents=True)
    for folder in ('source_snapshot','jobs','accepted','logs','figures','preflight'):(root/folder).mkdir()
    shutil.copytree(parent/'inputs',root/'inputs')
    for path in (Path(verification),*proofs.values()):shutil.copy2(path,root/'preflight'/path.name)
    sources=list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))+list((SOURCE_ROOT/'experiments/deep_regularization').glob('*.py'))
    sources += [SOURCE_ROOT/PROTOCOL,SOURCE_ROOT/'pyproject.toml',SOURCE_ROOT/'tests/study/test_xor_update.py']
    for path in sources:
        name=path.relative_to(SOURCE_ROOT).as_posix()
        expected=checked['test_hashes'] if name.startswith('tests/') else checked['source_hashes']
        if path.suffix=='.py' and expected.get(name)!=common.sha(path):raise ValueError(f'Unverified source: {name}')
        target=root/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    shutil.copytree(parent/'source_snapshot/vendor',root/'source_snapshot/vendor')
    write_json(root/'parent_evidence.json',dict(files=before,numerical_identity=identity,parent_freeze_sha256=PARENT_FREEZE))
    p=dict(study_id=STUDY_ID,jobs=jobs_from_parent(pp['jobs']),reused=controls,parent_root=str(parent),
           runtime=common.runtime_identity(),execution_target='local',budget_seconds=7200,training_deadline_seconds=6900,
           report_every=100,total_evaluations=6,reused_evaluations=2,
           numerical_audit='All online solver certificates and dual recurrences; 129 fixed independent solver replays per fit')
    write_json(root/'study.json',p);write_json(root/'freeze.json',dict(files=inventory(root)))
    freeze=common.sha(root/'freeze.json')
    write_json(root/'run_status.json',dict(status='prepared',completed_jobs=0,total_jobs=4,reused_jobs=2,freeze_sha256=freeze))
    report(root,p,'prepared')
    return dict(freeze_sha256=freeze,frozen_files=len(base.read(root/'freeze.json')['files']),new_jobs=4,reused_jobs=2)


def verify(root,expected):
    if common.sha(root/'freeze.json')!=expected:raise ValueError('Freeze differs')
    for name,digest in base.read(root/'freeze.json')['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or common.sha(path)!=digest:raise ValueError(f'Frozen file differs: {name}')
    p=base.read(root/'study.json');parent=Path(p['parent_root']);proof=base.read(root/'parent_evidence.json')
    if common.sha(parent/'freeze.json')!=PARENT_FREEZE or inventory(parent)!=proof['files']:raise ValueError('Parent changed')
    pp=base.read(parent/'study.json')
    if (p['study_id']!=STUDY_ID or p['jobs']!=jobs_from_parent(pp['jobs'])
        or p['reused']!=[j for j in pp['jobs'] if j['arm']=='current_affine']
        or p['budget_seconds']!=7200 or p['training_deadline_seconds']!=6900):raise ValueError('Design differs')
    for name,digest in proof['numerical_identity'].items():
        if common.sha(root/'source_snapshot'/name)!=digest:raise ValueError('Numerical source differs')
    for path in (parent/'inputs').iterdir():
        if common.sha(root/'inputs'/path.name)!=common.sha(path):raise ValueError('Paired input differs')
    return p


def validate_job(root,job,*,replay=False):
    d=root/'jobs'/job['job_id'];p=base.read(root/'study.json');ref=Path(p['parent_root'])/'jobs'/job['parent_job_id']
    c=base.read(d/'completion.json');r=base.read(d/'result.json');cfg=base.read(d/'package_config.json')
    for name,digest in c['files'].items():
        if common.sha(d/name)!=digest:raise ValueError(f'Artifact changed: {name}')
    if (c['job_id']!=job['job_id'] or base.read(d/'worker_config.json')['job']!=job
        or r['input_sha256']!=job['input_sha256']):raise ValueError('Identity differs')
    if cfg!=worker.config(root/'inputs'/job['input'],d,job):raise ValueError('Resolved configuration differs')
    if r['status']!='complete_audited' or r['updates']!=job['updates'] or r['completed_epochs']!=job['epochs']:raise ValueError('Incomplete fit')
    if base.read(d/'batch_orders.json')!=base.read(ref/'batch_orders.json'):raise ValueError('Minibatches differ')
    initial=torch.load(d/'initial.pt',map_location='cpu',weights_only=False)
    x,_,ids,support,scale=worker.preprocess(root/'inputs'/job['input'],'affine',True)
    if scale!=base.read(d/'worker_config.json')['preprocessing']:raise ValueError('Preprocessing differs')
    if worker.check_initial(initial,torch.load(ref/'initial.pt',map_location='cpu',weights_only=False))!=base.read(d/'initial_pairing.json'):
        raise ValueError('Initial pairing differs')
    if worker.audit_run(d,job,replay=replay)!=r['audit']:raise ValueError('Audit differs')
    trace=np.load(d/'feedback.npy',mmap_mode='r',allow_pickle=False);scores=np.abs(trace[-1,0])
    np.testing.assert_array_equal(scores,r['scores'])
    if r['original_feature_ids']!=ids.tolist() or r['evaluation']!=worker.evaluate(scores,ids,support,current=True):raise ValueError('Recall differs')
    if job['switch_epoch'] is not None:
        with (d/'history.jsonl').open() as a,(ref/'history.jsonl').open() as b:
            for _ in range(job['switch_epoch']):
                row,old=json.loads(next(a)),json.loads(next(b))
                if any(row[k]!=old[k] for k in old if k in row):raise ValueError('Baseline Adam prefix differs')
    return r


def summary(root,p,status):
    rows=[];parent=Path(p['parent_root'])
    for j in p['reused']:
        r=accepted_parent(parent,j)
        rows.append(dict(job_id=j['job_id'],arm='baseline',instance=j['instance'],origin='reused',**r['evaluation']))
    for j in p['jobs']:
        receipt=root/'accepted'/f'{j["job_id"]}.json'
        if not receipt.exists():continue
        if base.read(receipt)!=dict(job_id=j['job_id'],freeze_sha256=common.sha(root/'freeze.json'),completion_sha256=common.sha(root/'jobs'/j['job_id']/'completion.json')):
            raise ValueError('Acceptance differs')
        r=validate_job(root,j)
        rows.append(dict(job_id=j['job_id'],arm=j['arm'],instance=j['instance'],origin='new',**r['evaluation']))
    pairs=[]
    for arm in ARMS[1:]:
        for i in (1,2):
            a=next((r for r in rows if (r['arm'],r['instance'])==(arm,i)),None)
            b=next(r for r in rows if (r['arm'],r['instance'])==('baseline',i))
            if a:pairs.append(dict(arm=arm,instance=i,delta=a['recall_at_k']-b['recall_at_k'],
                                   lower=a['recall_at_k_lower']-b['recall_at_k_upper'],upper=a['recall_at_k_upper']-b['recall_at_k_lower']))
    means=[dict(arm=a,mean_recall=float(np.mean([r['recall_at_k'] for r in rows if r['arm']==a])))
           for a in ARMS if sum(r['arm']==a for r in rows)==2]
    candidates=[a for a in ARMS[1:] if len([r for r in rows if r['arm']==a])==2 and all(r['recall_at_k_lower']==1 for r in rows if r['arm']==a)]
    return dict(status=status,rows=rows,paired_differences=pairs,means=means,successful_observed_candidates=candidates,
                fresh_confirmation=False,interaction_tested=False)


def report(root,p,status):
    s=summary(root,p,status);write_json(root/'summary.json',s)
    lines=['# XOR512: minimal update changes, round 1','',f'Status: **{status}**. {sum(r["origin"]=="new" for r in s["rows"])}/4 new fits; two preserved controls.','',
           'Primary outcome: final nonzero-only |g| Recall@2 after 24,000 neural updates. Same two previously observed datasets, 720 fit rows, affine/local-square 32–32 ReLU, identical initial weights and minibatches, C=.01, rho=1, lr=.001. No L1, added skip, hierarchy, penalty ramp or checkpoint selection.',
           '','Baseline: Adam and epoch-end RatioNorm prox/dual. Optimizer: Adam for 300 updates, then SGD momentum .9, preserving weights/z/u and starting fresh SGD state. Feedback: continuous Adam with the same RatioNorm prox/dual after every minibatch. Each modified arm changes one update policy; the combination is not tested in this budget.',
           '','| Arm | Instance 1 (tie bounds) | Instance 2 (tie bounds) | Mean |','|---|---:|---:|---:|']
    for arm in ARMS:
        rr=[next((r for r in s['rows'] if (r['arm'],r['instance'])==(arm,i)),None) for i in (1,2)]
        vals=[f"{r['recall_at_k']:.0%} [{r['recall_at_k_lower']:.0%}, {r['recall_at_k_upper']:.0%}]" if r else 'pending' for r in rr]
        mean=f"{sum(r['recall_at_k'] for r in rr)/2:.0%}" if all(rr) else 'pending'
        lines.append(f'| {arm} | {vals[0]} | {vals[1]} | {mean} |')
    for r in s['paired_differences']:lines += ['',f"{r['arm']}, instance {r['instance']}: change versus baseline {100*r['delta']:+.0f} pp; tie interval [{100*r['lower']:+.0f}, {100*r['upper']:+.0f}] pp."]
    lines += ['','Observed-data candidates reaching unambiguous 100% on both instances: '+(', '.join(s['successful_observed_candidates']) or 'none accepted yet')+'.',
              '','The preserved controlled LassoNet reference scored 100% on both datasets at the same number of neural updates. Its objective, architecture, readout and optimizer/penalty procedure still differ. This study tests individual transfers, not the unique cause of that whole-pipeline gap.',
              '','All feedback centers/g/z/u and online solver certificates are saved. Every dual recurrence is checked. Independent canonical solver replay uses 129 evenly spaced, predeclared updates per fit, including endpoints; it is not a second complete replay of every prox call. All epoch readouts, initial pairing, actual batch orders and optimizer transition are audited.',
              '','More frequent feedback adds computation and changes ADMM dynamics; it is not LassoNet’s joint prox. Fixed lr=.001 does not claim optimal SGD tuning. Equal updates/examples are not equal wall time or FLOPs. The two observed instances support exploratory attribution only; success needs fresh confirmation. If neither change succeeds, optimizer/feedback interactions and other designs remain unresolved. No default changes or automatic extra runs.']
    if status=='complete':
        t=trajectories(root,p,s);write_json(root/'figures/trajectories.json',t);plot(root,t,s)
        lines += ['','![Final and trajectory recovery](figures/recall.png)','![True-feature ranks](figures/true_feature_ranks.png)',
                  '![Cutoff-relative scores](figures/score_ratios.png)']
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return s


def plot(root,t,s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=dict(baseline='#a95a28',optimizer='#196fa3',feedback='#258252')
    for kind,label in (('recall','Recall@2 (%)'),('rank','True-feature rank (1 = best)'),('ratio','True score / second-largest score')):
        fig,axes=plt.subplots(1,2,figsize=(13,4.8),sharey=True)
        for i,ax in enumerate(axes,1):
            for arm in ARMS:
                rows=[r for r in t if (r['instance'],r['arm'])==(i,arm)]
                x=[r['updates'] for r in rows]
                if kind=='recall':ax.plot(x,[100*r['recall_at_k'] for r in rows],color=colors[arm],label=arm,alpha=.8)
                else:
                    for j,style in enumerate(('-','--')):
                        field='rank_lower' if kind=='rank' else 'score_over_second'
                        y=[r['signals'][j][field] for r in rows]
                        ax.plot(x,y,style,color=colors[arm],lw=1,label=f'{arm}: feature {rows[0]["signals"][j]["feature"]}')
                        if kind=='rank':ax.fill_between(x,y,[r['signals'][j]['rank_upper'] for r in rows],color=colors[arm],alpha=.12)
            ax.set_title(f'XOR512 · instance {i}');ax.set_xlabel('Neural updates');ax.grid(alpha=.18);ax.legend(fontsize=8)
            ax.axvline(300,color='gray',ls=':',lw=.7)
            if kind=='recall':ax.set_ylim(-5,105)
            else:
                ax.set_yscale('log');ax.axhline(2 if kind=='rank' else 1,color='black',lw=.8,alpha=.5)
                if kind=='rank':ax.set_ylim(550,.85)
        axes[0].set_ylabel(label);fig.suptitle('One update-policy change at a time · final update is the declared outcome')
        fig.tight_layout();name=dict(recall='recall',rank='true_feature_ranks',ratio='score_ratios')[kind]
        for ext in ('png','pdf'):fig.savefig(root/'figures'/f'{name}.{ext}',dpi=170)
        plt.close(fig)


def verify_completion(root,expected):
    p=verify(root,expected);c=base.read(root/'completion.json')
    if c['completed_jobs']!=4 or c['freeze_sha256']!=expected:raise ValueError('Incomplete completion')
    for name,digest in c['files'].items():
        if common.sha(root/name)!=digest:raise ValueError(f'Output changed: {name}')
    s=summary(root,p,'complete')
    if s!=base.read(root/'summary.json') or len(s['rows'])!=6 or len(s['paired_differences'])!=4:raise ValueError('Summary differs')
    if trajectories(root,p,s)!=base.read(root/'figures/trajectories.json'):raise ValueError('Trajectory report differs')
    return dict(status='verified',new_jobs=4,reused_jobs=2,rows=6,paired_differences=4,
                frozen_files=len(base.read(root/'freeze.json')['files']),parent_files=len(base.read(root/'parent_evidence.json')['files']),
                output_hashes=len(c['files']),freeze_sha256=expected)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run','worker','verify'))
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--parent',type=Path)
    parser.add_argument('--verification',type=Path);parser.add_argument('--freeze');parser.add_argument('--job');parser.add_argument('--deadline',type=float)
    args=parser.parse_args();root=args.root.resolve()
    if args.action=='prepare':print(json.dumps(prepare(root,args.parent.resolve(),args.verification)))
    elif args.action=='verify':print(json.dumps(verify_completion(root,args.freeze)))
    elif args.action=='run':base.run(root,args.freeze,entrypoint=Path(__file__).resolve(),verifier=verify,reporter=report,completion_verifier=verify_completion,job_validator=validate_job)
    else:
        p=verify(root,args.freeze);state=base.read(root/'run_status.json')
        if not Path(__file__).resolve().is_relative_to(root/'source_snapshot') or state['status']!='running' or state['current_job']!=args.job:
            raise RuntimeError('Active frozen controller required')
        job=next(j for j in p['jobs'] if j['job_id']==args.job)
        worker.run_job(root/'inputs'/job['input'],root/'jobs'/job['job_id'],job,args.deadline,Path(p['parent_root'])/'jobs'/job['parent_job_id'])


if __name__=='__main__':main()
