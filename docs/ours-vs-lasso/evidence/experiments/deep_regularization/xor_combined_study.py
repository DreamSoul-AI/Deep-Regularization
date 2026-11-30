"""Complete the optimizer-by-feedback factorial without changing the worker."""
import argparse
import json
from pathlib import Path
import shutil
import sys

SOURCE_ROOT=Path(__file__).resolve().parents[2]
for path in (SOURCE_ROOT,SOURCE_ROOT/'src',SOURCE_ROOT/'vendor'):sys.path.insert(0,str(path))
import numpy as np
from deep_regularization.runner import write_json
from experiments.deep_regularization import xor_update_study as parent_study
from experiments.deep_regularization.xor_update_study import base, common, worker, inventory, validate_job

STUDY_ID='xor_combined_20261120_v1'
PROTOCOL='docs/plans/PLAN_20261120_XOR_COMBINED_V1.md'
PARENT_FREEZE='308500c5a244efbd6f51eee53ec78dc4f3d63070118e13575132f809332b7d6a'
ARMS=('baseline','optimizer','feedback','combined')
CONTRASTS=(('optimizer','baseline'),('feedback','baseline'),('combined','baseline'),
           ('combined','optimizer'),('combined','feedback'))


def jobs_from_parent(jobs):
    return [dict(j,arm='combined',job_id=f'xor512_i{j["instance"]}_combined',parent_job_id=j['job_id'],
                 switch_epoch=30,study_id=STUDY_ID,protocol_ref=PROTOCOL)
            for j in jobs if j['arm']=='feedback']


def prepare(root,parent,verification):
    if root.exists() or root.is_relative_to(parent):raise FileExistsError('Separate new study required')
    checked,proofs=common.validate_verification(verification,'local')
    parent_study.verify_completion(parent,PARENT_FREEZE)
    pp=base.read(parent/'study.json')
    if base.read(parent/'run_status.json')['status']!='complete':raise ValueError('Parent not complete')
    jobs=jobs_from_parent(pp['jobs'])
    if len(jobs)!=2 or {j['instance'] for j in jobs}!={1,2}:raise ValueError('Wrong paired design')
    before=inventory(parent)
    numerical=list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))
    numerical += [SOURCE_ROOT/'experiments/deep_regularization'/name for name in
                  ('current_method.py','adaptive_worker.py','xor_components_worker.py','lassonet_reference.py',
                   'xor_update_worker.py','xor_update_study.py')]
    identity={p.relative_to(SOURCE_ROOT).as_posix():common.sha(p) for p in numerical}
    for name,digest in identity.items():
        if common.sha(parent/'source_snapshot'/name)!=digest:raise ValueError(f'Preserved source changed: {name}')
    root.mkdir(parents=True)
    for folder in ('source_snapshot','jobs','accepted','logs','figures','preflight'):(root/folder).mkdir()
    shutil.copytree(parent/'inputs',root/'inputs')
    for path in (Path(verification),*proofs.values()):shutil.copy2(path,root/'preflight'/path.name)
    sources=list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))+list((SOURCE_ROOT/'experiments/deep_regularization').glob('*.py'))
    sources += [SOURCE_ROOT/PROTOCOL,SOURCE_ROOT/'pyproject.toml',SOURCE_ROOT/'tests/study/test_xor_combined.py']
    for path in sources:
        name=path.relative_to(SOURCE_ROOT).as_posix()
        expected=checked['test_hashes'] if name.startswith('tests/') else checked['source_hashes']
        if path.suffix=='.py' and expected.get(name)!=common.sha(path):raise ValueError(f'Unverified source: {name}')
        target=root/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    shutil.copytree(parent/'source_snapshot/vendor',root/'source_snapshot/vendor')
    if inventory(parent)!=before:raise ValueError('Parent changed during preparation')
    write_json(root/'parent_evidence.json',dict(files=before,numerical_identity=identity,parent_freeze_sha256=PARENT_FREEZE))
    p=dict(study_id=STUDY_ID,jobs=jobs,parent_root=str(parent),runtime=common.runtime_identity(),execution_target='local',
           budget_seconds=7200,training_deadline_seconds=6900,report_every=100,total_evaluations=8,reused_evaluations=6,
           readout='final_nonzero_abs_effective_gate',objective='Recall@2 only',
           numerical_audit='Every online certificate/recurrence; 129 fixed independent solver replays per fit')
    write_json(root/'study.json',p);write_json(root/'freeze.json',dict(files=inventory(root)))
    freeze=common.sha(root/'freeze.json')
    write_json(root/'run_status.json',dict(status='prepared',completed_jobs=0,total_jobs=2,reused_jobs=6,freeze_sha256=freeze))
    report(root,p,'prepared')
    return dict(freeze_sha256=freeze,frozen_files=len(base.read(root/'freeze.json')['files']),new_jobs=2,reused_jobs=6,
                parent_files=len(before),numerical_sources=len(identity))


def verify(root,expected):
    if common.sha(root/'freeze.json')!=expected:raise ValueError('Freeze differs')
    for name,digest in base.read(root/'freeze.json')['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or common.sha(path)!=digest:raise ValueError(f'Frozen file differs: {name}')
    p=base.read(root/'study.json');parent=Path(p['parent_root']);proof=base.read(root/'parent_evidence.json')
    if common.sha(parent/'freeze.json')!=PARENT_FREEZE or inventory(parent)!=proof['files']:raise ValueError('Parent changed')
    # Includes the preserved component-study grandparent, its 304 files and inputs.
    pp=parent_study.verify(parent,PARENT_FREEZE)
    if (p['study_id']!=STUDY_ID or p['jobs']!=jobs_from_parent(pp['jobs']) or p['reused_evaluations']!=6
        or p['total_evaluations']!=8 or p['budget_seconds']!=7200 or p['training_deadline_seconds']!=6900
        or p['readout']!='final_nonzero_abs_effective_gate' or p['objective']!='Recall@2 only'):
        raise ValueError('Design differs')
    for name,digest in proof['numerical_identity'].items():
        if common.sha(root/'source_snapshot'/name)!=digest:raise ValueError('Numerical source differs')
    for path in (parent/'inputs').iterdir():
        if common.sha(root/'inputs'/path.name)!=common.sha(path):raise ValueError('Input differs')
    return p


def comparisons(rows):
    paired=[];interactions=[]
    for instance in (1,2):
        rr={r['arm']:r for r in rows if r['instance']==instance}
        for a,b in CONTRASTS:
            if a in rr and b in rr:
                x,y=rr[a],rr[b]
                paired.append(dict(contrast=f'{a}_minus_{b}',instance=instance,delta=x['recall_at_k']-y['recall_at_k'],
                                   lower=x['recall_at_k_lower']-y['recall_at_k_upper'],upper=x['recall_at_k_upper']-y['recall_at_k_lower']))
        if set(rr)==set(ARMS):
            a,b,c,d=(rr[arm] for arm in ARMS)
            interactions.append(dict(instance=instance,delta=d['recall_at_k']-b['recall_at_k']-c['recall_at_k']+a['recall_at_k'],
                lower=d['recall_at_k_lower']-b['recall_at_k_upper']-c['recall_at_k_upper']+a['recall_at_k_lower'],
                upper=d['recall_at_k_upper']-b['recall_at_k_lower']-c['recall_at_k_lower']+a['recall_at_k_upper']))
    return paired,interactions


def summary(root,p,status):
    parent=Path(p['parent_root']);pp=base.read(parent/'study.json')
    saved=parent_study.summary(parent,pp,'complete')
    if saved!=base.read(parent/'summary.json'):raise ValueError('Parent summary differs')
    rows=[dict(row,origin='reused') for row in saved['rows']]
    for job in p['jobs']:
        receipt=root/'accepted'/f'{job["job_id"]}.json'
        if not receipt.exists():continue
        if base.read(receipt)!=dict(job_id=job['job_id'],freeze_sha256=common.sha(root/'freeze.json'),completion_sha256=common.sha(root/'jobs'/job['job_id']/'completion.json')):
            raise ValueError('Acceptance differs')
        r=validate_job(root,job)
        rows.append(dict(job_id=job['job_id'],arm='combined',instance=job['instance'],origin='new',**r['evaluation']))
    paired,interactions=comparisons(rows)
    means=[dict(arm=a,mean_recall=float(np.mean([r['recall_at_k'] for r in rows if r['arm']==a])))
           for a in ARMS if sum(r['arm']==a for r in rows)==2]
    combined=[r for r in rows if r['arm']=='combined']
    return dict(status=status,rows=rows,paired_differences=paired,interactions=interactions,means=means,
                candidate_passes_observed_pair=len(combined)==2 and all(r['recall_at_k_lower']==1 for r in combined),
                fresh_confirmation=False)


def trajectories(root,p,s):
    saved=base.read(Path(p['parent_root'])/'figures/trajectories.json')
    new=parent_study.trajectories(root,p,dict(rows=[r for r in s['rows'] if r['origin']=='new']))
    return saved+new


def report(root,p,status):
    s=summary(root,p,status);write_json(root/'summary.json',s)
    lines=['# XOR512: optimizer and feedback combined','',f'Status: **{status}**. {sum(r["origin"]=="new" for r in s["rows"])}/2 new fits; six preserved controls.','',
           'Primary outcome: final nonzero-only |g| Recall@2 after24,000 neural updates. Same two observed XOR512 datasets,720 fit rows,batch72,affine/local-square32–32 ReLU,C=.01,rho=1,lr=.001,initial weights and actual minibatches. Signed RatioNorm remains unchanged; no standalone L1,skip,hierarchy,penalty ramp or support-selected checkpoint.',
           '','The combined arm uses Adam for300 updates then SGD momentum.9, with the RatioNorm prox and dual after every minibatch from the first update. Weights/z/u remain continuous; fresh SGD momentum starts only at the declared transition. Its first300 updates must match the saved feedback-only control exactly. Both new fits start from the original initial state, not a trained parent checkpoint.',
           '','| Arm | Instance1 Recall@2 [tie bounds] | Instance2 | Mean |','|---|---:|---:|---:|']
    for arm in ARMS:
        rr=[next((r for r in s['rows'] if (r['arm'],r['instance'])==(arm,i)),None) for i in (1,2)]
        vals=[f"{r['recall_at_k']:.0%} [{r['recall_at_k_lower']:.0%},{r['recall_at_k_upper']:.0%}]" if r else 'pending' for r in rr]
        mean=f"{sum(r['recall_at_k'] for r in rr)/2:.0%}" if all(rr) else 'pending'
        lines.append(f'| {arm} | {vals[0]} | {vals[1]} | {mean} |')
    lines += ['','| Paired contrast | Instance | Change (pp) | Tie interval (pp) |','|---|---:|---:|---:|']
    for r in s['paired_differences']:
        lines.append(f"| {r['contrast']} | {r['instance']} | {100*r['delta']:+.0f} | [{100*r['lower']:+.0f},{100*r['upper']:+.0f}] |")
    lines += ['','Interaction = combined − optimizer − feedback + baseline.']
    for r in s['interactions']:lines.append(f"Instance{r['instance']}: {100*r['delta']:+.0f}pp [{100*r['lower']:+.0f},{100*r['upper']:+.0f}].")
    lines += ['','Unambiguous100% on both observed datasets: '+('yes; fresh confirmation still required.' if s['candidate_passes_observed_pair'] else 'not established.'),
              '','Every feedback state, online canonical certificate and dual recurrence is retained/checked. Independent solver replay uses129 predetermined evenly spaced updates per fit, including endpoints; this is sampled independent replay, not a second complete solve of all24,000 proximal calls. The numerical worker/package are byte-identical to the previous round.',
              '','The saved controlled LassoNet reference scored100% on both datasets at24,000 updates. It remains a whole-pipeline reference with a different architecture, objective and first-removal readout. Equal updates/examples do not equal FLOPs or wall time. More frequent ADMM feedback is not LassoNet’s joint proximal operation.',
              '','Six reused fits and these two new fits share only two independent, previously observed datasets. This completes the tested2×2 factorial; it does not prove a universal interaction law or identify a unique cause of the LassoNet gap. All-zero scores select no features; positive-score tie bounds remain explicit. No default promotion, further fit or retry follows automatically.']
    if status=='complete':
        t=trajectories(root,p,s);write_json(root/'figures/trajectories.json',t);plot(root,t)
        lines += ['','| Arm | Instance | Saved epochs with Recall@2>0 | Final true-feature ranks |','|---|---:|---:|---|']
        for arm in ARMS:
            for i in (1,2):
                rr=[r for r in t if r['arm']==arm and r['instance']==i]
                ranks=', '.join(f"{q['rank_lower']}–{q['rank_upper']}" for q in rr[-1]['signals'])
                lines.append(f"| {arm} | {i} | {sum(r['recall_at_k']>0 for r in rr)} | {ranks} |")
        lines += ['','Rank trajectories are diagnostics, not substitute success criteria or a basis for choosing checkpoints.',
                  '','![Recall@2](figures/recall.png)','![True-feature ranks](figures/true_feature_ranks.png)','![Cutoff-relative scores](figures/score_ratios.png)']
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');return s


def plot(root,t):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=dict(baseline='#a95a28',optimizer='#196fa3',feedback='#258252',combined='#8e43ad')
    for kind,label in (('recall','Recall@2 (%)'),('rank','True-feature rank (1 = best)'),('ratio','True score / second-largest score')):
        fig,axes=plt.subplots(1,2,figsize=(13,5.1),sharey=True)
        for i,ax in enumerate(axes,1):
            for arm in ARMS:
                rows=[r for r in t if (r['instance'],r['arm'])==(i,arm)];x=[r['updates'] for r in rows]
                if kind=='recall':ax.plot(x,[100*r['recall_at_k'] for r in rows],color=colors[arm],label=arm,alpha=.8)
                else:
                    for j,style in enumerate(('-','--')):
                        field='rank_lower' if kind=='rank' else 'score_over_second';y=[r['signals'][j][field] for r in rows]
                        ax.plot(x,y,style,color=colors[arm],lw=1,label=f'{arm}: feature {rows[0]["signals"][j]["feature"]}')
                        if kind=='rank':ax.fill_between(x,y,[r['signals'][j]['rank_upper'] for r in rows],color=colors[arm],alpha=.1)
            ax.set_title(f'XOR512 · instance{i}');ax.set_xlabel('Neural updates');ax.grid(alpha=.18);ax.legend(fontsize=7,ncol=2)
            ax.axvline(300,color='gray',ls=':',lw=.7)
            if kind=='recall':ax.set_ylim(-5,105)
            else:
                ax.set_yscale('log');ax.axhline(2 if kind=='rank' else 1,color='black',lw=.8,alpha=.5)
                if kind=='rank':ax.set_ylim(550,.85)
        axes[0].set_ylabel(label);fig.suptitle('Optimizer × feedback · same RatioNorm, model and final readout')
        fig.tight_layout();name=dict(recall='recall',rank='true_feature_ranks',ratio='score_ratios')[kind]
        for ext in ('png','pdf'):fig.savefig(root/'figures'/f'{name}.{ext}',dpi=170)
        plt.close(fig)


def verify_completion(root,expected):
    p=verify(root,expected);c=base.read(root/'completion.json')
    if c['completed_jobs']!=2 or c['freeze_sha256']!=expected:raise ValueError('Incomplete completion')
    for name,digest in c['files'].items():
        if common.sha(root/name)!=digest:raise ValueError(f'Output changed: {name}')
    s=summary(root,p,'complete')
    if s!=base.read(root/'summary.json') or len(s['rows'])!=8 or len(s['paired_differences'])!=10 or len(s['interactions'])!=2:
        raise ValueError('Summary differs')
    t=trajectories(root,p,s)
    if t!=base.read(root/'figures/trajectories.json') or len(t)!=19200:raise ValueError('Trajectory report differs')
    return dict(status='verified',new_jobs=2,reused_jobs=6,rows=8,paired_differences=10,interactions=2,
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
