"""Paired raw versus local-square XOR512 comparison; two new fits only."""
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
from experiments.deep_regularization import xor_raw_worker as worker

STUDY_ID='xor_raw_20261118_v1'
PROTOCOL='docs/plans/PLAN_20261118_XOR_RAW_V1.md'
PARENT_FREEZE='b4210308d7a3c078c7f9302f774443ef8a8e158a620b1864419c3c3fccf71e5d'


def inventory(root):
    return {p.relative_to(root).as_posix():common.sha(p) for p in root.rglob('*') if p.is_file()}


def jobs_from_parent(jobs):
    controls=[j for j in jobs if j['arm']=='current_affine']
    return [dict(j,job_id=f'xor512_i{j["instance"]}_raw',arm='raw',input_mode='raw',
                 parent_job_id=j['job_id'],study_id=STUDY_ID,protocol_ref=PROTOCOL) for j in controls]


def accepted_parent(parent,job):
    wanted=dict(job_id=job['job_id'],freeze_sha256=PARENT_FREEZE,
                completion_sha256=common.sha(parent/'jobs'/job['job_id']/'completion.json'))
    if base.read(parent/'accepted'/f'{job["job_id"]}.json')!=wanted:raise ValueError('Parent acceptance differs')
    return parent_study.validate_job(parent,job)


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
    sources += [SOURCE_ROOT/PROTOCOL,SOURCE_ROOT/'pyproject.toml',SOURCE_ROOT/'tests/study/test_xor_raw.py']
    for path in sources:
        name=path.relative_to(SOURCE_ROOT).as_posix()
        expected=checked['test_hashes'] if name.startswith('tests/') else checked['source_hashes']
        if path.suffix=='.py' and expected.get(name)!=common.sha(path):raise ValueError(f'Unverified source: {name}')
        target=root/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    shutil.copytree(parent/'source_snapshot/vendor',root/'source_snapshot/vendor')
    write_json(root/'parent_evidence.json',dict(files=before,numerical_identity=identity,parent_freeze_sha256=PARENT_FREEZE))
    p=dict(study_id=STUDY_ID,jobs=jobs_from_parent(pp['jobs']),reused=controls,parent_root=str(parent),
           runtime=common.runtime_identity(),execution_target='local',budget_seconds=7200,training_deadline_seconds=6900,
           report_every=100,total_evaluations=4,reused_evaluations=2)
    write_json(root/'study.json',p)
    write_json(root/'freeze.json',dict(files=inventory(root)))
    freeze=common.sha(root/'freeze.json')
    write_json(root/'run_status.json',dict(status='prepared',completed_jobs=0,total_jobs=2,reused_jobs=2,freeze_sha256=freeze))
    report(root,p,'prepared')
    return dict(freeze_sha256=freeze,frozen_files=len(base.read(root/'freeze.json')['files']),new_jobs=2,reused_jobs=2)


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


def validate_job(root,job,*,replay=True):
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
    final=torch.load(d/'final.pt',map_location='cpu',weights_only=False)
    x,_,ids,support,scale=worker.preprocess(root/'inputs'/job['input'],'affine',False)
    if scale!=base.read(d/'worker_config.json')['preprocessing']:raise ValueError('Raw preprocessing differs')
    pairing=worker.check_initial(initial,torch.load(ref/'initial.pt',map_location='cpu',weights_only=False),x)
    if pairing!=base.read(d/'initial_pairing.json'):raise ValueError('Initial pairing differs')
    h=[json.loads(s) for s in (d/'history.jsonl').read_text().splitlines()]
    if len(h)!=job['epochs'] or h[-1]['global_step']!=job['updates'] or any(row['C']!=job['C'] or row['rho']!=job['rho'] for row in h):raise ValueError('History differs')
    if r['audit']['status']!='pass':raise ValueError('Missing worker audit')
    if replay and worker.audit_run(initial,final,h,cfg,{**job,'multiplier':0})!=r['audit']:raise ValueError('Numerical replay differs')
    scores=np.abs(h[-1]['g']);np.testing.assert_array_equal(scores,r['scores'])
    if r['original_feature_ids']!=ids.tolist() or r['evaluation']!=worker.evaluate(scores,ids,support,current=True):raise ValueError('Recall differs')
    return r


def summary(root,p,status):
    rows=[];parent=Path(p['parent_root'])
    for j in p['reused']:
        r=accepted_parent(parent,j)
        rows.append(dict(job_id=j['job_id'],arm='square',instance=j['instance'],origin='reused',**r['evaluation']))
    for j in p['jobs']:
        receipt=root/'accepted'/f'{j["job_id"]}.json'
        if not receipt.exists():continue
        if base.read(receipt)!=dict(job_id=j['job_id'],freeze_sha256=common.sha(root/'freeze.json'),completion_sha256=common.sha(root/'jobs'/j['job_id']/'completion.json')):raise ValueError('Acceptance differs')
        r=validate_job(root,j,replay=False)
        rows.append(dict(job_id=j['job_id'],arm='raw',instance=j['instance'],origin='new',**r['evaluation']))
    pairs=[]
    for i in (1,2):
        a=next((r for r in rows if (r['arm'],r['instance'])==('raw',i)),None)
        b=next(r for r in rows if (r['arm'],r['instance'])==('square',i))
        if a:pairs.append(dict(instance=i,delta=a['recall_at_k']-b['recall_at_k'],lower=a['recall_at_k_lower']-b['recall_at_k_upper'],upper=a['recall_at_k_upper']-b['recall_at_k_lower']))
    means=[dict(arm=a,mean_recall=float(np.mean([r['recall_at_k'] for r in rows if r['arm']==a])))
           for a in ('square','raw') if sum(r['arm']==a for r in rows)==2]
    return dict(status=status,rows=rows,paired_differences=pairs,means=means)


def trajectories(root,p,s):
    result=[]
    for row in s['rows']:
        origin=root if row['origin']=='new' else Path(p['parent_root'])
        d=origin/'jobs'/row['job_id']
        with np.load(root/'inputs'/f'xor512_i{row["instance"]}.npz',allow_pickle=False) as data:
            ids=data['original_feature_ids'];support=data['support']
        for line in (d/'history.jsonl').open(encoding='utf-8'):
            h=json.loads(line);scores=np.abs(h['g']);cutoff=np.sort(scores)[-2]
            e=worker.evaluate(scores,ids,support,current=True)
            signals=[]
            for feature in sorted(support):
                score=scores[np.flatnonzero(ids==feature)[0]]
                signals.append(dict(feature=int(feature),rank_lower=1+int(np.sum(scores>score)),rank_upper=int(np.sum(scores>=score)),
                                    score=float(score),score_over_second=float(score/cutoff) if cutoff>0 else None))
            result.append(dict(arm=row['arm'],instance=row['instance'],updates=h['global_step'],signals=signals,**e))
    return result


def report(root,p,status):
    s=summary(root,p,status);write_json(root/'summary.json',s)
    lines=['# XOR512: remove the square channels','',f'Status: **{status}**. {sum(r["origin"]=="new" for r in s["rows"])}/2 new raw fits; two reused square controls.','',
           'Primary outcome: final nonzero-only Recall@2 after 24,000 updates. Same two observed datasets, fit rows, initial linear weights, sampler seeds, 32–32 ReLU, C=.01, rho=1 and lr=.001. No support-based tuning or epoch selection.','',
           '| Arm | Instance 1 (tie bounds) | Instance 2 (tie bounds) | Mean |','|---|---:|---:|---:|']
    for arm in ('square','raw'):
        rr=[next((r for r in s['rows'] if (r['arm'],r['instance'])==(arm,i)),None) for i in (1,2)]
        vals=[f"{r['recall_at_k']:.0%} [{r['recall_at_k_lower']:.0%}, {r['recall_at_k_upper']:.0%}]" if r else 'pending' for r in rr]
        mean=f"{sum(r['recall_at_k'] for r in rr)/2:.0%}" if all(rr) else 'pending'
        lines.append(f'| {arm} | {vals[0]} | {vals[1]} | {mean} |')
    for r in s['paired_differences']:lines += ['',f"Instance {r['instance']}: raw minus square = {100*r['delta']:+.0f} pp; tie interval [{100*r['lower']:+.0f}, {100*r['upper']:+.0f}] pp."]
    lines += ['','Removing square channels changes representation, first-layer parameter count and gate geometry together. Equal updates/examples are not equal FLOPs. Initial shared parameters match exactly; predictions and gates match within declared float32 tolerances. Reused controls are not new independent evidence. Two previously observed instances cannot establish a general rule.',
              '','Rank and score trajectories below are diagnostics, never alternative success criteria or checkpoints chosen using true support. Rank 1 is best; rank intervals retain exact-score ties. No monotonic deterioration is assumed.']
    if status=='complete':
        t=trajectories(root,p,s);write_json(root/'figures/trajectories.json',t)
        plot(root,t,s)
        lines += ['','| Arm | Instance | True feature | Final rank interval | Score / 2nd-largest score |','|---|---:|---:|---:|---:|']
        for r in t:
            if r['updates']!=24000:continue
            for signal in r['signals']:
                ratio=signal['score_over_second']
                ratio_text=f'{ratio:.6g}' if ratio is not None else 'undefined (zero cutoff)'
                lines.append(f"| {r['arm']} | {r['instance']} | {signal['feature']} | {signal['rank_lower']}–{signal['rank_upper']} | {ratio_text} |")
        lines += ['','![Final recovery](figures/recall.png)','![True-feature ranks](figures/true_feature_ranks.png)',
                  '![True-feature scores relative to second-largest](figures/score_ratios.png)']
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return s


def plot(root,t,s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'square':'#c05c20','raw':'#1269aa'}
    for kind,label in (('rank','True-feature rank (1 = best)'),('ratio','True score / second-largest score')):
        fig,axes=plt.subplots(1,2,figsize=(13,4.5),sharey=True)
        for i,ax in enumerate(axes,1):
            for arm in ('square','raw'):
                rows=[r for r in t if (r['instance'],r['arm'])==(i,arm)]
                for j,style in enumerate(('-','--')):
                    field='rank_lower' if kind=='rank' else 'score_over_second'
                    x=[r['updates'] for r in rows];y=[r['signals'][j][field] for r in rows]
                    ax.plot(x,y,style,color=colors[arm],lw=1.1,label=f"{arm}: feature {rows[0]['signals'][j]['feature']}")
                    if kind=='rank':ax.fill_between(x,y,[r['signals'][j]['rank_upper'] for r in rows],color=colors[arm],alpha=.12)
            ax.set_title(f'XOR512 · instance {i}');ax.set_xlabel('Adam updates');ax.grid(alpha=.18)
            ax.set_yscale('log');ax.legend(fontsize=8)
            ax.axhline(2 if kind=='rank' else 1,color='black',lw=.8,alpha=.5)
        axes[0].set_ylabel(label)
        if kind=='rank':axes[0].set_ylim(550,.85)
        fig.suptitle('Raw input versus local square · same initial predictor and minibatches')
        fig.tight_layout();name='true_feature_ranks' if kind=='rank' else 'score_ratios'
        for ext in ('png','pdf'):fig.savefig(root/'figures'/f'{name}.{ext}',dpi=170)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for i,ax in enumerate(axes,1):
        for arm in ('square','raw'):
            rows=[r for r in t if (r['instance'],r['arm'])==(i,arm)]
            ax.plot([r['updates'] for r in rows],[100*r['recall_at_k'] for r in rows],label=arm,color=colors[arm],alpha=.8)
        ax.set_title(f'Instance {i}');ax.set_xlabel('Adam updates');ax.set_ylim(-5,105);ax.legend();ax.grid(alpha=.2)
    axes[0].set_ylabel('Recall@2 (%)');fig.suptitle('Recall@2 through training · final update is the declared outcome')
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(root/'figures'/f'recall.{ext}',dpi=170)
    plt.close(fig)


def verify_completion(root,expected):
    p=verify(root,expected);c=base.read(root/'completion.json')
    if c['completed_jobs']!=2 or c['freeze_sha256']!=expected:raise ValueError('Incomplete completion')
    for name,digest in c['files'].items():
        if common.sha(root/name)!=digest:raise ValueError(f'Output changed: {name}')
    s=summary(root,p,'complete')
    if s!=base.read(root/'summary.json') or len(s['rows'])!=4 or len(s['paired_differences'])!=2:raise ValueError('Summary differs')
    if trajectories(root,p,s)!=base.read(root/'figures/trajectories.json'):raise ValueError('Trajectory report differs')
    return dict(status='verified',new_jobs=2,reused_jobs=2,rows=4,paired_differences=2,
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
        if not Path(__file__).resolve().is_relative_to(root/'source_snapshot') or state['status']!='running' or state['current_job']!=args.job:raise RuntimeError('Active frozen controller required')
        job=next(j for j in p['jobs'] if j['job_id']==args.job)
        worker.run_job(root/'inputs'/job['input'],root/'jobs'/job['job_id'],job,args.deadline,Path(p['parent_root'])/'jobs'/job['parent_job_id'])


if __name__=='__main__':main()
