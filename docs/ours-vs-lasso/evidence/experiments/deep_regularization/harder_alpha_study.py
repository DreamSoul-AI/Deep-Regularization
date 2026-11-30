"""Frozen harder-task comparison of fixed C, alpha zero and three support targets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

SOURCE_ROOT=Path(__file__).resolve().parents[2]
for p in (SOURCE_ROOT,SOURCE_ROOT/'src',SOURCE_ROOT/'vendor'): sys.path.insert(0,str(p))
import numpy as np
from deep_regularization.runner import write_json
from experiments.deep_regularization import adaptive_study as base
from experiments.deep_regularization import study as common
from experiments.deep_regularization.round2_data import make_arrays,_seed_values
from experiments.deep_regularization.study_data import array_sha256,PROVENANCE

STUDY_ID='harder_alpha_20261109_v1'
PROTOCOL='docs/plans/PLAN_20261109_HARDER_ALPHA_V1.md'
CELLS=(('xor',512,2),('ring+xor',512,4),('ring+xor+sum',512,6),('ring+xor+sum',1024,6))
ARMS=(('fixed_C',0,.01),('alpha_zero',0,0.),('m_K',1,.01),('m_2K',2,.01),('m_4K',4,.01))
SEED_BASES=(2036110900,2136110900,2236110900,2436110900)


def generate(task,seed,n,p):
    """GPL-2.0-or-later equations from Antoine Passemiers2022, hash in PROVENANCE.

    Uses an isolated RandomState with exactly the original raw/noise draw order.
    Mixed thresholds intentionally differ from standalone Ring/XOR.
    """
    rng=np.random.RandomState(seed)
    x=rng.rand(n,p)
    if task=='xor': return x,(((x[:,0]-.5)*(.5-x[:,1]))>=0).astype(np.int64)
    if task not in ('ring+xor','ring+xor+sum'): raise ValueError('Unsupported task')
    ring_cut,xor_cut=(.0704,.0337) if task=='ring+xor' else (.0479,.0598)
    a=np.abs(np.sqrt((x[:,0]-.5)**2+(x[:,1]-.5)**2)-.35)<=ring_cut
    b=(x[:,2]-.5)*(.5-x[:,3])>=xor_cut
    y=a|b
    if task=='ring+xor+sum': y |= x[:,4]+x[:,5]+rng.normal(0,.2,size=n)>=1.4074
    return x,y.astype(np.int64)


def jobs_from_records(records):
    jobs=[]
    for r in records:
        stem=f"{r['task']}_p{r['p']}_i{r['instance']}"
        for arm,m,c in ARMS:
            jobs.append(dict(job_id=f'{stem}_{arm}',baseline_job_id=f'{stem}_fixed_C',
                task=r['task'],p=r['p'],k=r['k'],instance=r['instance'],arm=arm,multiplier=m,
                input=r['input'],input_sha256=r['input_sha256'],C=c,rho=1.,lr=.001,
                seed=r['init_seed'],device='cuda:0',epochs=120,batch_size=64,hidden_dims=[32,32],
                checkpoint_every=120,n_train=800,study_id=STUDY_ID,protocol_ref=PROTOCOL))
    return jobs


def prepare(root,verification):
    evidence,proofs=common.validate_verification(verification,'local')
    if root.exists(): raise FileExistsError('Never overwrite or repeat preparation')
    reference=SOURCE_ROOT/PROVENANCE['source']
    if common.sha(reference)!=PROVENANCE['sha256']: raise ValueError('Generator reference changed')
    prior_paths=sorted((SOURCE_ROOT/'results/studies').glob('*/inputs/manifest.json'))
    priors=[base.read(p) for p in prior_paths]
    previous_seeds=set().union(*(set(_seed_values(p)) for p in priors))
    previous_raw={d['raw_sha256'] for p in priors for d in p.get('datasets',[]) if 'raw_sha256' in d}
    proposed=[b+ci*1000+i*10 for b in SEED_BASES for ci in range(len(CELLS)) for i in (1,2)]
    if len(set(proposed))!=len(proposed) or previous_seeds.intersection(proposed):
        raise ValueError('Seed namespace collision before input preparation')
    root.mkdir(parents=True)
    for folder in ('inputs','jobs','accepted','logs','source_snapshot','preflight','figures','prior_inputs','reference'):
        (root/folder).mkdir()
    for p in (Path(verification),*proofs.values()): shutil.copy2(p,root/'preflight'/p.name)
    shutil.copy2(reference,root/'reference/generator.py')
    for i,p in enumerate(prior_paths): shutil.copy2(p,root/'prior_inputs'/f'{i}_{p.parents[1].name}.json')
    for name in ('screen.py','screen.json'):
        shutil.copy2(SOURCE_ROOT/'results/analyses/harder_alpha_screen_20261109_v1'/name,root/'reference'/name)
    records=[]; new_seeds=set()
    for instance in (1,2):
        for ci,(task,p,k) in enumerate(CELLS):
            offset=ci*1000+instance*10
            seeds=dict(zip(('data_seed','init_seed','permutation_seed','split_seed'),
                (b+offset for b in SEED_BASES)))
            if previous_seeds.intersection(seeds.values()) or new_seeds.intersection(seeds.values()):
                raise ValueError('Seed namespace collision')
            new_seeds.update(seeds.values())
            raw,y=generate(task,seeds['data_seed'],1000,p)
            rh=array_sha256(raw)
            if rh in previous_raw: raise ValueError('Duplicate raw dataset')
            previous_raw.add(rh)
            arrays=make_arrays(raw,y,stage='grid',split_seed=seeds['split_seed'],permutation_seed=seeds['permutation_seed'])
            arrays['support']=np.arange(k,dtype=np.int64)
            name=f'{task}_p{p}_i{instance}.npz'; np.savez_compressed(root/'inputs'/name,**arrays)
            records.append(dict(task=task,p=p,k=k,instance=instance,**seeds,input=name,
                input_sha256=common.sha(root/'inputs'/name),raw_sha256=rh,
                array_sha256={key:array_sha256(value) for key,value in arrays.items()}))
    write_json(root/'inputs/manifest.json',dict(study_id=STUDY_ID,datasets=records,generator_provenance=PROVENANCE))
    jobs=jobs_from_records(records)
    sources=list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))
    sources+=list((SOURCE_ROOT/'experiments/deep_regularization').glob('*.py'))
    sources += [SOURCE_ROOT/PROTOCOL,SOURCE_ROOT/'pyproject.toml',SOURCE_ROOT/'tests/study/test_harder_alpha.py',
                SOURCE_ROOT/'tests/study/test_adaptive_alpha.py']
    for p in sources:
        dest=root/'source_snapshot'/p.relative_to(SOURCE_ROOT); dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    protocol=dict(study_id=STUDY_ID,execution_target='local',jobs=jobs,cells=CELLS,runtime=common.runtime_identity(),
        budget_seconds=7200,training_deadline_seconds=6900,reserve_seconds=300,report_every=5,
        policy='One launch; first failure stops; no retry/resume/extension; no post-outcome changes',
        metric='Final Recall@K only; two fresh independent instances per cell; shared initialization and minibatch order')
    write_json(root/'study.json',protocol)
    write_json(root/'freeze.json',dict(study_id=STUDY_ID,files={p.relative_to(root).as_posix():common.sha(p) for p in root.rglob('*') if p.is_file()}))
    digest=common.sha(root/'freeze.json')
    write_json(root/'run_status.json',dict(status='prepared',completed_jobs=0,total_jobs=len(jobs),freeze_sha256=digest))
    (root/'SUMMARY.md').write_text('# Harder adaptive-alpha comparison\n\nPrepared; no results accepted yet.\n')
    return digest


def verify(root,expected):
    if common.sha(root/'freeze.json')!=expected: raise ValueError('Freeze mismatch')
    for name,digest in base.read(root/'freeze.json')['files'].items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or common.sha(p)!=digest: raise ValueError(f'Frozen file differs: {name}')
    protocol=base.read(root/'study.json');records=base.read(root/'inputs/manifest.json')['datasets']
    if len(records)!=8 or {(r['task'],r['p'],r['k'],r['instance']) for r in records}!={(t,p,k,i) for t,p,k in CELLS for i in (1,2)}:
        raise ValueError('Incomplete or duplicate dataset design')
    if protocol['study_id']!=STUDY_ID or protocol['jobs']!=jobs_from_records(records) or len(protocol['jobs'])!=40:
        raise ValueError('Job design differs')
    return protocol


def summarize_rows(root,protocol):
    rows=[]
    for job in protocol['jobs']:
        if not (root/'accepted'/f"{job['job_id']}.json").exists(): continue
        result=base.validate_job(root,job);e=result['evaluation']
        history=[json.loads(line) for line in (root/'jobs'/job['job_id']/'history.jsonl').read_text().splitlines()]
        core=[[h[key] for key in ('g','z','u')] for h in history]
        trajectory=hashlib.sha256(json.dumps(core,separators=(',',':')).encode()).hexdigest()
        row={key:job[key] for key in ('job_id','task','p','k','instance','arm')}
        row.update(recall_at_k=e['recall_at_k'],lower=e['recall_at_k_lower'],upper=e['recall_at_k_upper'],
                   ambiguous=e['boundary_crossed_by_tie'],trajectory_sha256=trajectory)
        if job['multiplier']:
            selections=[h['alpha_selection'] for h in history]
            row['intervention']=dict(target=job['k']*job['multiplier'],epochs=len(history),
                exact_target_epochs=sum(s['achieved_support']==s['support_target'] for s in selections),
                zero_alpha_epochs=sum(s['alpha']==0 for s in selections),
                final_support=selections[-1]['achieved_support'])
        rows.append(row)
    contrasts=[]
    for r in rows:
        for control in ('fixed_C','alpha_zero'):
            if r['arm']==control: continue
            b=next((b for b in rows if (b['task'],b['p'],b['instance'],b['arm'])==(r['task'],r['p'],r['instance'],control)),None)
            if b:
                contrasts.append(dict(task=r['task'],p=r['p'],instance=r['instance'],arm=r['arm'],control=control,
                    difference=r['recall_at_k']-b['recall_at_k'],lower=r['lower']-b['upper'],upper=r['upper']-b['lower'],
                    identical_trajectory=r['trajectory_sha256']==b['trajectory_sha256']))
    return rows,contrasts


def cell_means(rows):
    means=[]
    for task,p,k in CELLS:
        for arm,_,_ in ARMS:
            cell=[r for r in rows if (r['task'],r['p'],r['arm'])==(task,p,arm)]
            if len(cell)==2:
                means.append(dict(task=task,p=p,k=k,arm=arm,instances=[r['recall_at_k'] for r in cell],
                    mean_recall=sum(r['recall_at_k'] for r in cell)/2))
    return means


def report(root,protocol,status):
    rows,contrasts=summarize_rows(root,protocol)
    means=cell_means(rows)
    result=dict(status=status,rows=rows,paired_differences=contrasts,means=means)
    write_json(root/'summary.json',result)
    lines=['# Harder-task adaptive alpha comparison','',f'Status: **{status}**; accepted {len(rows)}/40 fits.','',
        'Fixed rho=1, learning rate=0.001,120epochs. Controls: fixed C=0.01 and explicit alpha=0 with the same neural consensus term. Adaptive targets m=K,2K,4K.','',
        'Two fresh independent datasets per task/dimension, one split and initialization each. All five arms are paired within each dataset. Only final Recall@K defines success.','',
        '| Task | p | K | Instance | Fixed C | alpha=0 | m=K | m=2K | m=4K |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for task,p,k in CELLS:
        for i in (1,2):
            values=[next((r for r in rows if (r['task'],r['p'],r['instance'],r['arm'])==(task,p,i,arm)),None) for arm,_,_ in ARMS]
            cells=[f"{r['recall_at_k']:.1%}"+(f" [{r['lower']:.1%},{r['upper']:.1%}]" if r['ambiguous'] else '') if r else 'pending' for r in values]
            lines.append(f'| {task} | {p} | {k} | {i} | '+' | '.join(cells)+' |')
    lines += ['', 'Exact target attainment and trajectory equality below are intervention-validity diagnostics, not research objectives. Do not infer that a skipped target was attained merely because Recall@K is high.','',
        '| Job | Exact-target epochs /120 | alpha-zero epochs /120 | Final auxiliary support |','|---|---:|---:|---:|']
    for r in rows:
        if 'intervention' in r:
            d=r['intervention'];lines.append(f"| {r['job_id']} | {d['exact_target_epochs']} | {d['zero_alpha_epochs']} | {d['final_support']} |")
    lines += ['', 'Per-cell means and paired differences against both controls are in summary.json. Incomplete pairs and ambiguous ties do not establish superiority. A two-instance result is limited replication; no default promotion or global best-alpha claim.','']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for task,p,k in CELLS:
        fig,ax=plt.subplots(figsize=(7.2,4.2))
        for i,marker in ((1,'o'),(2,'s')):
            vals=[next((r for r in rows if (r['task'],r['p'],r['instance'],r['arm'])==(task,p,i,arm)),None) for arm,_,_ in ARMS]
            if not any(r is not None for r in vals): continue
            y=np.array([r['recall_at_k'] if r else np.nan for r in vals]);lower=np.array([r['lower'] if r else np.nan for r in vals]);upper=np.array([r['upper'] if r else np.nan for r in vals])
            ax.errorbar(np.arange(5)+(i-1.5)*.025,y,yerr=[y-lower,upper-y],marker=marker,capsize=3,label=f'Fresh instance {i}',alpha=.85)
        ax.set(xticks=range(5),xticklabels=['Fixed C','alpha=0','m=K','m=2K','m=4K'],ylim=(-.05,1.05),ylabel=f'Recall@{k}',title=f'{task}, p={p}')
        if ax.get_legend_handles_labels()[0]: ax.legend()
        ax.grid(axis='y',alpha=.25);fig.tight_layout()
        name=f'{task}_p{p}_recall.png';fig.savefig(root/'figures'/name,dpi=160);plt.close(fig)
        lines += [f'![{task} p{p} Recall@{k}](figures/{name})','']
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result


def verify_completion(root,expected):
    p=verify(root,expected);complete=base.read(root/'completion.json')
    if complete['freeze_sha256']!=expected or complete['completed_jobs']!=40: raise ValueError('Incomplete completion')
    for name,digest in complete['files'].items():
        if common.sha(root/name)!=digest: raise ValueError(f'Changed output: {name}')
    summary=base.read(root/'summary.json');rows,contrasts=summarize_rows(root,p)
    if (len(rows)!=40 or summary['rows']!=rows or summary['paired_differences']!=contrasts
            or summary['means']!=cell_means(rows) or summary['status']!='complete'):
        raise ValueError('Rows, paired contrasts, means or status differ')
    if {r['job_id'] for r in rows}!={j['job_id'] for j in p['jobs']}: raise ValueError('Job coverage differs')
    for job in p['jobs']:
        if base.read(root/'accepted'/f"{job['job_id']}.json") != dict(job_id=job['job_id'],freeze_sha256=expected,
            completion_sha256=common.sha(root/'jobs'/job['job_id']/'completion.json')):
            raise ValueError('Accepted identity differs')
    return dict(status='verified',completed_jobs=40,freeze_sha256=expected)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run','worker','verify'))
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--verification',type=Path)
    parser.add_argument('--freeze');parser.add_argument('--job');parser.add_argument('--deadline',type=float)
    args=parser.parse_args();root=args.root.resolve()
    if args.action=='prepare': print(prepare(root,args.verification))
    elif args.action=='verify': print(json.dumps(verify_completion(root,args.freeze)))
    elif args.action=='run': base.run(root,args.freeze,entrypoint=__file__,verifier=verify,reporter=report,completion_verifier=verify_completion)
    else:
        p=verify(root,args.freeze);state=base.read(root/'run_status.json')
        if not Path(__file__).resolve().is_relative_to(root/'source_snapshot') or state['status']!='running' or state['current_job']!=args.job:
            raise RuntimeError('Worker requires matching active frozen controller')
        job=next(j for j in p['jobs'] if j['job_id']==args.job)
        from experiments.deep_regularization.adaptive_worker import run_job
        run_job(root/'inputs'/job['input'],root/'jobs'/job['job_id'],job,args.deadline)


if __name__=='__main__':main()
