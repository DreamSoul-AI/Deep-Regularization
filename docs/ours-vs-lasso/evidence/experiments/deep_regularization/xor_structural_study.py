"""Predeclared reciprocal structural tests and cumulative prefixes; new fits only."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

SOURCE_ROOT=Path(__file__).resolve().parents[2]
for path in (SOURCE_ROOT,SOURCE_ROOT/'src',SOURCE_ROOT/'vendor'):
    sys.path.insert(0,str(path))
import numpy as np
import torch
from deep_regularization.runner import write_json
from experiments.deep_regularization import adaptive_study as base, study as common
from experiments.deep_regularization import xor_structural_worker as worker

STUDY_ID='xor_structural_20261123_v1'
PROTOCOL='docs/plans/PLAN_20261123_XOR_STRUCTURAL_PROGRESSIVE_V1.md'
INPUT_HASHES=('174ed6fd469b8c0b4e003d55b883990ea1dacb87148e3855731b6a795642d84e',
              'acb249f8b3e7a15e5dcc350c502d3bd50be546aece8ca5662cbee0ada7b489fa')
CHANGES={
 'L_native':{},'O_native':{},
 'L_square':dict(square=True),'O_raw':dict(square=False),
 'L_no_skip':dict(skip=False),'O_skip':dict(skip=True),
 'L_no_hierarchy':dict(hierarchy=False),
 'O_independent':dict(coordinates='independent'),
 'O_hierarchy':dict(coordinates='independent',hierarchy=True),
 'L_fixed':dict(schedule='fixed'),'O_path':dict(schedule='path'),
 'L_split_l1':dict(delivery='scalar_split'),
 'O_matrix':dict(coordinates='direct',delivery='matrix_split',interval=1),
 'O_direct':dict(coordinates='direct',delivery='direct',interval=1),
 'L_split_ratio':dict(delivery='scalar_split',penalty='ratio'),
 'O_l1_control':dict(penalty='l1'),
 'L_one_logit':dict(outputs=1),'O_two_logits':dict(outputs=2),
 'L_square_no_skip':dict(square=True,skip=False),
 'L_square_no_skip_no_hierarchy':dict(square=True,skip=False,hierarchy=False),
 'L_square_no_skip_no_hierarchy_fixed':dict(square=True,skip=False,hierarchy=False,schedule='fixed'),
 'O_raw_skip':dict(square=False,skip=True),
 'O_raw_skip_independent':dict(square=False,skip=True,coordinates='independent'),
 'O_raw_skip_hierarchy':dict(square=False,skip=True,coordinates='independent',hierarchy=True),
 'O_raw_skip_hierarchy_path':dict(square=False,skip=True,coordinates='independent',hierarchy=True,schedule='path'),
}
ARMS=tuple(CHANGES)
CHAINS=(('L_native','L_square','L_square_no_skip','L_square_no_skip_no_hierarchy','L_square_no_skip_no_hierarchy_fixed'),
        ('O_native','O_raw','O_raw_skip','O_raw_skip_hierarchy','O_raw_skip_hierarchy_path'))
CONTRASTS=tuple((arm,arm[0]+'_native','vs_native') for arm in ARMS if not arm.endswith('_native'))+(
 ('O_hierarchy','O_independent','coupling_within_bridge'),
 ('O_direct','O_matrix','delivery_within_direct_coordinates'),
 ('L_split_ratio','L_split_l1','penalty_within_split_bridge'),
 ('O_raw_skip_hierarchy','O_raw_skip_independent','progressive_coupling_within_bridge'),
)+tuple((chain[i],chain[i-1],'progressive_step') for chain in CHAINS for i in range(2,len(chain)))
INTERACTIONS=(('L_square_no_skip','L_square','L_no_skip','L_native','square_by_skip_removal'),
              ('O_raw_skip','O_raw','O_skip','O_native','raw_by_skip_addition'))

def records():
    return [dict(instance=i,input=f'xor512_i{i}.npz',input_sha256=INPUT_HASHES[i-1],
                 init_seed=12360001+i*10000,sampler_seed=32360001+i*10000) for i in (1,2)]

def jobs_from_records(items):
    jobs=[]
    for n,arm in enumerate(ARMS):
        for item in items:
            ours=arm.startswith('O_')
            job=dict(job_id=f'xor512_i{item["instance"]}_{arm}',arm=arm,stage=1 if n<18 else 2,
                instance=item['instance'],method='current' if ours else 'lassonet',
                seed=item['init_seed'],sampler_seed=item['sampler_seed'],input=item['input'],
                input_sha256=item['input_sha256'],origin='new',p=512,k=2,n_train=720,
                epochs=2400,batch_size=72,batch_count=10,updates=24000,hidden_dims=[32,32],
                study_id=STUDY_ID,protocol_ref=PROTOCOL,device='cuda:0' if ours else 'cpu',
                C=.01,rho=1.,lr=.001,scaling='affine' if ours else 'zscore',square=ours,
                skip=not ours,hierarchy=not ours,coordinates='factorized' if ours else 'skip_group',
                outputs=1 if ours else 2,delivery='scalar_split' if ours else 'joint',
                interval=10 if ours else 1,optimizer='adam' if ours else 'switch',
                schedule='fixed' if ours else 'path',penalty='ratio' if ours else 'l1',
                dense_epochs=30,epochs_per_point=6,lambdas=[3.2768*1.02**j for j in range(395)])
            job.update(CHANGES[arm]);jobs.append(job)
    return jobs

def prepare(root,verification,timing):
    _,proofs=common.validate_verification(verification,'local')
    if root.exists():raise FileExistsError('Never overwrite an existing study')
    t=base.read(timing)
    if t['status']!='passed' or t['estimated_total_seconds_with_reserve']>42600:
        raise ValueError('Timing does not fit the work envelope')
    if ({r['arm'] for r in t['rows']}!=set(ARMS)
        or t['source_hashes']['xor_structural_worker.py']!=common.sha(Path(worker.__file__))):
        raise ValueError('Timing did not cover the current numerical worker and every arm')
    input_root=SOURCE_ROOT/'results/studies/xor_components_20261109_v1/inputs'
    for item in records():
        if common.sha(input_root/item['input'])!=item['input_sha256']:raise ValueError('Input identity differs')
    root.mkdir(parents=True)
    for name in ('inputs','jobs','accepted','logs','figures','preflight','source_snapshot'):(root/name).mkdir()
    for item in records():shutil.copy2(input_root/item['input'],root/'inputs'/item['input'])
    write_json(root/'inputs/manifest.json',dict(study_id=STUDY_ID,datasets=records(),
        input_origin=str(input_root),note='Input arrays only; no old results or checkpoints.'))
    for path in (Path(verification),Path(timing),*proofs.values()):shutil.copy2(path,root/'preflight'/path.name)
    sources=list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))
    sources+=list((SOURCE_ROOT/'experiments/deep_regularization').glob('*.py'))
    sources += [SOURCE_ROOT/PROTOCOL,SOURCE_ROOT/'pyproject.toml',SOURCE_ROOT/'tests/study/test_xor_structural.py']
    for path in sources:
        target=root/'source_snapshot'/path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    import lassonet
    package=Path(lassonet.__file__).parent
    for path in package.rglob('*.py'):
        target=root/'source_snapshot/vendor/lassonet'/path.relative_to(package)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    dist=importlib.metadata.distribution('lassonet')
    for member in dist.files or []:
        if member.name.upper().startswith(('LICENSE','COPYING')):shutil.copy2(dist.locate_file(member),root/'source_snapshot/vendor/lassonet'/member.name)
    p=dict(study_id=STUDY_ID,jobs=jobs_from_records(records()),runtime=common.runtime_identity(),
        execution_target='local',budget_seconds=43200,training_deadline_seconds=42600,
        reserve_seconds=600,report_every=10000,reused_evaluations=0,
        authorization='User authorized 10-12 hours and an L1 diagnostic; main method remains RatioNorm.',
        objective='Recall@2 only; 50 newly trained fits; one fixed input pair; fixed staged order')
    write_json(root/'study.json',p)
    write_json(root/'freeze.json',dict(files={p.relative_to(root).as_posix():common.sha(p) for p in root.rglob('*') if p.is_file()}))
    freeze=common.sha(root/'freeze.json')
    write_json(root/'run_status.json',dict(status='prepared',completed_jobs=0,total_jobs=50,reused_jobs=0,freeze_sha256=freeze))
    return dict(root=str(root),freeze_sha256=freeze,new_jobs=50,reused_jobs=0)

def verify(root,expected):
    if common.sha(root/'freeze.json')!=expected:raise ValueError('Freeze differs')
    for name,digest in base.read(root/'freeze.json')['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or common.sha(path)!=digest:raise ValueError(f'Frozen file changed: {name}')
    p=base.read(root/'study.json')
    if p['study_id']!=STUDY_ID or p['jobs']!=jobs_from_records(records()) or p['budget_seconds']!=43200 or p['training_deadline_seconds']!=42600 or p['reused_evaluations']!=0:
        raise ValueError('Study design differs')
    return p

def state_coordinates(state,job):
    if job['method']=='lassonet':return torch.linalg.vector_norm(state['base.skip.weight'],dim=0)
    w=state['base.first_raw_weight'];norm=torch.linalg.vector_norm(w,dim=(0,2) if w.ndim==3 else 0)
    if job['coordinates']=='factorized':return norm*state['base.gate']
    if job['coordinates']=='independent':return state['base.gate']
    return norm

def check_initial(d,ref,job):
    a=torch.load(d/'initial.pt',map_location='cpu',weights_only=False)
    b=torch.load(ref/'initial.pt',map_location='cpu',weights_only=False)
    ours=job['method']=='current'
    for name,value in a['model'].items():
        target=b['model'].get(name)
        if name=='square_weight':
            assert torch.count_nonzero(value)==0;continue
        if ours and name=='base.gate' and job['coordinates']=='independent':
            # This reduction created theta on the worker device. CPU and CUDA
            # reduction order can differ by one float32 ULP; replay on that same
            # device so the exact comparison still detects initialization drift.
            reference_state={key:b['model'][key].to(job['device'])
                             for key in ('base.first_raw_weight','base.gate')}
            if not job['square']:
                reference_state['base.first_raw_weight']=reference_state['base.first_raw_weight'][:,:,0].contiguous()
            target=state_coordinates(reference_state,dict(job,coordinates='factorized')).cpu()
        if ours and name=='base.first_raw_weight':
            if not job['square']:target=target[:,:,0]
            if job['coordinates']!='factorized':target=target*b['model']['base.gate'].reshape((1,-1,1) if job['square'] else (1,-1))
        if ours and job['outputs']==2 and name in ('base.layers.2.weight','base.layers.2.bias'):
            target=torch.cat((-target/2,target/2))
        if not ours and job['outputs']==1 and name in ('base.layers.2.weight','base.layers.2.bias','base.skip.weight'):
            target=target[1:]-target[:1]
        if target is None:raise ValueError(f'Unexpected parameter: {name}')
        torch.testing.assert_close(value,target,rtol=0,atol=0)
    # Skip addition/removal intentionally changes the initial predictor.
    if job['skip']==(not ours):
        x=torch.load(d/'initial_logits.pt',weights_only=False)
        y=torch.load(ref/'initial_logits.pt',weights_only=False)
        if job['outputs']==(2 if ours else 1):
            x=x[:,1:]-x[:,:1] if ours else x
            y=y if ours else y[:,1:]-y[:,:1]
        torch.testing.assert_close(x,y,rtol=2e-5,atol=2e-6)
    if a['optimizer']['state'] or b['optimizer']['state']:raise ValueError('Initialization reused optimizer state')

def validate_job(root,job):
    d=root/'jobs'/job['job_id'];c=base.read(d/'completion.json');r=base.read(d/'result.json')
    if c['job_id']!=job['job_id']:raise ValueError('Wrong completion identity')
    required={'worker_config.json','initial.pt','initial_logits.pt','epoch_scores.npy','batch_orders.json','history.json','certificates.json','guard.json','samples.pt','final.pt','result.json'}
    if job['delivery']!='joint':required.add('prox_trace.npy')
    if job['optimizer']=='switch':required.add('optimizer_switch.pt')
    if set(c['files'])!=required:raise ValueError('Incomplete artifact coverage')
    for name,digest in c['files'].items():
        if common.sha(d/name)!=digest:raise ValueError(f'Job artifact changed: {name}')
    if r['status']!='complete_audited' or r['updates']!=job['updates'] or r['completed_epochs']!=job['epochs'] or r['origin']!='new' or r['input_sha256']!=job['input_sha256']:
        raise ValueError('Incomplete or reused job')
    if worker.audit_run(d,job,replay=False)!=r['audit']:raise ValueError('Saved recurrence audit differs')
    with np.load(root/'inputs'/job['input'],allow_pickle=False) as a:ids,support=a['original_feature_ids'],a['support']
    epochs=np.load(d/'epoch_scores.npy',allow_pickle=False)
    if epochs.shape!=(job['epochs'],job['p']) or not np.isfinite(epochs).all() or np.any(epochs<0):raise ValueError('Invalid scores')
    removed=np.zeros(job['p'],int);last=np.zeros(job['p'],np.float32)
    for point in range(len(job['lambdas'])):
        norm=epochs[job['dense_epochs']+(point+1)*job['epochs_per_point']-1]
        removed[(removed==0)&(norm==0)]=point+1
        if np.any(norm):last=norm.copy()
    scores=epochs[-1] if job['method']=='current' else np.where(removed==0,len(job['lambdas'])+1,removed)
    np.testing.assert_array_equal(r['scores'],scores);np.testing.assert_array_equal(r['last_nonempty_scores'],last)
    if r['evaluation']!=worker.shared.evaluate(scores,ids,support,current=job['method']=='current') or r['final_norm']!=worker.shared.evaluate(epochs[-1],ids,support,current=True) or r['last_nonempty_norm']!=worker.shared.evaluate(last,ids,support,current=True):raise ValueError('Readout differs')
    if r['original_feature_ids']!=ids.tolist() or r['censored_features']!=int((removed==0).sum()) or r['guard_activations']!=base.read(d/'guard.json')['fallback_calls']:raise ValueError('Readout metadata differs')
    final=torch.load(d/'final.pt',map_location='cpu',weights_only=False)
    np.testing.assert_allclose(state_coordinates(final['model'],job).abs().numpy(),epochs[-1],rtol=2e-6,atol=2e-7)
    initial=torch.load(d/'initial.pt',map_location='cpu',weights_only=False)
    g=state_coordinates(initial['model'],job)
    cal=base.read(d/'worker_config.json')['calibration']
    np.testing.assert_allclose(cal['initial_coordinate_norm'],float(torch.linalg.vector_norm(g)),rtol=2e-6,atol=2e-7)
    factor=cal['initial_coordinate_norm'] if job['method']=='lassonet' and job['penalty']=='ratio' else 1/cal['initial_coordinate_norm'] if job['method']=='current' and job['penalty']=='l1' else 1.
    if factor!=cal['coefficient_factor']:raise ValueError('Penalty calibration differs')
    orders=base.read(d/'batch_orders.json');ref=root/'jobs'/f'xor512_i{job["instance"]}_L_native'
    if len(orders)!=job['epochs'] or (d!=ref and orders!=base.read(ref/'batch_orders.json')):raise ValueError('Minibatches not paired')
    ref=root/'jobs'/f'xor512_i{job["instance"]}_{"O" if job["method"]=="current" else "L"}_native'
    if d!=ref:check_initial(d,ref,job)
    if job['optimizer']=='switch':
        switch=torch.load(d/'optimizer_switch.pt',map_location='cpu',weights_only=False)
        if switch['step']!=job['dense_epochs']*job['batch_count'] or switch['after']['state'] or not switch['before']['state']:raise ValueError('Optimizer switch differs')
    if not final['optimizer']['state']:raise ValueError('Missing optimizer history')
    return r

def summary(root,p,status):
    rows=[]
    for job in p['jobs']:
        receipt=root/'accepted'/f'{job["job_id"]}.json'
        if not receipt.exists():continue
        if base.read(receipt)!=dict(job_id=job['job_id'],freeze_sha256=common.sha(root/'freeze.json'),completion_sha256=common.sha(root/'jobs'/job['job_id']/'completion.json')):raise ValueError('Acceptance differs')
        r=validate_job(root,job)
        rows.append(dict(job_id=job['job_id'],arm=job['arm'],instance=job['instance'],stage=job['stage'],
            **r['evaluation'],final_norm=r['final_norm'],last_nonempty_norm=r['last_nonempty_norm'],
            censored_features=r['censored_features'],guard_activations=r['guard_activations']))
    pairs=[]
    for a,b,label in CONTRASTS:
        for i in (1,2):
            x=next((r for r in rows if (r['arm'],r['instance'])==(a,i)),None)
            y=next((r for r in rows if (r['arm'],r['instance'])==(b,i)),None)
            if x is None or y is None:continue
            pairs.append(dict(arm=a,control=b,contrast=label,instance=i,
                delta=x['recall_at_k']-y['recall_at_k'],
                lower=x['recall_at_k_lower']-y['recall_at_k_upper'],upper=x['recall_at_k_upper']-y['recall_at_k_lower']))
    interactions=[]
    for a,b,c,d,label in INTERACTIONS:
        for i in (1,2):
            cells=[next((r for r in rows if (r['arm'],r['instance'])==(arm,i)),None) for arm in (a,b,c,d)]
            if not all(cells):continue
            weights=(1,-1,-1,1)
            interactions.append(dict(contrast=label,instance=i,arms=[a,b,c,d],
                effect=sum(w*r['recall_at_k'] for w,r in zip(weights,cells)),
                lower=sum(w*r['recall_at_k_lower' if w>0 else 'recall_at_k_upper'] for w,r in zip(weights,cells)),
                upper=sum(w*r['recall_at_k_upper' if w>0 else 'recall_at_k_lower'] for w,r in zip(weights,cells))))
    return dict(study_id=STUDY_ID,status=status,objective='Recall@2 only',new_jobs=len(rows),reused_jobs=0,rows=rows,paired_differences=pairs,interactions=interactions)

def trajectories(root,p,s):
    result=[]
    for job in p['jobs']:
        if not any(r['job_id']==job['job_id'] for r in s['rows']):continue
        with np.load(root/'inputs'/job['input']) as a:ids,support=a['original_feature_ids'],a['support']
        for epoch,values in enumerate(np.load(root/'jobs'/job['job_id']/'epoch_scores.npy')):
            ranks=[]
            for feature in support:
                value=values[np.flatnonzero(ids==feature)[0]]
                ranks.append(dict(feature=int(feature),score=float(value),rank_lower=int((values>value).sum()+1),rank_upper=int((values>=value).sum())))
            ev=worker.shared.evaluate(values,ids,support,current=True)
            result.append(dict(arm=job['arm'],instance=job['instance'],updates=(epoch+1)*job['batch_count'],signals=ranks,**ev))
    return result

def report(root,p,status):
    s=summary(root,p,status);write_json(root/'summary.json',s)
    lines=['# XOR512 reciprocal structural and progressive comparison','',f'Status: **{status}**. {len(s["rows"])}/50 newly trained fits; no reused outcomes.',
        '', 'Same two observed inputs; 24,000 updates and batch72 each. Primary endpoint: true-feature Recall@2 only.',
        'Native LassoNet primary is first removal; our primary is final nonzero norm. Final/last-nonempty norms are predeclared secondary views, never replacements.', '']
    for family,title in (('L','LassoNet toward our implementation'),('O','Our method toward LassoNet')):
        lines += [f'## {title}','','| Arm | Stage | Instance 1 [tie bounds] | Instance 2 [tie bounds] | Mean |','|---|---:|---:|---:|---:|']
        for arm in ARMS:
            if not arm.startswith(family):continue
            rr=[next((r for r in s['rows'] if r['arm']==arm and r['instance']==i),None) for i in (1,2)]
            cell=lambda r:'pending' if r is None else f'{r["recall_at_k"]:.0%} [{r["recall_at_k_lower"]:.0%},{r["recall_at_k_upper"]:.0%}]'
            mean=f'{np.mean([r["recall_at_k"] for r in rr]):.0%}' if all(rr) else 'pending'
            lines.append(f'| {arm} | {1 if ARMS.index(arm)<18 else 2} | {cell(rr[0])} | {cell(rr[1])} | {mean} |')
        lines += ['', 'Each single change is conditional on its recipient implementation. Bridge contrasts separate coupling or delivery from their necessary coordinate changes. The L1 arm in ours is a diagnostic only; the main method/progressive chain retain RatioNorm.', '']
    lines+=['## Paired primary effects','','| Arm − control | Contrast | Instance | Difference (pp) | Tie bounds (pp) |','|---|---|---:|---:|---:|']
    for r in s['paired_differences']:lines.append(f'| {r["arm"]} − {r["control"]} | {r["contrast"]} | {r["instance"]} | {100*r["delta"]:+.0f} | [{100*r["lower"]:+.0f},{100*r["upper"]:+.0f}] |')
    lines+=['','## Identified two-factor interactions','','Difference of differences: (both changes − first only) − (second only − native).','','| Interaction | Instance | Effect (pp) | Tie bounds (pp) |','|---|---:|---:|---:|']
    for r in s['interactions']:lines.append(f'| {r["contrast"]} | {r["instance"]} | {100*r["effect"]:+.0f} | [{100*r["lower"]:+.0f},{100*r["upper"]:+.0f}] |')
    lines+=['','## Secondary readouts and intervention checks','','| Arm | Instance | Final norm Recall@2 [bounds] | Last nonempty [bounds] | Censored | Guard |','|---|---:|---:|---:|---:|---:|']
    for r in s['rows']:
        cell=lambda v:f'{v["recall_at_k"]:.0%} [{v["recall_at_k_lower"]:.0%},{v["recall_at_k_upper"]:.0%}]'
        lines.append(f'| {r["arm"]} | {r["instance"]} | {cell(r["final_norm"])} | {cell(r["last_nonempty_norm"])} | {r["censored_features"]} | {r["guard_activations"]} |')
    lines+=['','Fixed cumulative chains test specified interactions, not every subset/order. Each prefix starts anew. Removing both LassoNet skip and hierarchy disconnects its selector; zero/tied rankings are not learned recovery.',
        'Penalty calibration matches initial values only, not gradients/effective strength. Output changes also change selector geometry. Matrix/direct bridges change parameters/readout. Projected split optimization is not an exact neural solve or original LassoNet.',
        'Official 0.0.20 model/prox plus the documented zero-norm guard is used in a fixed-update loop, not the original early-stopped driver. Equal updates/examples do not imply equal FLOPs/time. Two observed datasets and one training seed each do not establish generality or defaults.']
    lines+=['Component necessity requires a successful recipient reference; zero versus zero is inconclusive. Progressive effects are conditional on their preceding prefix, not unique causes or general performance laws.']
    if status=='complete':
        t=trajectories(root,p,s);write_json(root/'figures/trajectories.json',t);plot(root,s,t)
        lines+=['','![Single structural comparisons](figures/singles.png)','![Progressive comparisons](figures/progressive.png)','![Readout comparison](figures/readouts.png)',
                '','True-feature ranks: [LassoNet](figures/lasso_ranks.png), [ours](figures/ours_ranks.png). Exact-score ties appear as shaded rank intervals.']
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');return s

def plot(root,s,t):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def finish(fig,name):
        fig.tight_layout()
        for ext in ('png','pdf'):fig.savefig(root/'figures'/f'{name}.{ext}',dpi=160)
        plt.close(fig)
    def panel(ax,arms,field=None):
        for i,m in ((1,'o'),(2,'s')):
            rows=[next(r for r in s['rows'] if (r['arm'],r['instance'])==(a,i)) for a in arms]
            rr=[r[field] if field else r for r in rows]
            v=np.array([r['recall_at_k'] for r in rr])*100
            lo=np.array([r['recall_at_k_lower'] for r in rr])*100;hi=np.array([r['recall_at_k_upper'] for r in rr])*100
            ax.errorbar(np.arange(len(arms))+(i-1.5)*.12,v,yerr=[v-lo,hi-v],fmt=m,capsize=3,label=f'Instance {i}')
        ax.set(xticks=range(len(arms)),xticklabels=[a[2:].replace('_','\n') for a in arms],ylim=(-5,105),ylabel='Recall@2 (%)')
        ax.grid(axis='y',alpha=.2);ax.legend(fontsize=8)
    fig,axes=plt.subplots(2,1,figsize=(15,10))
    for ax,f in zip(axes,('L','O')):
        panel(ax,[a for a in ARMS[:18] if a.startswith(f)]);ax.set_title(f'{"LassoNet" if f=="L" else "Our method"}: newly trained native and single changes/bridges')
    fig.suptitle('Primary Recall@2 · bars show exact-score tie bounds');finish(fig,'singles')
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for ax,chain in zip(axes,CHAINS):panel(ax,chain);ax.set_title('Fixed progressive order; each prefix starts anew')
    finish(fig,'progressive')
    fig,axes=plt.subplots(3,1,figsize=(18,12))
    for ax,field,title in zip(axes,(None,'final_norm','last_nonempty_norm'),('Native primary','Final nonzero norm (secondary)','Last nonempty checkpoint norm (secondary)')):
        panel(ax,ARMS,field);ax.tick_params(axis='x',labelsize=6);ax.set_title(title)
    finish(fig,'readouts')
    for family,filename in (('L','lasso_ranks'),('O','ours_ranks')):
        arms=[a for a in ARMS if a.startswith(family)]
        fig,axes=plt.subplots(len(arms),2,figsize=(12,2.0*len(arms)),sharex=True,sharey=True)
        for row,arm in enumerate(arms):
            for instance in (1,2):
                ax=axes[row,instance-1];rr=[v for v in t if v['arm']==arm and v['instance']==instance]
                x=[v['updates'] for v in rr]
                for signal,color in ((0,'#137f91'),(1,'#b85432')):
                    lo=[v['signals'][signal]['rank_lower'] for v in rr];hi=[v['signals'][signal]['rank_upper'] for v in rr]
                    ax.plot(x,lo,color=color,lw=.8,label=f'Feature {rr[0]["signals"][signal]["feature"]}')
                    ax.fill_between(x,lo,hi,color=color,alpha=.2)
                ax.set(yscale='log',ylim=(550,.9),title=f'{arm} · instance {instance}',ylabel='True-feature rank')
                ax.axhline(2,color='black',lw=.6);ax.grid(alpha=.15);ax.legend(fontsize=6)
        for ax in axes[-1]:ax.set_xlabel('Supervised updates')
        fig.suptitle('Norm rankings are diagnostics; primary LassoNet ranking is first removal');finish(fig,filename)

def verify_completion(root,expected):
    p=verify(root,expected);c=base.read(root/'completion.json')
    if c['completed_jobs']!=50 or c['freeze_sha256']!=expected:raise ValueError('Incomplete completion')
    actual={q.relative_to(root).as_posix() for folder in ('jobs','accepted','figures') for q in (root/folder).rglob('*') if q.is_file()}|{'summary.json','SUMMARY.md'}
    if set(c['files'])!=actual:raise ValueError('Incomplete output inventory')
    expected_figures={f'figures/{name}.{ext}' for name in ('singles','progressive','readouts','lasso_ranks','ours_ranks') for ext in ('png','pdf')}|{'figures/trajectories.json'}
    if not expected_figures.issubset(actual):raise ValueError('Missing declared figures')
    for name,digest in c['files'].items():
        if common.sha(root/name)!=digest:raise ValueError(f'Output changed: {name}')
    s=summary(root,p,'complete')
    if s!=base.read(root/'summary.json') or len(s['rows'])!=50 or len(s['paired_differences'])!=2*len(CONTRASTS) or len(s['interactions'])!=4:raise ValueError('Report differs')
    t=trajectories(root,p,s)
    if len(t)!=120000 or t!=base.read(root/'figures/trajectories.json'):raise ValueError('Trajectories differ')
    return dict(status='verified',new_jobs=50,reused_jobs=0,paired_contrasts=2*len(CONTRASTS),trajectory_rows=len(t),frozen_files=len(base.read(root/'freeze.json')['files']),output_hashes=len(c['files']),freeze_sha256=expected)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run','worker','verify'))
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--verification',type=Path);parser.add_argument('--timing',type=Path)
    parser.add_argument('--freeze');parser.add_argument('--job');parser.add_argument('--deadline',type=float)
    args=parser.parse_args();root=args.root.resolve()
    if args.action=='prepare':print(json.dumps(prepare(root,args.verification,args.timing)))
    elif args.action=='verify':print(json.dumps(verify_completion(root,args.freeze)))
    elif args.action=='run':base.run(root,args.freeze,entrypoint=__file__,verifier=verify,reporter=report,completion_verifier=verify_completion,job_validator=validate_job)
    else:
        p=verify(root,args.freeze);state=base.read(root/'run_status.json')
        if not Path(__file__).resolve().is_relative_to(root/'source_snapshot') or state['status']!='running' or state['current_job']!=args.job:raise RuntimeError('Matching frozen controller required')
        job=next(j for j in p['jobs'] if j['job_id']==args.job)
        if job['stage']==2 and sum((root/'accepted'/f'{j["job_id"]}.json').exists() for j in p['jobs'] if j['stage']==1)!=36:raise RuntimeError('Stage 1 must finish before Stage 2')
        worker.run_job(root/'inputs'/job['input'],root/'jobs'/job['job_id'],job,args.deadline)

if __name__=='__main__':main()
