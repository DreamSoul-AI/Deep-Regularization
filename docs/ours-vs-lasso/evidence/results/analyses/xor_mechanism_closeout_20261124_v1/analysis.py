"""Post-completion saved-evidence analysis; never starts training or rewrites a study."""
from pathlib import Path
import hashlib,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file() and (p/'results').is_dir())
ROOT=REPO/'results/studies/xor_mechanism_20261124_continuation_v1'
OUT=REPO/'results/analyses/xor_mechanism_closeout_20261124_v1'
EXPECTED='d869548ed8214b6576b8434758eb7ec6383342b69c5c86f74766ee231b26a07b'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

assert sha(ROOT/'freeze.json')==EXPECTED
completion=read(ROOT/'completion.json');summary=read(ROOT/'summary.json')
assert completion['status'].startswith('complete') and completion['freeze_sha256']==EXPECTED
for mapping in (read(ROOT/'freeze.json')['files'],completion['files']):
    for name,digest in mapping.items():assert sha(ROOT/name)==digest,name
OUT.mkdir(parents=True,exist_ok=False);(OUT/'figures').mkdir()
shutil.copy2(__file__,OUT/'analysis.py')
rows=[];traces={};diagnostics=[]
for job in summary['executed_jobs']:
    folder=ROOT/'jobs'/job['job_id'];result=read(folder/'result.json')
    ids=np.asarray(result['original_feature_ids']);scores=np.asarray(result['scores'])
    with np.load(ROOT/'inputs'/job['input']) as data:support=data['support']
    positions=[int(np.flatnonzero(ids==f)[0]) for f in support]
    truths=[dict(feature=int(f),score=float(scores[pos]),
        rank_lower=int((scores>scores[pos]).sum()+1),rank_upper=int((scores>=scores[pos]).sum()),
        tie_size=int((scores==scores[pos]).sum())) for f,pos in zip(support,positions)]
    epochs=np.load(folder/'epoch_scores.npy')
    assert epochs.shape==(2400,512)
    traces[job['job_id']]=epochs
    row=dict(arm=job['arm'],instance=job['instance'],dataset=job['dataset'],replicate=job['replicate'],
        cohort=job['cohort'],primary=result['evaluation'],final_norm=result['final_norm'],
        last_nonempty=result['last_nonempty_norm'],censored=result['censored_features'],true_features=truths,
        primary_readout='final nonzero norm' if job['method']=='current' else 'first-removal point',
        positions=positions)
    rows.append(row)
    guard=read(folder/'guard.json');steps=guard.get('ratio_steps',[])
    if steps:
        diagnostics.append(dict(job_id=job['job_id'],steps=len(steps),
            accepted_iterations=sum(s['accepted_iterations'] for s in steps),
            steps_at_iteration_cap=sum(s['accepted_iterations']==job['inner_iterations'] for s in steps),
            rejected_iterations=sum(s['rejected_iterations'] for s in steps),
            backtracks=sum(s['backtracks'] for s in steps),zero_selected_steps=sum(s['zero_selected'] for s in steps),
            max_hierarchy_violation=max(s['max_violation'] for s in steps),
            max_objective_increase=max(s['final_objective']-s['initial_objective'] for s in steps),
            guard_activations=result['guard_activations']))
write(OUT/'readouts.json',rows);write(OUT/'solver_diagnostics.json',diagnostics)

prefix_checks=[];rank_checkpoints=[]
for instance in (1,2):
    baseline=traces[f'xor512_i{instance}_L_native']
    for arm in ('L_native','L_ratio_small','L_ratio_center','L_ratio_large'):
        epochs=traces[f'xor512_i{instance}_{arm}']
        prefix_checks.append(dict(instance=instance,arm=arm,supervised_updates=300,
            saved_score_prefix_bitwise_equal=bool(np.array_equal(baseline[:30],epochs[:30]))))
        r=next(r for r in rows if r['instance']==instance and r['arm']==arm)
        for epoch in (30,100,300,600,1200,1800,2400):
            values=epochs[epoch-1]
            ranks=[dict(feature=t['feature'],eligible=bool(values[pos]>0),
                rank_bounds=[int((values>values[pos]).sum()+1),int((values>=values[pos]).sum())] if values[pos]>0 else None)
                for pos,t in zip(r['positions'],r['true_features'])]
            rank_checkpoints.append(dict(instance=instance,arm=arm,epoch=epoch,updates=epoch*10,true_features=ranks))
assert all(r['saved_score_prefix_bitwise_equal'] for r in prefix_checks)
write(OUT/'dense_prefix_checks.json',prefix_checks);write(OUT/'norm_rank_checkpoints.json',rank_checkpoints)

gradient_diagnostics=[]
for instance in (1,2):
    with np.load(ROOT/'inputs'/f'xor512_i{instance}.npz') as data:
        ids=data['original_feature_ids'];truth=np.isin(ids,data['support'])
    for arm in ('L_ratio_center','L_ratio_large'):
        epochs=traces[f'xor512_i{instance}_{arm}']
        for epoch in (600,1200):
            g=epochs[epoch-1].astype(float);radius=np.linalg.norm(g);mass=g.sum()
            derivative=(radius*radius-mass*g)/radius**3
            false=np.flatnonzero(~truth)[np.argmax(g[~truth])]
            positions=[int(false),*map(int,np.flatnonzero(truth))]
            for pos in positions:
                step=min(g[pos]*1e-3,1e-5*max(1.,radius))
                plus=g.copy();minus=g.copy();plus[pos]+=step;minus[pos]-=step
                numeric=(plus.sum()/np.linalg.norm(plus)-minus.sum()/np.linalg.norm(minus))/(2*step)
                np.testing.assert_allclose(numeric,derivative[pos],rtol=1e-5,atol=1e-8)
            gradient_diagnostics.append(dict(instance=instance,arm=arm,epoch=epoch,updates=10*epoch,
                formula='dR/dg_j = 1/||g||2 - ||g||1*g_j/||g||2^3 for g_j>0',
                scope='Regularizer term only, not total training gradient or a causal intervention',
                features=[dict(feature=int(ids[pos]),true_feature=bool(truth[pos]),norm=float(g[pos]),
                    ratio_radial_derivative=float(derivative[pos]),group_l1_radial_derivative=1.) for pos in positions]))
write(OUT/'penalty_gradient_diagnostics.json',gradient_diagnostics)

dev=[r for r in rows if r['cohort']=='development'];arms=list(dict.fromkeys(r['arm'] for r in dev))
fig,axes=plt.subplots(2,1,figsize=(max(12,.7*len(arms)),9),sharex=True,sharey=True)
for instance,ax in enumerate(axes,1):
    for n,arm in enumerate(arms):
        r=next(r for r in dev if r['instance']==instance and r['arm']==arm)
        p=r['primary'];ax.plot([n-.14]*2,[p['recall_at_k_lower'],p['recall_at_k_upper']],color='#245c91',lw=4)
        ax.scatter(n-.14,p['recall_at_k'],marker='o',color='#245c91',label='Primary; line = exact-score tie bounds' if n==0 else None)
        ax.scatter(n,r['final_norm']['recall_at_k'],marker='x',color='#c4592b',label='Final norm (secondary for LassoNet)' if n==0 else None)
        ax.scatter(n+.14,r['last_nonempty']['recall_at_k'],marker='s',facecolor='none',edgecolor='#228982',label='Last-nonempty norm (secondary)' if n==0 else None)
    ax.set_title(f'Development instance {instance}');ax.set_ylabel('Recall@2');ax.set_ylim(-.06,1.06);ax.grid(axis='y',alpha=.2)
axes[-1].set_xticks(range(len(arms)),arms,rotation=45,ha='right')
axes[0].legend(loc='lower left',bbox_to_anchor=(0,1.12),ncol=3,fontsize=9)
fig.suptitle('Primary and predeclared secondary readouts remain separate',y=.99,fontsize=15)
fig.tight_layout(rect=(0,0,1,.95))
for ext in ('png','pdf'):fig.savefig(OUT/'figures'/f'readouts.{ext}',dpi=180)
plt.close(fig)

chosen=['L_native','O_native','L_ratio_center','L_ratio_large']
fig,axes=plt.subplots(2,len(chosen),figsize=(16,7),sharex=True,sharey=True)
updates=np.arange(1,2401)*10
for instance in (1,2):
    for col,arm in enumerate(chosen):
        ax=axes[instance-1,col];r=next(r for r in dev if r['instance']==instance and r['arm']==arm)
        epochs=traces[f'xor512_i{instance}_{arm}']
        for n,(pos,color) in enumerate(zip(r['positions'],('#245c91','#c4592b'))):
            value=epochs[:,pos];lo=(epochs>value[:,None]).sum(1)+1;hi=(epochs>=value[:,None]).sum(1)
            lo=lo.astype(float);hi=hi.astype(float);lo[value==0]=np.nan;hi[value==0]=np.nan
            ax.plot(updates,lo,color=color,lw=1,label=f'True feature {r["true_features"][n]["feature"]}')
            ax.fill_between(updates,lo,hi,color=color,alpha=.15)
        ax.axhline(2,color='#228982',ls='--',lw=1);ax.set_yscale('log');ax.set_ylim(512,.8)
        ax.set_yticks([1,2,10,100,512],[1,2,10,100,512]);ax.grid(alpha=.15)
        if instance==1:ax.set_title(arm)
        if col==0:ax.set_ylabel(f'Instance {instance}\nTrue-feature norm rank')
        if instance==2:ax.set_xlabel('Supervised updates')
axes[0,0].legend(fontsize=8,loc='lower left')
fig.suptitle('Saved norm ranks: diagnostics; not replacement LassoNet primary scores\nZero scores are ineligible and omitted; shading denotes exact norm ties',fontsize=13)
fig.tight_layout(rect=(0,0,1,.9))
for ext in ('png','pdf'):fig.savefig(OUT/'figures'/f'true_ranks.{ext}',dpi=180)
plt.close(fig)

provenance=dict(study_root=str(ROOT),freeze_sha256=EXPECTED,completion_sha256=sha(ROOT/'completion.json'),
    summary_sha256=sha(ROOT/'summary.json'),unique_training_count=len(rows),new_trainings_started_by_analysis=0,
    note='Retrospective diagnostics only; no changed readout, candidate or frozen report.',
    files={p.relative_to(OUT).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()})
write(OUT/'provenance.json',provenance)
print(json.dumps(dict(rows=len(rows),figures=4,output=str(OUT))))
