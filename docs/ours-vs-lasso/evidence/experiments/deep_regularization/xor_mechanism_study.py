"""Frozen, staged mechanism study; all branch rules precede outcomes."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

SOURCE_ROOT=Path(__file__).resolve().parents[2]
for path in (SOURCE_ROOT,SOURCE_ROOT/'src',SOURCE_ROOT/'vendor'):
    sys.path.insert(0,str(path))
import numpy as np
import torch
from experiments.deep_regularization import xor_structural_study as previous
from experiments.deep_regularization import xor_mechanism_worker as worker
from experiments.deep_regularization import budget_supervisor as budget
from experiments.deep_regularization.round2_data import make_arrays, _seed_values
from experiments.deep_regularization.study_data import generate_dataset
from experiments.deep_regularization.round2_study import stop_owned_child

base,common,write_json=previous.base,previous.common,previous.write_json
STUDY_ID='xor_mechanism_20261124_v1'
PROTOCOL='docs/plans/PLAN_20261124_XOR_MECHANISM_V1.md'
STAGE1=('L_native','O_native','O_absolute','O_scalar_direct',
        'L_ratio_center','L_ratio_small','L_ratio_large')
RATIO_PRIORITY=('L_ratio_center','L_ratio_small','L_ratio_large')
CURRENT2=('O_absolute_raw','O_scalar_direct_raw')
LASSO2=('L_ratio_one','L_ratio_affine','L_ratio_one_affine',
        'L_ratio_one_affine_adam','L_ratio_one_affine_adam_square')
LASSO_PRIORITY=tuple(reversed(LASSO2))
CHANGES={
    'L_native':{},'O_native':{},
    'O_absolute':dict(absolute_coordinate=True),
    'O_scalar_direct':dict(coordinates='direct'),
    'O_absolute_raw':dict(absolute_coordinate=True,square=False),
    'O_scalar_direct_raw':dict(coordinates='direct',square=False),
    'L_ratio_center':dict(joint_algorithm='ratio_descent',penalty='ratio',penalty_multiplier=1.),
    'L_ratio_small':dict(joint_algorithm='ratio_descent',penalty='ratio',penalty_multiplier=.1),
    'L_ratio_large':dict(joint_algorithm='ratio_descent',penalty='ratio',penalty_multiplier=10.),
    'L_ratio_one':dict(outputs=1),
    'L_ratio_affine':dict(scaling='affine'),
    'L_ratio_one_affine':dict(outputs=1,scaling='affine'),
    'L_ratio_one_affine_adam':dict(outputs=1,scaling='affine',optimizer='adam'),
    'L_ratio_one_affine_adam_square':dict(outputs=1,scaling='affine',optimizer='adam',square=True),
}


def inventory(root):
    return {p.relative_to(root).as_posix():common.sha(p) for p in sorted(root.rglob('*')) if p.is_file()}


def development_records():
    return [dict(instance=i,dataset=i,replicate=1,input=f'xor512_i{i}.npz',
                 input_sha256=previous.INPUT_HASHES[i-1],init_seed=261124100+i,
                 sampler_seed=261124200+i,cohort='development') for i in (1,2)]


def job_for(record,arm,*,recipe=None,stage=1):
    native='O_native' if arm.startswith('O_') else 'L_native'
    job=next(j for j in previous.jobs_from_records([record]) if j['arm']==native)
    job.update(study_id=STUDY_ID,protocol_ref=PROTOCOL,arm=arm,stage=stage,
               job_id=f'xor512_i{record["instance"]}_{arm}',dataset=record['dataset'],
               replicate=record['replicate'],cohort=record['cohort'],
               joint_algorithm='official_l1',absolute_coordinate=False,
               inner_iterations=3,max_backtracks=10,penalty_multiplier=1.,gradient_calibration=False)
    if recipe is not None:
        excluded={'job_id','arm','stage','instance','dataset','replicate','cohort',
                  'input','input_sha256','seed','sampler_seed'}
        job.update({k:v for k,v in recipe.items() if k not in excluded})
        job['source_recipe']=recipe['arm']
    job.update(CHANGES.get(arm,{}))
    return job


def stage1_jobs(records):
    return [job_for(r,a) for a in STAGE1 for r in records]


def qualifies(rows,arm):
    for instance in (1,2):
        r=next((r for r in rows if r['arm']==arm and r['instance']==instance),None)
        b=next((r for r in rows if r['arm']=='O_native' and r['instance']==instance),None)
        if r is None or b is None or r['evaluation']['recall_at_k_lower']!=1.:
            return False
        if r['evaluation']['recall_at_k_lower']<=b['evaluation']['recall_at_k_upper']:
            return False
    return True


def choose_stage1(rows):
    if qualifies(rows,'O_scalar_direct'):
        return dict(branch='current',candidate='O_scalar_direct')
    for arm in RATIO_PRIORITY:
        if qualifies(rows,arm):
            # A clear whole-method rescue remains worth confirming even if the
            # L1 reference is seed-sensitive; necessity claims remain limited.
            return dict(branch='lassonet',candidate=arm)
    positive=all(any(r['arm']=='L_native' and r['instance']==i and
        r['evaluation']['recall_at_k_lower']==1. for r in rows) for i in (1,2))
    if positive:
        signals=[]
        for priority,arm in enumerate(RATIO_PRIORITY):
            rr=[next((r for r in rows if r['arm']==arm and r['instance']==i),None) for i in (1,2)]
            if not all(rr):continue
            ev=[r['evaluation'] for r in rr]
            if any(e['recall_at_k_lower']!=e['recall_at_k_upper'] for e in ev):continue
            values=[e['recall_at_k_lower'] for e in ev]
            if sum(values)>0:signals.append((sum(values),min(values),-priority,arm))
        if signals:return dict(branch='lassonet',candidate=max(signals)[-1])
    # A failed single does NOT veto its factorial combination.
    return dict(branch='current',candidate='O_scalar_direct')


def second_jobs(records,decision):
    if decision['branch']=='none':return []
    arms=CURRENT2 if decision['branch']=='current' else CURRENT2+LASSO2
    result=[]
    for arm in arms:
        for r in records:
            recipe=job_for(r,decision['candidate']) if arm.startswith('L_') else None
            result.append(job_for(r,arm,recipe=recipe,stage=2))
    return result


def choose_final(rows,decision):
    if decision['branch']=='none':return dict(candidate=None,withdrawal=None)
    for arm in ('O_scalar_direct','O_scalar_direct_raw'):
        if qualifies(rows,arm):
            return dict(candidate=arm,withdrawal='O_absolute_raw' if arm.endswith('_raw') else 'O_absolute',branch='current')
    priorities=() if decision['branch']=='current' else LASSO_PRIORITY+(decision['candidate'],)
    candidate=next((a for a in priorities if qualifies(rows,a)),None)
    withdrawal='L_delivery_withdrawal' if candidate else None
    return dict(candidate=candidate,withdrawal=withdrawal,branch=decision['branch'])


def withdrawal_jobs(records,final,recipes):
    if final.get('branch')!='lassonet' or final['candidate'] is None:return []
    jobs=[]
    for r in records:
        recipe=next(j for j in recipes if j['arm']==final['candidate'] and j['instance']==r['instance'])
        j=job_for(r,'L_delivery_withdrawal',recipe=recipe,stage=2)
        j.update(delivery='scalar_split',joint_algorithm='official_l1',gradient_calibration=True,interval=1)
        jobs.append(j)
    return jobs


def confirmation_jobs(records,final,recipes):
    if final['candidate'] is None:return []
    # Recipe components are identical between development instances; initialization calibration is recomputed.
    chosen={a:next(j for j in recipes if j['arm']==a) for a in (final['candidate'],final['withdrawal'])}
    result=[]
    for r in records:
        for arm in ('L_native','O_native','C_candidate','C_withdrawal'):
            recipe=None if arm in ('L_native','O_native') else chosen[final['candidate'] if arm=='C_candidate' else final['withdrawal']]
            result.append(job_for(r,arm,recipe=recipe,stage=3))
    return result


def validate_job(root,job,replay=False):
    # Controller processes must replay with the worker's runtime, including
    # CPU reduction threads; test workers can otherwise mask inherited state.
    worker.old.configure_runtime(dict(device=job['device'],profile='cpu_reference_v1' if job['device']=='cpu' else 'cuda_reference_v1'))
    d=root/'jobs'/job['job_id'];c=base.read(d/'completion.json');r=base.read(d/'result.json')
    required={'worker_config.json','initial.pt','initial_logits.pt','epoch_scores.npy','batch_orders.json',
              'history.json','certificates.json','guard.json','samples.pt','final.pt','result.json'}
    if job['delivery']!='joint':required.add('prox_trace.npy')
    if job['optimizer']=='switch':required.add('optimizer_switch.pt')
    if c['job_id']!=job['job_id'] or set(c['files'])!=required:raise ValueError('Wrong job identity/artifacts')
    for name,digest in c['files'].items():
        if common.sha(d/name)!=digest:raise ValueError(f'Changed artifact {job["job_id"]}/{name}')
    if (r['status']!='complete_audited' or r['updates']!=job['updates'] or r['completed_epochs']!=job['epochs']
        or r['origin']!='new' or r['input_sha256']!=job['input_sha256']):raise ValueError('Incomplete/new identity mismatch')
    with worker.installed():
        if worker.audit_run(d,job,replay=replay)!=r['audit']:raise ValueError('Audit differs')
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
    for key,values,current in (('evaluation',scores,job['method']=='current'),('final_norm',epochs[-1],True),('last_nonempty_norm',last,True)):
        if r[key]!=worker.old.shared.evaluate(values,ids,support,current=current):raise ValueError('Readout differs')
    if r['original_feature_ids']!=ids.tolist() or r['censored_features']!=int((removed==0).sum()):raise ValueError('Wrong readout metadata')
    final=torch.load(d/'final.pt',map_location='cpu',weights_only=False)
    np.testing.assert_allclose(previous.state_coordinates(final['model'],job).abs().numpy(),epochs[-1],rtol=2e-6,atol=2e-7)
    initial=torch.load(d/'initial.pt',map_location='cpu',weights_only=False)
    # Recompute calibration on the actual worker device/layout, retaining exact equality.
    with worker.installed():
        model=(worker.Ours if job['method']=='current' else worker.Lasso)(job,root/'inputs'/job['input'],d)
        model.load_state_dict(initial['model'])
        cal=worker.calibration(model,job)
    if cal!=base.read(d/'worker_config.json')['calibration']:raise ValueError('Initial calibration differs')
    orders=base.read(d/'batch_orders.json');ref=root/'jobs'/f'xor512_i{job["instance"]}_L_native'
    if len(orders)!=job['epochs'] or (d!=ref and orders!=base.read(ref/'batch_orders.json')):raise ValueError('Unpaired orders')
    ref=root/'jobs'/f'xor512_i{job["instance"]}_{"O" if job["method"]=="current" else "L"}_native'
    if d!=ref:
        # Different preprocessing intentionally changes initial predictions.
        # Retain exact parameter matching and independently replay saved logits.
        compare_job=job if job['scaling']==('affine' if job['method']=='current' else 'zscore') else dict(job,skip=job['method']=='current')
        previous.check_initial(d,ref,compare_job)
    x,*_=worker.old.shared.preprocess(root/'inputs'/job['input'],job['scaling'],job['square'])
    with torch.no_grad():replayed_logits=model(x[:16].to(job['device'])).detach().cpu()
    torch.testing.assert_close(replayed_logits,torch.load(d/'initial_logits.pt',weights_only=False),rtol=0,atol=0)
    if job['optimizer']=='switch':
        sw=torch.load(d/'optimizer_switch.pt',map_location='cpu',weights_only=False)
        if sw['step']!=job['dense_epochs']*job['batch_count'] or sw['after']['state'] or not sw['before']['state']:raise ValueError('Switch state differs')
    if not final['optimizer']['state']:raise ValueError('Missing optimizer state')
    return dict(job_id=job['job_id'],arm=job['arm'],instance=job['instance'],dataset=job['dataset'],replicate=job['replicate'],
                stage=job['stage'],cohort=job['cohort'],evaluation=r['evaluation'],final_norm=r['final_norm'],
                last_nonempty_norm=r['last_nonempty_norm'],censored_features=r['censored_features'],guard_activations=r['guard_activations'])


def prepare(root,verification,timing):
    if root.exists():raise FileExistsError('Unstarted separate root required')
    evidence,proofs=common.validate_verification(verification,'local')
    estimates=base.read(timing)
    if estimates['status']!='passed':raise ValueError('Timing did not pass')
    if estimates['source_hashes']!=numerical_hashes():raise ValueError('Timing source identity changed')
    development=development_records()
    prior_seeds=set()
    for p in (SOURCE_ROOT/'results/studies').glob('*/inputs/manifest.json'):
        prior_seeds.update(_seed_values(base.read(p)))
    for p in (SOURCE_ROOT/'results/studies').glob('*/study.json'):
        prior_seeds.update(_seed_values(base.read(p)))
    proposed=[r[k] for r in development for k in ('init_seed','sampler_seed')]
    for data in range(5):proposed += [261125000+100*data+v for v in (1,2,3,4,11,12,21,22)]
    if len(proposed)!=len(set(proposed)) or prior_seeds.intersection(proposed):raise ValueError('Seed collision')
    root.mkdir(parents=True)
    for name in ('inputs','jobs','accepted','logs','figures','decisions','preflight','source_snapshot'):(root/name).mkdir()
    source=SOURCE_ROOT/'results/studies/xor_components_20261109_v1/inputs'
    for r in development:
        if common.sha(source/r['input'])!=r['input_sha256']:raise ValueError('Development input drift')
        shutil.copy2(source/r['input'],root/'inputs'/r['input'])
    fresh=[]
    for data in range(5):
        b=261125000+100*data
        raw,y=generate_dataset('xor',b+1,1000,512)
        arrays=make_arrays(raw,y,stage='skip',split_seed=b+2,validation_seed=b+3,permutation_seed=b+4)
        name=f'fresh_{data+1}.npz';np.savez_compressed(root/'inputs'/name,**arrays)
        for rep in (1,2):
            fresh.append(dict(instance=101+2*data+rep-1,dataset=data+3,replicate=rep,input=name,
                input_sha256=common.sha(root/'inputs'/name),init_seed=b+10+rep,sampler_seed=b+20+rep,
                data_seed=b+1,split_seed=b+2,validation_seed=b+3,permutation_seed=b+4,cohort='confirmation'))
    write_json(root/'inputs/manifest.json',dict(development=development,confirmation=fresh,objective='Recall@2 only'))
    for path in (Path(verification),Path(timing),*proofs.values()):shutil.copy2(path,root/'preflight'/path.name)
    sources=list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))+list((SOURCE_ROOT/'experiments/deep_regularization').glob('*.py'))
    sources += [SOURCE_ROOT/PROTOCOL,SOURCE_ROOT/'pyproject.toml',SOURCE_ROOT/'tests/study/test_xor_mechanism.py']
    for path in sources:
        target=root/'source_snapshot'/path.relative_to(SOURCE_ROOT)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    import lassonet
    package=Path(lassonet.__file__).parent
    for path in package.rglob('*.py'):
        target=root/'source_snapshot/vendor/lassonet'/path.relative_to(package)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    dist=importlib.metadata.distribution('lassonet')
    for m in dist.files or []:
        if m.name.upper().startswith(('LICENSE','COPYING')):shutil.copy2(dist.locate_file(m),root/'source_snapshot/vendor/lassonet'/m.name)
    p=dict(study_id=STUDY_ID,development=development,confirmation=fresh,stage1_jobs=stage1_jobs(development),
        runtime=common.runtime_identity(),execution_target='local',budget_seconds=43200,training_deadline_seconds=42600,
        timing=estimates,reused_evaluations=0,planned_maximum_fits=70,authorization='User approved staged plan and 10-12 hours; no automatic retry or extension.')
    write_json(root/'study.json',p)
    write_json(root/'freeze.json',dict(files=inventory(root)))
    freeze=common.sha(root/'freeze.json')
    write_json(root/'run_status.json',dict(status='prepared',completed_jobs=0,total_jobs=14,planned_maximum_fits=70,freeze_sha256=freeze))
    return dict(root=str(root),freeze_sha256=freeze,frozen_files=len(base.read(root/'freeze.json')['files']),initial_fits=14,conditional_maximum=70)


def numerical_hashes():
    return {p.name:common.sha(p) for p in (SOURCE_ROOT/'experiments/deep_regularization').glob('xor_mechanism*.py')}


PARENT_FREEZE='60a9802fb3386e1a33b61c18fe8f3918215d1c2d95d66c74419b04e8d240ef06'
ORIGINAL_START=1795514922.335447


def continuation_proof(parent):
    if common.sha(parent/'freeze.json')!=PARENT_FREEZE:raise ValueError('Wrong stopped parent freeze')
    for name,digest in base.read(parent/'freeze.json')['files'].items():
        if common.sha(parent/name)!=digest:raise ValueError('Frozen parent changed')
    state=base.read(parent/'run_status.json');receipt=base.read(parent/'budget_supervisor.json')
    jid='xor512_i1_L_native'
    if (state['status']!='stopped_failure' or state['completed_jobs']!=0 or state['current_job']!=jid
        or state['phase']!='controller_audit' or receipt['exit_code']!=1 or receipt['started_wall']!=ORIGINAL_START
        or list((parent/'accepted').iterdir()) or {d.name for d in (parent/'jobs').iterdir()}!={jid}
        or (parent/'controller.lock').exists() or (parent/'budget_supervisor.lock').exists()):
        raise ValueError('Expected exactly one trained, unaccepted fit and exited supervisor')
    return dict(parent_root=str(parent),parent_freeze_sha256=PARENT_FREEZE,files=inventory(parent),
                preserved_ids=[jid],original_start_wall=ORIGINAL_START,hard_deadline_wall=ORIGINAL_START+43200)


def prepare_continuation(root,parent,verification):
    if root.exists() or root.is_relative_to(parent):raise FileExistsError('Separate unstarted root required')
    checked,proofs=common.validate_verification(verification,'local')
    proof=continuation_proof(parent);p=base.read(parent/'study.json')
    validate_job(parent,p['stage1_jobs'][0],replay=True)
    # Every numerical dependency is identical; only the controller/validator
    # changes. Timing is retained with that explicit source-identity bridge.
    numerical={name:digest for name,digest in checked['source_hashes'].items()
        if name.endswith('.py') and name!='experiments/deep_regularization/xor_mechanism_study.py'}
    for name,digest in numerical.items():
        if common.sha(parent/'source_snapshot'/name)!=digest:raise ValueError(f'Numerical source changed: {name}')
    if time.time()+sum(fit_estimate(j,p) for j in p['stage1_jobs'][1:])+120>=ORIGINAL_START+42600:
        raise TimeoutError('Remaining first stage cannot fit original deadline')
    root.mkdir(parents=True)
    for folder in ('inputs','source_snapshot'):
        shutil.copytree(parent/folder,root/folder)
    for name in ('jobs','accepted','logs','figures','decisions','preflight'):(root/name).mkdir()
    for jid in proof['preserved_ids']:shutil.copytree(parent/'jobs'/jid,root/'jobs'/jid)
    for name in ('experiments/deep_regularization/xor_mechanism_study.py','tests/study/test_xor_mechanism.py',
                 'docs/plans/PLAN_20261124_XOR_MECHANISM_CONTINUATION_V1.md'):
        path=SOURCE_ROOT/name;target=root/'source_snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    for path in (Path(verification),*proofs.values()):shutil.copy2(path,root/'preflight'/path.name)
    shutil.copy2(parent/'preflight/timing.json',root/'preflight/timing.json')
    proof['numerical_sources']=numerical
    write_json(root/'parent_evidence.json',proof)
    p.update(continuation=True,reused_evaluations=1,execution_id='xor_mechanism_20261124_continuation_v1',
        original_start_wall=ORIGINAL_START,hard_deadline_wall=ORIGINAL_START+43200,
        preserved_ids=proof['preserved_ids'],parent_root=str(parent),
        authorization='Finish the authorized unstarted scope after validator-only repair; no repeated training or clock reset.')
    write_json(root/'study.json',p)
    if inventory(parent)!=proof['files']:raise ValueError('Parent changed during preparation')
    write_json(root/'freeze.json',dict(files=inventory(root)))
    freeze=common.sha(root/'freeze.json')
    write_json(root/'run_status.json',dict(status='prepared',completed_jobs=0,preserved_jobs=1,total_jobs=14,
        planned_maximum_fits=70,freeze_sha256=freeze))
    return dict(root=str(root),freeze_sha256=freeze,frozen_files=len(base.read(root/'freeze.json')['files']),
        preserved_jobs=1,remaining_first_stage_jobs=13,hard_deadline_wall=ORIGINAL_START+43200)


def verify(root,expected):
    if common.sha(root/'freeze.json')!=expected:raise ValueError('Freeze differs')
    for name,digest in base.read(root/'freeze.json')['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or common.sha(path)!=digest:raise ValueError(f'Frozen file changed {name}')
    p=base.read(root/'study.json')
    if (p['study_id']!=STUDY_ID or p['budget_seconds']!=43200 or p['training_deadline_seconds']!=42600
        or p['development']!=development_records() or p['stage1_jobs']!=stage1_jobs(p['development'])
        or p['reused_evaluations']!=(1 if p.get('continuation') else 0) or len(p['confirmation'])!=10):raise ValueError('Design differs')
    if p.get('continuation'):
        proof=base.read(root/'parent_evidence.json');parent=Path(p['parent_root'])
        actual=continuation_proof(parent)
        if any(proof[k]!=v for k,v in actual.items()):raise ValueError('Preserved parent differs')
        if (p['preserved_ids']!=actual['preserved_ids'] or p['original_start_wall']!=ORIGINAL_START
            or p['hard_deadline_wall']!=ORIGINAL_START+43200):raise ValueError('Original deadline/identity differs')
        for name,digest in proof['numerical_sources'].items():
            if common.sha(root/'source_snapshot'/name)!=digest:raise ValueError('Numerical source changed')
        for jid in p['preserved_ids']:
            if inventory(root/'jobs'/jid)!=inventory(parent/'jobs'/jid):raise ValueError('Preserved fit changed')
    return p


def fit_estimate(job,p):
    estimates=p['timing']['estimates']
    if job.get('joint_algorithm')=='ratio_descent':key='ratio_descent'
    elif job['method']=='lassonet' and job['delivery']=='scalar_split':key='lasso_split'
    elif job['method']=='lassonet':key='lasso_native'
    else:key='current'
    return estimates[key]*1.25+30


def report(root,p,status,executed,rows,decisions,*,write=True):
    pairs=[]
    lookup={(r['instance'],r['arm']):r for r in rows}
    contrasts=[('O_absolute','O_native','signed-coordinate bridge'),('O_scalar_direct','O_absolute','parameterization'),
               ('O_scalar_direct_raw','O_absolute_raw','parameterization raw')]
    contrasts += [(a,'L_native','penalty within common projected update') for a in RATIO_PRIORITY]
    d1=decisions.get('stage1',{})
    if d1.get('branch')=='lassonet':
        chain=(d1['candidate'],'L_ratio_one','L_ratio_one_affine','L_ratio_one_affine_adam','L_ratio_one_affine_adam_square')
        contrasts += [(chain[i],chain[i-1],'progressive') for i in range(1,len(chain))]
    final=decisions.get('selection',{})
    if final.get('candidate'):contrasts.append((final['candidate'],final['withdrawal'],'withdrawal'))
    contrasts += [('C_candidate','O_native','confirmation rescue'),('C_candidate','L_native','confirmation reference'),('C_candidate','C_withdrawal','confirmation withdrawal')]
    for a,b,label in contrasts:
        for instance in sorted({r['instance'] for r in rows}):
            x,y=lookup.get((instance,a)),lookup.get((instance,b))
            if not x or not y:continue
            x,y=x['evaluation'],y['evaluation']
            pairs.append(dict(instance=instance,arm=a,control=b,contrast=label,delta=x['recall_at_k']-y['recall_at_k'],
                lower=x['recall_at_k_lower']-y['recall_at_k_upper'],upper=x['recall_at_k_upper']-y['recall_at_k_lower']))
    interactions=[]
    factorials=[('O_scalar_direct_raw','O_absolute_raw','O_scalar_direct','O_absolute')]
    if d1.get('branch')=='lassonet':factorials.append(('L_ratio_one_affine','L_ratio_one','L_ratio_affine',d1['candidate']))
    for cells in factorials:
        for i in (1,2):
            rr=[lookup.get((i,a)) for a in cells]
            if all(rr):
                weights=(1,-1,-1,1)
                interactions.append(dict(instance=i,arms=list(cells),effect=sum(w*r['evaluation']['recall_at_k'] for w,r in zip(weights,rr)),
                    lower=sum(w*r['evaluation']['recall_at_k_lower' if w>0 else 'recall_at_k_upper'] for w,r in zip(weights,rr)),
                    upper=sum(w*r['evaluation']['recall_at_k_upper' if w>0 else 'recall_at_k_lower'] for w,r in zip(weights,rr))))
    summary=dict(study_id=STUDY_ID,status=status,completed_jobs=len(rows),preserved_jobs=len(p.get('preserved_ids',[])),rows=rows,paired_differences=pairs,
                 interactions=interactions,decisions=decisions,executed_jobs=executed,objective='Recall@2 only')
    if not write:return summary
    write_json(root/'summary.json',summary)
    fit_label=(f'{len(rows)} unique fits: one preserved training and {len(rows)-1} additional fits; no older-study outcomes.'
        if p.get('continuation') else f'{len(rows)} new fits; zero reused outcomes.')
    lines=['# XOR512 mechanism study','',f'Status: **{status}**. {fit_label}',
        '', 'Development: two previously observed datasets. Conditional confirmation: five new datasets, two paired training seeds each.',
        'Current-family primary: final nonzero norm. LassoNet-family primary: first removal. Secondary norms remain separate.',
        '', '## Primary recovery', '', '| Phase | Instance | Arm | Recall@2 [tie bounds] | Final norm | Last nonempty |', '|---|---:|---|---:|---:|---:|']
    for r in rows:
        cell=lambda e:f'{e["recall_at_k"]:.0%} [{e["recall_at_k_lower"]:.0%}, {e["recall_at_k_upper"]:.0%}]'
        lines.append(f'| {r["cohort"]} | {r["instance"]} | {r["arm"]} | {cell(r["evaluation"])} | {cell(r["final_norm"])} | {cell(r["last_nonempty_norm"])} |')
    lines+=['','## Frozen branch decisions','','```json',json.dumps(decisions,indent=2),'```','',
        'All branch rules preceded outcomes. No confirmation support was used to choose a candidate. A stage not admitted is untested, not a negative result.',
        '', '## Paired differences','','| Contrast | Instance | Arm minus control | Recall@2 difference [bounds], pp |','|---|---:|---|---:|']
    for r in pairs:lines.append(f'| {r["contrast"]} | {r["instance"]} | {r["arm"]} - {r["control"]} | {100*r["delta"]:+.0f} [{100*r["lower"]:+.0f}, {100*r["upper"]:+.0f}] |')
    lines+=['','RatioNorm joint updates are finite majorization-tested descent, not exact/global proximal solves. L1 is a diagnostic/reference; no standalone L1 is added to the RatioNorm objective.',
        'The magnitude/direct comparison isolates parameterization within a common norm-coordinate scalar split; the signed-coordinate bridge is separate.',
        'Equal supervised updates/examples do not imply equal proximal work, FLOPs or wall time. Tied first-removal scores do not establish recovery.',
        'A successful multi-component LassoNet-family RatioNorm hybrid is not automatically the smallest modification of the original current method.',
        'No default promotion or general law follows from development inputs or five confirmation datasets.', '', '![Primary recovery](figures/recall.png)']
    (root/'SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dev=[r for r in rows if r['cohort']=='development'];arms=list(dict.fromkeys(r['arm'] for r in dev))
    fig,ax=plt.subplots(figsize=(max(9,.6*len(arms)),5))
    for i,offset,color in ((1,-.13,'#1f77b4'),(2,.13,'#e37722')):
        for n,a in enumerate(arms):
            row=lookup.get((i,a))
            if row:
                ev=row['evaluation'];ax.plot([n+offset]*2,[ev['recall_at_k_lower'],ev['recall_at_k_upper']],color=color,lw=3)
                ax.scatter(n+offset,ev['recall_at_k'],color=color,label=f'instance {i}' if n==0 else None)
    ax.set_xticks(range(len(arms)),arms,rotation=45,ha='right');ax.set_ylim(-.05,1.05);ax.set_ylabel('Primary Recall@2')
    ax.set_title('Development recovery; vertical lines show exact-score tie bounds');ax.legend();fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(root/'figures'/f'recall.{ext}',dpi=180)
    plt.close(fig)
    return summary


def run(root,expected):
    entry=Path(__file__).resolve()
    if not entry.is_relative_to(root/'source_snapshot'):raise RuntimeError('Frozen controller required')
    if not budget.is_coordinator(root,expected):
        initial=verify(root,expected)
        if initial.get('continuation'):
            code=budget.supervise([sys.executable,'-B',str(entry),'run','--root',str(root),'--freeze',expected],
                root,expected,43200,hard_deadline_wall=initial['hard_deadline_wall'])
            if code:raise RuntimeError(f'Supervised continuation stopped with exit {code}; no retry')
            return
        return budget.launch_entrypoint(root,expected,entry,43200)
    p=verify(root,expected)
    preserved=p.get('preserved_ids',[])
    if (base.read(root/'run_status.json')['status']!='prepared' or list((root/'accepted').iterdir())
        or {d.name for d in (root/'jobs').iterdir()}!=set(preserved)):raise RuntimeError('No retry/resume')
    started=p['original_start_wall'] if p.get('continuation') else float(os.environ[budget.START]);deadline=started+42600
    lock=root/'controller.lock'
    with lock.open('x') as f:json.dump(dict(pid=os.getpid(),freeze_sha256=expected),f)
    state=dict(status='running',controller_pid=os.getpid(),worker_pid=None,freeze_sha256=expected,
               completed_jobs=0,total_jobs=14,planned_maximum_fits=70,started_wall=started,work_deadline_wall=deadline)
    executed=[];rows=[];decisions={};child=None;awake=False
    def save():
        state.update(updated_utc=common.utc(),elapsed_seconds=time.time()-started)
        write_json(root/'run_status.json',state)
    def admit(jobs):return time.time()+sum(fit_estimate(j,p) for j in jobs)+120 < deadline
    def launch(jobs):
        nonlocal child
        if not admit(jobs):return False
        write_json(root/'execution_plan.json',executed+jobs)
        state['total_jobs']=len(executed)+len(jobs)
        for job in jobs:
            if time.time()>=deadline-60:raise TimeoutError('Frozen work deadline reserve')
            state.update(current_job=job['job_id'],phase='training_and_worker_audit');save()
            env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
            with (root/'logs'/f'{job["job_id"]}.txt').open('w',encoding='utf-8') as log:
                child=subprocess.Popen([sys.executable,'-B',str(entry),'worker','--root',str(root),'--freeze',expected,
                    '--job',job['job_id'],'--deadline',str(deadline)],cwd=root/'source_snapshot',env=env,stdout=log,stderr=subprocess.STDOUT)
                state['worker_pid']=child.pid;save()
                code=child.wait(timeout=max(1,deadline-time.time()))
            if code:raise RuntimeError(f'Worker {job["job_id"]} exited {code}; no retry')
            state.update(phase='controller_audit',worker_pid=None);save()
            row=validate_job(root,job)
            if time.time()>=deadline:raise TimeoutError('Controller audit exceeded deadline')
            write_json(root/'accepted'/f'{job["job_id"]}.json',dict(job_id=job['job_id'],freeze_sha256=expected,
                completion_sha256=common.sha(root/'jobs'/job['job_id']/'completion.json')))
            executed.append(job);rows.append(row);state['completed_jobs']=len(rows);save()
        return True
    try:
        if common.runtime_identity()!=p['runtime']:raise ValueError('Runtime differs')
        awake=common.acquire_keep_awake(p)
        for job in p['stage1_jobs'][:len(preserved)]:
            if job['job_id'] not in preserved:raise ValueError('Preserved prefix differs')
            row=validate_job(root,job,replay=True)
            write_json(root/'accepted'/f'{job["job_id"]}.json',dict(job_id=job['job_id'],freeze_sha256=expected,
                completion_sha256=common.sha(root/'jobs'/job['job_id']/'completion.json')))
            executed.append(job);rows.append(row);state['completed_jobs']=len(rows);save()
        if not launch(p['stage1_jobs'][len(preserved):]):raise TimeoutError('Stage1 does not fit remaining budget')
        decisions['stage1']=choose_stage1(rows);write_json(root/'decisions/stage1.json',decisions['stage1'])
        second=second_jobs(p['development'],decisions['stage1'])
        if second and not launch(second):
            decisions['confirmation']=dict(admitted=False,reason='Stage2 budget admission failed')
        else:
            final=choose_final(rows,decisions['stage1']);decisions['selection']=final
            withdraw=withdrawal_jobs(p['development'],final,executed)
            if withdraw and not launch(withdraw):
                decisions['confirmation']=dict(admitted=False,reason='Withdrawal budget admission failed')
            else:
                fresh=confirmation_jobs(p['confirmation'],final,executed)
                seal=dict(selection=final,candidate_jobs=fresh,development_completions={j['job_id']:common.sha(root/'jobs'/j['job_id']/'completion.json') for j in executed})
                write_json(root/'decisions/selection_freeze.json',seal)
                if not fresh:
                    decisions['confirmation']=dict(admitted=False,reason='No qualifying development candidate')
                else:
                    decisions['confirmation']=dict(admitted=False,selection_sha256=common.sha(root/'decisions/selection_freeze.json'),
                        admitted_replicates=[],planned_fits=40,reason='Budget admission pending')
                    for replicate in (1,2):
                        panel=[j for j in fresh if j['replicate']==replicate]
                        if not admit(panel):
                            decisions['confirmation']['reason']='Next balanced twenty-fit seed panel exceeds remaining runtime'
                            break
                        decisions['confirmation']['admitted']=True
                        decisions['confirmation']['admitted_replicates'].append(replicate)
                        decisions['confirmation']['reason']='Admitted by runtime only; candidate unchanged'
                        write_json(root/'decisions/confirmation.json',decisions['confirmation'])
                        if not launch(panel):
                            decisions['confirmation']['admitted_replicates'].remove(replicate)
                            decisions['confirmation']['admitted']=bool(decisions['confirmation']['admitted_replicates'])
                            decisions['confirmation']['reason']='Budget admission expired before seed panel launch'
                            break
                    write_json(root/'decisions/confirmation.json',decisions['confirmation'])
        write_json(root/'decisions/final.json',decisions)
        state.update(phase='reporting',current_job=None,worker_pid=None);save()
        reps=decisions.get('confirmation',{}).get('admitted_replicates',[])
        terminal='complete' if reps==[1,2] else 'complete_partial_confirmation' if reps==[1] else 'complete_development'
        report(root,p,terminal,executed,rows,decisions)
        verify(root,expected)
        write_json(root/'completion.json',dict(status=terminal,freeze_sha256=expected,completed_jobs=len(rows),
            completed_utc=common.utc(),files=output_inventory(root)))
        verify_completion(root,expected)
        state.update(status=terminal,phase='complete',current_job=None)
    except BaseException as error:
        if os.name!='nt':stop_owned_child(child)
        state.update(status='stopped_budget' if isinstance(error,(TimeoutError,subprocess.TimeoutExpired)) else 'stopped_failure',
                     error=str(error),traceback=traceback.format_exc(),worker_pid=None)
        write_json(root/'controller_failure.json',state)
        raise
    finally:
        common.release_keep_awake(awake);save();lock.unlink(missing_ok=True)


def output_inventory(root):
    files={}
    for folder in ('jobs','accepted','figures','decisions'):
        files.update({f'{folder}/{k}':v for k,v in inventory(root/folder).items()})
    for name in ('summary.json','SUMMARY.md','execution_plan.json'):files[name]=common.sha(root/name)
    return files


def accepted_development(root,jobs,expected):
    rows=[]
    for j in jobs:
        d=root/'jobs'/j['job_id'];c=base.read(d/'completion.json')
        receipt=base.read(root/'accepted'/f'{j["job_id"]}.json')
        if receipt!=dict(job_id=j['job_id'],freeze_sha256=expected,completion_sha256=common.sha(d/'completion.json')):
            raise ValueError('Stage prerequisite receipt differs')
        if common.sha(d/'result.json')!=c['files']['result.json']:raise ValueError('Stage prerequisite outcome differs')
        rows.append(dict(arm=j['arm'],instance=j['instance'],evaluation=base.read(d/'result.json')['evaluation']))
    return rows


def validate_scheduled_job(root,p,job,expected):
    """Reject mutable execution-plan changes before any dependent training."""
    first=p['stage1_jobs']
    if job['stage']==1:
        if job not in first:raise ValueError('Unregistered stage1 job')
        return
    rows=accepted_development(root,first,expected)
    d=choose_stage1(rows)
    if base.read(root/'decisions/stage1.json')!=d:raise ValueError('Stage decision differs')
    second=second_jobs(p['development'],d)
    if job['stage']==2 and job in second:return
    rows+=accepted_development(root,second,expected)
    final=choose_final(rows,d)
    withdraw=withdrawal_jobs(p['development'],final,first+second)
    if job['stage']==2:
        if job not in withdraw:raise ValueError('Unregistered withdrawal job')
        return
    accepted_development(root,withdraw,expected)
    fresh=confirmation_jobs(p['confirmation'],final,first+second+withdraw)
    seal=base.read(root/'decisions/selection_freeze.json')
    admission=base.read(root/'decisions/confirmation.json')
    if (job['stage']!=3 or job not in fresh or seal['selection']!=final or seal['candidate_jobs']!=fresh
        or not admission['admitted'] or job['replicate'] not in admission['admitted_replicates']
        or admission['admitted_replicates'] not in ([1],[1,2])
        or admission['selection_sha256']!=common.sha(root/'decisions/selection_freeze.json')):
        raise ValueError('Confirmation not authorized by frozen branch rules')


def verify_completion(root,expected):
    p=verify(root,expected);c=base.read(root/'completion.json');s=base.read(root/'summary.json')
    if c['freeze_sha256']!=expected or c['files']!=output_inventory(root):raise ValueError('Completion/output hash mismatch')
    jobs=s['executed_jobs']
    if len(jobs)!=c['completed_jobs'] or len(jobs)!=len({j['job_id'] for j in jobs}):raise ValueError('Duplicate/missing identities')
    if jobs!=base.read(root/'execution_plan.json'):raise ValueError('Execution differs')
    rows=[validate_job(root,j) for j in jobs]
    if rows!=s['rows']:raise ValueError('Report rows differ')
    if report(root,p,s['status'],jobs,rows,s['decisions'],write=False)!=s:raise ValueError('Report contrasts differ')
    d=s['decisions']
    expected_jobs=p['stage1_jobs']
    dev=[r for r in rows if r['cohort']=='development']
    if d['stage1']!=choose_stage1(dev):raise ValueError('Stage1 decision differs')
    second=second_jobs(p['development'],d['stage1'])
    if len(jobs)>len(expected_jobs):expected_jobs+=second
    if 'selection' in d:
        if d['selection']!=choose_final(dev,d['stage1']):raise ValueError('Final selection differs')
        withdrawal=withdrawal_jobs(p['development'],d['selection'],expected_jobs)
        if len(jobs)>len(expected_jobs):expected_jobs+=withdrawal
        if d.get('confirmation',{}).get('admitted'):
            fresh=confirmation_jobs(p['confirmation'],d['selection'],expected_jobs)
            seal=base.read(root/'decisions/selection_freeze.json')
            if seal['candidate_jobs']!=fresh or common.sha(root/'decisions/selection_freeze.json')!=d['confirmation']['selection_sha256']:raise ValueError('Confirmation selection seal differs')
            reps=d['confirmation']['admitted_replicates']
            if reps not in ([1],[1,2]):raise ValueError('Invalid confirmation panels')
            expected_jobs += [j for rep in reps for j in fresh if j['replicate']==rep]
    if jobs!=expected_jobs:raise ValueError('Unexpected branch execution')
    for j in jobs:
        if base.read(root/'accepted'/f'{j["job_id"]}.json')!=dict(job_id=j['job_id'],freeze_sha256=expected,completion_sha256=common.sha(root/'jobs'/j['job_id']/'completion.json')):raise ValueError('Acceptance mismatch')
    if {p.stem for p in (root/'accepted').glob('*.json')}!={j['job_id'] for j in jobs}:raise ValueError('Extra acceptance')
    return dict(status='verified',completed_jobs=len(jobs),confirmation_fits=sum(j['stage']==3 for j in jobs),
        frozen_files=len(base.read(root/'freeze.json')['files']),output_hashes=len(c['files']))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=('prepare','prepare-continuation','run','worker','verify'))
    ap.add_argument('--root',type=Path,required=True);ap.add_argument('--freeze');ap.add_argument('--verification',type=Path)
    ap.add_argument('--timing',type=Path);ap.add_argument('--job');ap.add_argument('--deadline',type=float);ap.add_argument('--parent',type=Path)
    args=ap.parse_args();root=args.root.resolve()
    if args.action=='prepare':print(json.dumps(prepare(root,args.verification,args.timing)))
    elif args.action=='prepare-continuation':print(json.dumps(prepare_continuation(root,args.parent.resolve(),args.verification)))
    elif args.action=='run':run(root,args.freeze)
    elif args.action=='verify':print(json.dumps(verify_completion(root,args.freeze)))
    else:
        p=verify(root,args.freeze);state=base.read(root/'run_status.json')
        if not Path(__file__).resolve().is_relative_to(root/'source_snapshot') or state['status']!='running' or state['current_job']!=args.job:raise RuntimeError('Matching frozen controller required')
        job=next(j for j in base.read(root/'execution_plan.json') if j['job_id']==args.job)
        validate_scheduled_job(root,p,job,args.freeze)
        worker.run_job(root/'inputs'/job['input'],root/'jobs'/job['job_id'],job,args.deadline)


if __name__=='__main__':main()
