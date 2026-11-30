"""Preserve 15 completed fits and finish the 35 unstarted structural identities."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

SOURCE_ROOT=Path(__file__).resolve().parents[2]
for path in (SOURCE_ROOT,SOURCE_ROOT/'src',SOURCE_ROOT/'vendor'):sys.path.insert(0,str(path))
from experiments.deep_regularization import xor_structural_study as original
from experiments.deep_regularization import budget_supervisor as budget
from experiments.deep_regularization.round2_study import stop_owned_child
from experiments.deep_regularization.xor_structural_study import base,common,worker,write_json

STUDY_ID='xor_structural_20261123_continuation_v1'
PROTOCOL='docs/plans/PLAN_20261123_XOR_STRUCTURAL_CONTINUATION_V1.md'
PARENT_FREEZE='57e637f1d3d7c450bb24167ede03be357a579b37a35ded11d1f070e51fb00cad'
ORIGINAL_START=1795419364.429871
WORK_DEADLINE=ORIGINAL_START+42600
HARD_DEADLINE=ORIGINAL_START+43200
REUSED_IDS=[j['job_id'] for j in original.jobs_from_records(original.records())[:15]]
NEW_IDS=[j['job_id'] for j in original.jobs_from_records(original.records())[15:]]


def inventory(root):
    return {p.relative_to(root).as_posix():common.sha(p) for p in sorted(root.rglob('*')) if p.is_file()}


def check_parent_layout(parent,p):
    s=base.read(parent/'run_status.json')
    if (s['status']!='stopped_failure' or s['completed_jobs']!=14
        or s['current_job']!=REUSED_IDS[-1] or s['freeze_sha256']!=PARENT_FREEZE
        or {d.name for d in (parent/'jobs').iterdir()}!=set(REUSED_IDS)
        or {f.stem for f in (parent/'accepted').glob('*.json')}!=set(REUSED_IDS[:-1])
        or (parent/'controller.lock').exists() or (parent/'budget_supervisor.lock').exists()
        or (parent/'completion.json').exists()
        or [j['job_id'] for j in p['jobs']]!=REUSED_IDS+NEW_IDS):
        raise ValueError('Expected 14 accepted, one complete unaccepted and 35 unstarted identities')
    receipt=base.read(parent/'budget_supervisor.json')
    if receipt['status']!='exited' or receipt['exit_code']!=1 or receipt['started_wall']!=ORIGINAL_START:
        raise ValueError('Original supervisor identity differs')
    return s


def stage_ready(root,jobs,job):
    if job['stage']==2:
        ids=[j['job_id'] for j in jobs if j['stage']==1]
        if len(ids)!=36 or any(not (root/'accepted'/f'{i}.json').exists() for i in ids):
            raise RuntimeError('All 36 Stage 1 identities must be accepted before Stage 2')


def prepare(root,parent,verification):
    if root.exists() or root.is_relative_to(parent):raise FileExistsError('Separate unstarted root required')
    checked,proofs=common.validate_verification(verification,'local')
    pp=original.verify(parent,PARENT_FREEZE);state=check_parent_layout(parent,pp)
    before=inventory(parent)
    audit=SOURCE_ROOT/'results/analyses/xor_structural_audit_20261123_v1'
    if before!=base.read(audit/'parent_inventory.json'):raise ValueError('Audited parent changed')
    numerical=[p for p in (SOURCE_ROOT/'src/deep_regularization').rglob('*.py')]
    numerical += [SOURCE_ROOT/'experiments/deep_regularization'/name for name in
        ('xor_structural_worker.py','xor_components_worker.py','xor_update_worker.py','xor_hierarchy.py',
         'lassonet_zero_norm.py','current_method.py','adaptive_worker.py','lassonet_reference.py')]
    identity={p.relative_to(SOURCE_ROOT).as_posix():common.sha(p) for p in numerical}
    for name,digest in identity.items():
        if common.sha(parent/'source_snapshot'/name)!=digest:raise ValueError(f'Numerical source changed: {name}')
    for j in pp['jobs'][:15]:
        original.validate_job(parent,j)
        if j['job_id']!=REUSED_IDS[-1]:
            assert base.read(parent/'accepted'/f'{j["job_id"]}.json')==dict(job_id=j['job_id'],
                freeze_sha256=PARENT_FREEZE,completion_sha256=common.sha(parent/'jobs'/j['job_id']/'completion.json'))
    t=base.read(parent/'preflight/timing_checked.json')
    estimates={r['arm']:r['full_fit_estimate_seconds'] for r in t['rows']}
    estimate=sum(estimates[j['arm']] for j in pp['jobs'][15:])*1.2+1200
    if time.time()+estimate>=WORK_DEADLINE:raise TimeoutError('Remaining fixed design estimate exceeds original work deadline')
    root.mkdir(parents=True)
    for name in ('source_snapshot','jobs','accepted','logs','figures','preflight'):(root/name).mkdir()
    shutil.copytree(parent/'inputs',root/'inputs')
    for jid in REUSED_IDS:shutil.copytree(parent/'jobs'/jid,root/'jobs'/jid)
    for f in (Path(verification),*proofs.values()):shutil.copy2(f,root/'preflight'/f.name)
    for name in ('audit.json','parent_inventory.json','validation_fix.diff'):
        shutil.copy2(audit/name,root/'preflight'/name)
    shutil.copy2(parent/'preflight/timing_checked.json',root/'preflight/timing_checked.json')
    sources=list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))+list((SOURCE_ROOT/'experiments/deep_regularization').glob('*.py'))
    sources += [SOURCE_ROOT/PROTOCOL,SOURCE_ROOT/original.PROTOCOL,SOURCE_ROOT/'pyproject.toml']
    sources += [SOURCE_ROOT/'tests/study'/n for n in ('test_xor_structural.py','test_xor_structural_continuation.py','test_budget_supervisor.py')]
    for path in sources:
        name=path.relative_to(SOURCE_ROOT).as_posix()
        mapping=checked['test_hashes'] if name.startswith('tests/') else checked['source_hashes']
        if path.suffix=='.py' and mapping.get(name)!=common.sha(path):raise ValueError(f'Unchecked source: {name}')
        target=root/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    shutil.copytree(parent/'source_snapshot/vendor',root/'source_snapshot/vendor')
    if inventory(parent)!=before:raise ValueError('Parent changed during preparation')
    write_json(root/'parent_evidence.json',dict(files=before,numerical_identity=identity,state=state,
        original_accepted_ids=REUSED_IDS[:-1],newly_revalidated_id=REUSED_IDS[-1]))
    p=dict(study_id=STUDY_ID,jobs=pp['jobs'],reused_ids=REUSED_IDS,new_ids=NEW_IDS,
        parent_root=str(parent),parent_freeze_sha256=PARENT_FREEZE,runtime=common.runtime_identity(),execution_target='local',
        original_start_wall=ORIGINAL_START,work_deadline_wall=WORK_DEADLINE,hard_deadline_wall=HARD_DEADLINE,
        budget_seconds=43200,remaining_estimate_with_reserves_seconds=estimate,
        reused_evaluations=15,new_trainings=35,total_evaluations=50,
        authorization='User requested completion after the validation-only stoppage; no repeated training.',
        objective='Recall@2 only; original 50 identities and progressive order unchanged')
    write_json(root/'study.json',p)
    write_json(root/'freeze.json',dict(files=inventory(root)))
    freeze=common.sha(root/'freeze.json')
    write_json(root/'run_status.json',dict(status='prepared',completed_jobs=0,reused_jobs=15,
        new_completed_jobs=0,total_jobs=50,new_total_jobs=35,freeze_sha256=freeze))
    return dict(freeze_sha256=freeze,frozen_files=len(base.read(root/'freeze.json')['files']),
        reused_jobs=15,new_jobs=35,estimated_remaining_seconds=estimate,hard_deadline_wall=HARD_DEADLINE)


def verify(root,expected):
    if common.sha(root/'freeze.json')!=expected:raise ValueError('Continuation freeze differs')
    for name,digest in base.read(root/'freeze.json')['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or common.sha(path)!=digest:raise ValueError(f'Frozen file changed: {name}')
    p=base.read(root/'study.json');parent=Path(p['parent_root']);proof=base.read(root/'parent_evidence.json')
    pp=base.read(parent/'study.json');check_parent_layout(parent,pp)
    if common.sha(parent/'freeze.json')!=PARENT_FREEZE or inventory(parent)!=proof['files']:raise ValueError('Preserved parent changed')
    if (p['study_id']!=STUDY_ID or p['jobs']!=pp['jobs'] or p['jobs']!=original.jobs_from_records(original.records())
        or p['reused_ids']!=REUSED_IDS or p['new_ids']!=NEW_IDS or p['reused_evaluations']!=15
        or p['new_trainings']!=35 or p['total_evaluations']!=50 or p['budget_seconds']!=43200
        or p['original_start_wall']!=ORIGINAL_START or p['work_deadline_wall']!=WORK_DEADLINE
        or p['hard_deadline_wall']!=HARD_DEADLINE or p['parent_freeze_sha256']!=PARENT_FREEZE
        or p['execution_target']!='local'):
        raise ValueError('Continuation design or absolute budget changed')
    for name,digest in proof['numerical_identity'].items():
        if common.sha(root/'source_snapshot'/name)!=digest:raise ValueError('Numerical source changed')
    for jid in REUSED_IDS:
        if inventory(root/'jobs'/jid)!=inventory(parent/'jobs'/jid):raise ValueError('Copied completed fit changed')
    return p


def summary(root,p,status):
    s=original.summary(root,p,status)
    reused=sum(r['job_id'] in REUSED_IDS for r in s['rows'])
    s.update(study_id=STUDY_ID,new_jobs=len(s['rows'])-reused,reused_jobs=reused,
             total_evaluations=len(s['rows']),unique_trainings_in_round=len(s['rows']))
    return s


def report(root,p,status):
    original.report(root,p,status)
    s=summary(root,p,status);write_json(root/'summary.json',s)
    path=root/'SUMMARY.md';text=path.read_text(encoding='utf-8')
    text=text.replace(f'Status: **{status}**. {len(s["rows"])}/50 newly trained fits; no reused outcomes.',
        f'Status: **{status}**. {len(s["rows"])}/50 evaluations: {s["new_jobs"]}/35 newly trained here '
        f'+ {s["reused_jobs"]}/15 preserved from the stopped parent. No older-study outcomes.')
    text+='\nThe original parent remains unchanged: 14 originally accepted fits plus one completed fit revalidated after a CPU/CUDA initialization-audit repair. '
    text+='Training code, identities and outcomes are unchanged; there are 50 unique trainings across this round. '
    text+='The continuation is bounded by the original November 24 03:36:04 Asia/Shanghai deadline.\n'
    path.write_text(text,encoding='utf-8');return s


def verify_completion(root,expected):
    p=verify(root,expected);c=base.read(root/'completion.json')
    if (c['freeze_sha256']!=expected or c['completed_jobs']!=50 or c['new_completed_jobs']!=35
        or c['reused_jobs']!=15):raise ValueError('Incomplete continuation')
    actual={q.relative_to(root).as_posix() for folder in ('jobs','accepted','figures') for q in (root/folder).rglob('*') if q.is_file()}|{'summary.json','SUMMARY.md'}
    if set(c['files'])!=actual:raise ValueError('Output inventory differs')
    for name,digest in c['files'].items():
        if common.sha(root/name)!=digest:raise ValueError(f'Output changed: {name}')
    figures={f'figures/{n}.{e}' for n in ('singles','progressive','readouts','lasso_ranks','ours_ranks') for e in ('png','pdf')}
    if not figures.issubset(actual):raise ValueError('Missing declared figure')
    s=summary(root,p,'complete')
    if (s!=base.read(root/'summary.json') or s['new_jobs']!=35 or s['reused_jobs']!=15
        or len(s['paired_differences'])!=66 or len(s['interactions'])!=4):raise ValueError('Summary differs')
    traces=original.trajectories(root,p,s)
    if len(traces)!=120000 or traces!=base.read(root/'figures/trajectories.json'):raise ValueError('Trajectory rows differ')
    return dict(status='verified',new_jobs=35,reused_jobs=15,total_evaluations=50,paired_contrasts=66,
        interactions=4,trajectory_rows=len(traces),frozen_files=len(base.read(root/'freeze.json')['files']),
        parent_files=len(base.read(root/'parent_evidence.json')['files']),output_hashes=len(c['files']),freeze_sha256=expected)


def run(root,expected):
    entry=Path(__file__).resolve()
    if not entry.is_relative_to(root/'source_snapshot'):raise RuntimeError('Frozen controller required')
    if not budget.is_coordinator(root,expected):
        code=budget.supervise([sys.executable,'-B',str(entry),'run','--root',str(root),'--freeze',expected],
            root,expected,43200,hard_deadline_wall=HARD_DEADLINE)
        if code:raise RuntimeError(f'Continuation stopped with exit {code}; no automatic retry')
        return
    p=verify(root,expected)
    if (base.read(root/'run_status.json')['status']!='prepared' or list((root/'accepted').iterdir())
        or {d.name for d in (root/'jobs').iterdir()}!=set(REUSED_IDS)):
        raise RuntimeError('Unstarted continuation required; no retry')
    lock=root/'controller.lock'
    with lock.open('x') as f:json.dump(dict(pid=os.getpid(),freeze_sha256=expected),f)
    started=time.time();child=None;awake=False
    state=dict(status='running',controller_pid=os.getpid(),worker_pid=None,completed_jobs=0,new_completed_jobs=0,
        reused_jobs=15,total_jobs=50,new_total_jobs=35,freeze_sha256=expected,phase='reuse_audit',
        started_utc=common.utc(),original_start_wall=ORIGINAL_START,
        training_deadline_utc=datetime.fromtimestamp(WORK_DEADLINE,timezone.utc).isoformat())
    def save():
        state.update(updated_utc=common.utc(),elapsed_seconds=time.time()-started,
                     original_elapsed_seconds=time.time()-ORIGINAL_START)
        write_json(root/'run_status.json',state)
    def accept(job):
        write_json(root/'accepted'/f'{job["job_id"]}.json',dict(job_id=job['job_id'],freeze_sha256=expected,
            completion_sha256=common.sha(root/'jobs'/job['job_id']/'completion.json')))
        state['completed_jobs']+=1
    try:
        save()
        if common.runtime_identity()!=p['runtime']:raise ValueError('Runtime changed')
        awake=common.acquire_keep_awake(p)
        for job in p['jobs'][:15]:
            if time.time()>=WORK_DEADLINE-60:raise TimeoutError('Original deadline reached during reuse audit')
            original.validate_job(root,job);accept(job)
        save()
        for job in p['jobs'][15:]:
            stage_ready(root,p['jobs'],job)
            if time.time()>=WORK_DEADLINE-60:raise TimeoutError('Original work deadline reached; remaining fits unstarted')
            state.update(current_job=job['job_id'],phase='training_and_worker_audit');save()
            env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8',
                'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
            with (root/'logs'/f'{job["job_id"]}.txt').open('w',encoding='utf-8') as log:
                child=subprocess.Popen([sys.executable,'-B',str(entry),'worker','--root',str(root),'--freeze',expected,
                    '--job',job['job_id'],'--deadline',str(WORK_DEADLINE)],cwd=root/'source_snapshot',env=env,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=os.name!='nt')
                state['worker_pid']=child.pid;save()
                try:code=child.wait(timeout=max(1,WORK_DEADLINE-time.time()))
                except subprocess.TimeoutExpired:raise TimeoutError('Original work deadline reached during fit')
            if code:raise RuntimeError(f'Worker {job["job_id"]} exited {code}; evidence preserved')
            state.update(worker_pid=None,phase='controller_audit');save()
            original.validate_job(root,job)
            if time.time()>=WORK_DEADLINE:raise TimeoutError('Audit exceeded original work deadline')
            accept(job);state['new_completed_jobs']+=1;save()
        state.update(current_job=None,phase='reporting_and_verification');save()
        verify(root,expected);report(root,p,'complete')
        paths=[q for folder in ('jobs','accepted','figures') for q in (root/folder).rglob('*') if q.is_file()]
        paths += [root/'summary.json',root/'SUMMARY.md']
        write_json(root/'completion.json',dict(completed_jobs=50,new_completed_jobs=35,reused_jobs=15,
            completed_utc=common.utc(),freeze_sha256=expected,files={q.relative_to(root).as_posix():common.sha(q) for q in paths}))
        verify_completion(root,expected)
        state.update(status='complete',phase='complete')
    except BaseException as error:
        state.update(status='stopped_budget' if isinstance(error,TimeoutError) else 'stopped_failure',
            error=str(error),traceback=traceback.format_exc(),worker_pid=None)
        write_json(root/'controller_failure.json',state)
        if not isinstance(error,TimeoutError) and time.time()<WORK_DEADLINE:
            try:report(root,p,state['status'])
            except Exception as exc:state['report_error']=str(exc)
        raise
    finally:
        if os.name!='nt':stop_owned_child(child)
        common.release_keep_awake(awake);save();lock.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('prepare','run','worker','verify'))
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--parent',type=Path)
    parser.add_argument('--verification',type=Path);parser.add_argument('--freeze')
    parser.add_argument('--job');parser.add_argument('--deadline',type=float)
    a=parser.parse_args();root=a.root.resolve()
    if a.action=='prepare':print(json.dumps(prepare(root,a.parent.resolve(),a.verification)))
    elif a.action=='verify':print(json.dumps(verify_completion(root,a.freeze)))
    elif a.action=='run':run(root,a.freeze)
    else:
        p=verify(root,a.freeze);s=base.read(root/'run_status.json')
        if (not Path(__file__).resolve().is_relative_to(root/'source_snapshot') or s['status']!='running'
            or s['current_job']!=a.job or a.job not in NEW_IDS or a.deadline!=WORK_DEADLINE):
            raise RuntimeError('Matching active frozen continuation required; reused fits cannot be trained')
        job=next(j for j in p['jobs'] if j['job_id']==a.job);stage_ready(root,p['jobs'],job)
        worker.run_job(root/'inputs'/job['input'],root/'jobs'/job['job_id'],job,a.deadline)


if __name__=='__main__':main()
