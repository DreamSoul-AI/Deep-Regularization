"""Two authorized, previously unstarted M=1 fits; six immutable parent results."""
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
for p in (SOURCE_ROOT,SOURCE_ROOT/'src',SOURCE_ROOT/'vendor'):sys.path.insert(0,str(p))
from deep_regularization.runner import write_json
from experiments.deep_regularization import xor_hierarchy_study as original
from experiments.deep_regularization import study as common
from experiments.deep_regularization.adaptive_study import read
from experiments.deep_regularization.budget_supervisor import is_coordinator,launch_entrypoint,START
from experiments.deep_regularization.round2_study import stop_owned_child

STUDY_ID='xor_hierarchy_20261111_continuation_v1'
PROTOCOL='docs/plans/PLAN_20261111_XOR_HIERARCHY_CONTINUATION_V1.md'
PARENT_FREEZE='abc4257073a8b5d83bf9479a1749ce2c4a3343d33219ba911341ae992d6c3101'
NEW_IDS=['xor512_i1_hierarchy_M1','xor512_i2_hierarchy_M1']
NUMERICAL_MODULES=('xor_hierarchy.py','xor_hierarchy_worker.py','xor_components_worker.py',
 'adaptive_worker.py','current_method.py','lassonet_skip.py','lassonet_reference.py','lassonet_zero_norm.py')


def inventory(root):
    return {p.relative_to(root).as_posix():common.sha(p) for p in sorted(root.rglob('*')) if p.is_file()}


def numerical_identity(parent):
    paths=list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))
    paths += [SOURCE_ROOT/'experiments/deep_regularization'/n for n in NUMERICAL_MODULES]
    proof={}
    for p in paths:
        name=p.relative_to(SOURCE_ROOT).as_posix();old=parent/'source_snapshot'/name
        if common.sha(old)!=common.sha(p):raise ValueError(f'Numerical source changed: {name}')
        proof[name]=common.sha(p)
    return proof


def parent_state(parent,p):
    state=read(parent/'run_status.json')
    accepted={f.stem for f in (parent/'accepted').glob('*.json')}
    reused={j['job_id'] for j in p['jobs']} - set(NEW_IDS)
    if (state['status']!='stopped_budget' or state['completed_jobs']!=6 or state['freeze_sha256']!=PARENT_FREEZE
            or state['current_job']!=NEW_IDS[0] or accepted!=reused or (parent/'controller.lock').exists()
            or (parent/'completion.json').exists() or {d.name for d in (parent/'jobs').iterdir()}!=reused):
        raise ValueError('Expected six accepted parent jobs and two never-started M1 jobs')
    return state


def accepted_result(root,job,freeze,*,reference_root=None,replay=False):
    jid=job['job_id'];ac=read(root/'accepted'/f'{jid}.json')
    if ac!=dict(job_id=jid,freeze_sha256=freeze,completion_sha256=common.sha(root/'jobs'/jid/'completion.json')):
        raise ValueError('Acceptance identity differs')
    return original.validate_job(root,job,reference_root=reference_root,replay=replay)


def prepare(root,parent,verification):
    if root.exists() or root==parent or root.is_relative_to(parent):raise FileExistsError('Separate new root required')
    checked,proofs=common.validate_verification(verification,'local')
    pp=original.verify(parent,PARENT_FREEZE);state=parent_state(parent,pp)
    before=inventory(parent);identity=numerical_identity(parent)
    results={j['job_id']:accepted_result(parent,j,PARENT_FREEZE) for j in pp['jobs'] if j['job_id'] not in NEW_IDS}
    if original.summary(parent,pp,'stopped_budget',results=results)!=read(parent/'summary.json'):
        raise ValueError('Parent summary differs from saved outcomes')
    if inventory(parent)!=before:raise ValueError('Parent changed during preparation')
    root.mkdir(parents=True)
    for name in ('source_snapshot','jobs','accepted','logs','figures','preflight','validation'):(root/name).mkdir()
    shutil.copytree(parent/'inputs',root/'inputs')
    for f in (Path(verification),*proofs.values()):shutil.copy2(f,root/'preflight'/f.name)
    sources=list((SOURCE_ROOT/'src/deep_regularization').rglob('*.py'))+list((SOURCE_ROOT/'experiments/deep_regularization').glob('*.py'))
    sources += [SOURCE_ROOT/PROTOCOL,SOURCE_ROOT/original.PROTOCOL,SOURCE_ROOT/'pyproject.toml',
                SOURCE_ROOT/'tests/study/test_budget_supervisor.py',SOURCE_ROOT/'tests/study/test_xor_hierarchy_continuation.py']
    for p in sources:
        name=p.relative_to(SOURCE_ROOT).as_posix()
        if p.suffix=='.py' and not name.startswith('tests/') and checked['source_hashes'].get(name)!=common.sha(p):
            raise ValueError(f'Unverified source: {name}')
        target=root/'source_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    shutil.copytree(parent/'source_snapshot/vendor',root/'source_snapshot/vendor')
    write_json(root/'parent_evidence.json',dict(parent_root=str(parent),parent_freeze_sha256=PARENT_FREEZE,
        files=before,state=state,numerical_identity=identity,reused_ids=list(results)))
    p=dict(study_id=STUDY_ID,protocol_ref=PROTOCOL,jobs=pp['jobs'],new_ids=NEW_IDS,reused_ids=list(results),
        parent_root=str(parent),parent_freeze_sha256=PARENT_FREEZE,runtime=common.runtime_identity(),execution_target='local',
        budget_seconds=7200,training_deadline_seconds=6900,cleanup_reserve_seconds=60,
        authorization='November 11 user requested budget fix and completion of the two unstarted M1 fits',
        scientific_identity='Original inputs, job dictionaries, numerical worker, updates and readouts unchanged',
        audit_policy='One controller numerical replay per new fit; subsequent reports recheck hashes and outcomes only')
    write_json(root/'study.json',p)
    write_json(root/'freeze.json',dict(files=inventory(root)))
    freeze=common.sha(root/'freeze.json')
    write_json(root/'run_status.json',dict(status='prepared',completed_jobs=6,reused_jobs=6,new_completed_jobs=0,
        total_jobs=8,new_total_jobs=2,freeze_sha256=freeze))
    report(root,p,'prepared')
    return dict(freeze_sha256=freeze,frozen_files=len(read(root/'freeze.json')['files']),reused_jobs=6,new_jobs=2)


def verify(root,expected,*,check_parent=True):
    if common.sha(root/'freeze.json')!=expected:raise ValueError('Continuation freeze differs')
    for name,sha in read(root/'freeze.json')['files'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or common.sha(path)!=sha:raise ValueError(f'Frozen file changed: {name}')
    p=read(root/'study.json');parent=Path(p['parent_root']);e=read(root/'parent_evidence.json')
    pp=read(parent/'study.json')
    if (p['study_id']!=STUDY_ID or p['jobs']!=pp['jobs'] or p['new_ids']!=NEW_IDS
            or set(p['reused_ids'])!={j['job_id'] for j in p['jobs']} - set(NEW_IDS)
            or p['budget_seconds']!=7200 or p['training_deadline_seconds']!=6900
            or p['parent_freeze_sha256']!=PARENT_FREEZE or common.sha(parent/'freeze.json')!=PARENT_FREEZE):
        raise ValueError('Continuation scope changed')
    for name,digest in e['numerical_identity'].items():
        if common.sha(root/'source_snapshot'/name)!=digest:raise ValueError('Numerical identity differs')
    for f in (parent/'inputs').iterdir():
        if common.sha(root/'inputs'/f.name)!=common.sha(f):raise ValueError('Original input changed')
    if check_parent and inventory(parent)!=e['files']:raise ValueError('Parent evidence changed')
    parent_state(parent,pp)
    return p


def collect_results(root,p):
    parent=Path(p['parent_root']);out={}
    for j in p['jobs']:
        jid=j['job_id']
        if jid in p['reused_ids']:
            out[jid]=accepted_result(parent,j,PARENT_FREEZE)
        elif (root/'accepted'/f'{jid}.json').exists():
            out[jid]=accepted_result(root,j,common.sha(root/'freeze.json'),reference_root=parent)
            receipt=read(root/'validation'/f'{jid}.json')
            if (receipt.get('audit_replayed') is not True or receipt['job_id']!=jid
                    or receipt.get('freeze_sha256')!=common.sha(root/'freeze.json')
                    or receipt['completion_sha256']!=common.sha(root/'jobs'/jid/'completion.json')):
                raise ValueError('New job lacks its bound numerical-validation receipt')
    return out


def report(root,p,status):
    results=collect_results(root,p)
    summary=original.report(root,p,status,results=results)
    path=root/'SUMMARY.md';text=path.read_text(encoding='utf-8')
    text=text.replace('# XOR512: hierarchical coupling transfer', '# XOR512: hierarchy continuation and combined comparison',1)
    text=text.replace('Recall@2 only. Two fresh datasets,',
        'Six unchanged parent fits are reused; only the two previously unstarted M=1 fits are newly trained. '
        'The two datasets were fresh in the parent and are reused here, not new independent confirmation. '
        'The stopped parent remains unchanged. Recall@2 only. Two datasets,',1)
    path.write_text(text,encoding='utf-8')
    return summary


def verify_completion(root,expected):
    p=verify(root,expected);c=read(root/'completion.json')
    if (c['freeze_sha256']!=expected or c['completed_jobs']!=8 or c['new_completed_jobs']!=2 or c['reused_jobs']!=6):
        raise ValueError('Incomplete combined evidence')
    for name,sha in c['files'].items():
        if common.sha(root/name)!=sha:raise ValueError(f'Output changed: {name}')
    actual=original.summary(root,p,'complete',results=collect_results(root,p))
    if actual!=read(root/'summary.json') or len(actual['rows'])!=8 or len(actual['paired_differences'])!=12:
        raise ValueError('Combined report differs')
    return dict(status='verified',completed_jobs=8,new_completed_jobs=2,reused_jobs=6,freeze_sha256=expected)


def run(root,expected):
    entrypoint=Path(__file__).resolve()
    if not entrypoint.is_relative_to(root/'source_snapshot'):raise RuntimeError('Frozen controller required')
    if not is_coordinator(root,expected):return launch_entrypoint(root,expected,entrypoint,read(root/'study.json')['budget_seconds'])
    started=float(os.environ[START]);child=None;awake=False
    state=read(root/'run_status.json')
    if state['status']!='prepared' or any((root/'jobs').iterdir()):raise RuntimeError('Already started; no retry')
    with (root/'controller.lock').open('x') as f:json.dump(dict(pid=os.getpid(),freeze_sha256=expected),f)
    state.update(status='running',phase='verify_frozen_parent',controller_pid=os.getpid(),worker_pid=None,current_job=None,
        started_utc=datetime.fromtimestamp(started,timezone.utc).isoformat(),
        hard_deadline_utc=datetime.fromtimestamp(started+7200,timezone.utc).isoformat(),
        training_deadline_utc=datetime.fromtimestamp(started+6900,timezone.utc).isoformat())
    def publish(**values):
        state.update(values,updated_utc=common.utc(),elapsed_seconds=time.time()-started);write_json(root/'run_status.json',state)
    publish()
    deadline=started+6900
    try:
        p=verify(root,expected)
        if common.runtime_identity()!=p['runtime']:raise ValueError('Runtime differs')
        awake=common.acquire_keep_awake(p)
        for jid in p['new_ids']:
            if time.time()>=deadline-60:raise TimeoutError('Training/audit reserve reached; remaining jobs unstarted')
            j=next(j for j in p['jobs'] if j['job_id']==jid)
            publish(current_job=jid,phase='training_and_worker_audit')
            env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8',
                'PYTHONHASHSEED':'0','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
            with (root/'logs'/f'{jid}.txt').open('w',encoding='utf-8') as log:
                child=subprocess.Popen([sys.executable,'-B',str(entrypoint),'worker','--root',str(root),
                    '--freeze',expected,'--job',jid,'--deadline',str(deadline)],cwd=root/'source_snapshot',env=env,
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=os.name!='nt')
                publish(worker_pid=child.pid)
                try:code=child.wait(timeout=max(0.,deadline-time.time()))
                except subprocess.TimeoutExpired:
                    raise TimeoutError('Training/worker-audit deadline reached')
            if code:raise RuntimeError(f'Worker {jid} exited {code}; no retry')
            publish(worker_pid=None,phase='controller_audit')
            original.validate_job(root,j,reference_root=Path(p['parent_root']),replay=True)
            if time.time()>=deadline:raise TimeoutError('Controller audit finished after work deadline; fit not accepted')
            digest=common.sha(root/'jobs'/jid/'completion.json')
            write_json(root/'validation'/f'{jid}.json',dict(job_id=jid,completion_sha256=digest,audit_replayed=True,
                freeze_sha256=expected,validated_utc=common.utc()))
            write_json(root/'accepted'/f'{jid}.json',dict(job_id=jid,completion_sha256=digest,freeze_sha256=expected))
            publish(new_completed_jobs=state['new_completed_jobs']+1,completed_jobs=state['completed_jobs']+1)
        publish(current_job=None,phase='reporting_and_final_verification')
        verify(root,expected)
        report(root,p,'complete')
        files=[q for folder in ('jobs','accepted','validation','figures') for q in (root/folder).rglob('*') if q.is_file()]
        files += [root/'summary.json',root/'SUMMARY.md']
        write_json(root/'completion.json',dict(freeze_sha256=expected,completed_jobs=8,new_completed_jobs=2,reused_jobs=6,
            completed_utc=common.utc(),files={q.relative_to(root).as_posix():common.sha(q) for q in files}))
        verify_completion(root,expected)
        publish(status='complete',phase='complete')
    except BaseException as exc:
        # Windows descendants belong to the outer kill-on-close job. Exiting
        # this coordinator returns control to that owner; no taskkill needed.
        if os.name!='nt':stop_owned_child(child)
        publish(status='stopped_budget' if isinstance(exc,TimeoutError) else 'stopped_failure',worker_pid=None,
            error=str(exc),traceback=traceback.format_exc(),automatic_retry=False)
        write_json(root/'controller_failure.json',state)
        # No failure reporting/re-auditing after stop. Preserve the last report.
        raise
    finally:
        common.release_keep_awake(awake)
        (root/'controller.lock').unlink(missing_ok=True)


def main():
    a=argparse.ArgumentParser();a.add_argument('action',choices=('prepare','run','worker','verify'))
    a.add_argument('--root',type=Path,required=True);a.add_argument('--parent',type=Path)
    a.add_argument('--verification',type=Path);a.add_argument('--freeze');a.add_argument('--job');a.add_argument('--deadline',type=float)
    args=a.parse_args();root=args.root.resolve()
    if args.action=='prepare':print(json.dumps(prepare(root,args.parent.resolve(),args.verification)))
    elif args.action=='run':run(root,args.freeze)
    elif args.action=='verify':print(json.dumps(verify_completion(root,args.freeze)))
    else:
        p=verify(root,args.freeze);state=read(root/'run_status.json')
        if (not Path(__file__).resolve().is_relative_to(root/'source_snapshot') or state['status']!='running'
                or state['current_job']!=args.job or args.job not in p['new_ids']):raise RuntimeError('Active frozen new-job controller required')
        j=next(j for j in p['jobs'] if j['job_id']==args.job)
        from experiments.deep_regularization.xor_hierarchy_worker import run_job
        run_job(root/'inputs'/j['input'],root/'jobs'/args.job,j,args.deadline)


if __name__=='__main__':main()
