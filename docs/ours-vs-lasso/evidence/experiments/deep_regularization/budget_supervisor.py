"""Bound the entire controller process tree, including audits and reports.

The supervisor performs only small lifecycle writes. Expensive verification,
training, reporting and finalization all run in the owned child tree. On a hard
timeout it stops that tree and records status; it never starts a failure report.
"""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from deep_regularization.runner import write_json
from experiments.deep_regularization.round2_study import stop_owned_child

MARKER = 'DR_BUDGET_COORDINATOR'
START = 'DR_BUDGET_STARTED_WALL'


class WindowsJob:
    """Owned, non-inheritable kill-on-close job; descendants cannot outlive it.

    https://learn.microsoft.com/en-us/windows/win32/procthread/job-objects
    A native Python bootstrap waits for assignment before spawning the venv
    launcher, so the actual controller and all workers inherit this job.
    """
    def __init__(self):
        import ctypes as c
        from ctypes import wintypes as w
        class Basic(c.Structure):
            _fields_=[('ProcessTime',c.c_longlong),('JobTime',c.c_longlong),('Flags',w.DWORD),
                ('MinWorking',c.c_size_t),('MaxWorking',c.c_size_t),('Active',w.DWORD),
                ('Affinity',c.c_size_t),('Priority',w.DWORD),('Scheduling',w.DWORD)]
        class Limits(c.Structure):
            _fields_=[('Basic',Basic),('IO',c.c_ulonglong*6),('ProcessMemory',c.c_size_t),
                ('JobMemory',c.c_size_t),('PeakProcess',c.c_size_t),('PeakJob',c.c_size_t)]
        k=c.WinDLL('kernel32',use_last_error=True);self.k=k;self.c=c
        for name,args,result in (
            ('CreateJobObjectW',[c.c_void_p,w.LPCWSTR],w.HANDLE),
            ('SetInformationJobObject',[w.HANDLE,c.c_int,c.c_void_p,w.DWORD],w.BOOL),
            ('AssignProcessToJobObject',[w.HANDLE,w.HANDLE],w.BOOL),
            ('TerminateJobObject',[w.HANDLE,w.UINT],w.BOOL),
            ('CloseHandle',[w.HANDLE],w.BOOL)):
            fn=getattr(k,name);fn.argtypes=args;fn.restype=result
        self.handle=k.CreateJobObjectW(None,None)
        if not self.handle:raise c.WinError(c.get_last_error())
        limits=Limits();limits.Basic.Flags=0x2000  # KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(self.handle,9,c.byref(limits),c.sizeof(limits)):
            error=c.WinError(c.get_last_error());self.close();raise error

    def assign(self,child):
        if not self.k.AssignProcessToJobObject(self.handle,int(child._handle)):
            raise self.c.WinError(self.c.get_last_error())

    def terminate(self):
        if self.handle and not self.k.TerminateJobObject(self.handle,124):
            raise self.c.WinError(self.c.get_last_error())

    def close(self):
        if self.handle:self.k.CloseHandle(self.handle);self.handle=None


def token(root, freeze):
    return str(Path(root).resolve())+'|'+freeze


def is_coordinator(root, freeze):
    return os.environ.get(MARKER) == token(root, freeze)


def supervise(command, root, freeze, budget_seconds, *, cleanup_seconds=60., env=None, hard_deadline_wall=None):
    root=Path(root)
    if budget_seconds <= cleanup_seconds or cleanup_seconds <= 0:
        raise ValueError('Budget must include a positive cleanup reserve')
    state_path=root/'run_status.json'
    state=json.loads(state_path.read_text(encoding='utf-8'))
    if state.get('status') != 'prepared' or state.get('freeze_sha256') != freeze:
        raise RuntimeError('Supervisor requires a matching unstarted study')
    lock=root/'budget_supervisor.lock'
    started_wall=time.time();started=time.monotonic();child=None;owned_job=None
    if hard_deadline_wall is not None:
        if not math.isfinite(hard_deadline_wall):raise ValueError('Absolute deadline must be finite')
        budget_seconds=min(budget_seconds,hard_deadline_wall-started_wall)
        if budget_seconds<=cleanup_seconds:raise ValueError('Absolute deadline leaves no execution reserve')
    with lock.open('x',encoding='utf-8') as f:
        json.dump(dict(pid=os.getpid(),freeze_sha256=freeze),f)
    receipt=dict(pid=os.getpid(),freeze_sha256=freeze,started_wall=started_wall,
        budget_seconds=budget_seconds,cleanup_seconds=cleanup_seconds,
        hard_deadline_utc=datetime.fromtimestamp(started_wall+budget_seconds,timezone.utc).isoformat(),
        child_deadline_utc=datetime.fromtimestamp(started_wall+budget_seconds-cleanup_seconds,timezone.utc).isoformat())
    if hard_deadline_wall is not None:receipt['absolute_deadline_wall']=hard_deadline_wall
    write_json(root/'budget_supervisor.json',receipt)
    try:
        child_env={**os.environ,**(env or {}),MARKER:token(root,freeze),START:str(started_wall)}
        gate=root/'supervisor_ready'
        if os.name=='nt':
            if gate.exists():raise RuntimeError('Supervisor gate already exists; no retry')
            owned_job=WindowsJob()
            bootstrap="import sys,time,subprocess\nfrom pathlib import Path\nwhile not Path(sys.argv[1]).exists(): time.sleep(.01)\nraise SystemExit(subprocess.call(sys.argv[2:]))"
            command=[sys._base_executable,'-B','-c',bootstrap,str(gate),*command]
        with (root/'supervised.stdout.log').open('w',encoding='utf-8') as out, (root/'supervised.stderr.log').open('w',encoding='utf-8') as err:
            child=subprocess.Popen(command,cwd=root/'source_snapshot',env=child_env,
                stdout=out,stderr=err,start_new_session=os.name!='nt')
            if owned_job:
                owned_job.assign(child)
                gate.write_text('assigned',encoding='ascii')
            receipt['child_launcher_pid']=child.pid
            write_json(root/'budget_supervisor.json',receipt)
            remaining=budget_seconds-cleanup_seconds-(time.monotonic()-started)
            try:
                code=child.wait(timeout=max(0.,remaining))
            except subprocess.TimeoutExpired:
                if owned_job:owned_job.terminate();child.wait(timeout=15)
                else:stop_owned_child(child)
                state=json.loads(state_path.read_text(encoding='utf-8'))
                state.update(status='stopped_budget',worker_pid=None,
                    error='Hard total budget reached; controller, worker, audit and reporting tree stopped',
                    stopped_by='budget_supervisor',automatic_retry=False,
                    elapsed_seconds=time.monotonic()-started,
                    updated_utc=datetime.now(timezone.utc).isoformat())
                write_json(state_path,state)
                write_json(root/'supervisor_failure.json',state)
                receipt.update(status='stopped_budget',exit_code=124)
                return 124
        receipt.update(status='exited',exit_code=code)
        if code:
            state=json.loads(state_path.read_text(encoding='utf-8'))
            if state.get('status') not in ('stopped_failure','stopped_budget'):
                state.update(status='stopped_failure',error=f'Supervised controller exited {code}',worker_pid=None,
                    elapsed_seconds=time.monotonic()-started,automatic_retry=False)
                write_json(state_path,state)
        return code
    except BaseException as exc:
        state=json.loads(state_path.read_text(encoding='utf-8'))
        state.update(status='stopped_failure',error=f'Supervisor failed: {exc}',automatic_retry=False)
        write_json(state_path,state)
        raise
    finally:
        if owned_job:
            owned_job.close()
            # Assignment failure leaves only a gated native bootstrap.
            if child is not None and child.poll() is None:child.kill();child.wait(timeout=15)
        else:stop_owned_child(child)
        receipt['elapsed_seconds']=time.monotonic()-started
        write_json(root/'budget_supervisor.json',receipt)
        lock.unlink(missing_ok=True)


def launch_entrypoint(root,freeze,entrypoint,budget_seconds):
    command=[sys.executable,'-B',str(entrypoint),'run','--root',str(root),'--freeze',freeze]
    code=supervise(command,root,freeze,budget_seconds)
    if code:
        raise RuntimeError(f'Supervised study stopped with exit code {code}; evidence retained')
