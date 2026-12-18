"""Continue only untouched jobs after the workspace closed. Preserve the original budget."""
import json
import os
import sys
import subprocess
import time
from pathlib import Path
import psutil
import benchmark_completion as b

limit=b.read(b.OUT/'budget-4h.json')
first=b.read(b.OUT/'initial-launch.json')
assert b.sha(b.OUT/'initial-launch.json')==limit['original_sha256']
assert first['time']==limit['start'] and first['design']==limit['design']==b.sha(b.DESIGN)
assert limit['deadline']==first['time']+14400
assert limit['stop_select']==limit['deadline']-900 and limit['stop_scores']==limit['deadline']-270
cfg=b.get_design()
tasks=sum(cfg['tasks'].values(),[])
job=lambda name,m:name+'-'+m


def pending(folder):
    return [f.stem for f in folder.glob('*.start') if not f.with_suffix('.json').exists()
            and not f.with_suffix('.error').exists()]


def atomic(path,data):
    # Windows readers can briefly deny rename. A missed heartbeat must not
    # cancel running selectors. All output receipts remain exclusive.
    temp=path.with_suffix('.'+str(os.getpid())+'.'+str(time.time_ns())+'.new')
    b.save(temp,data)
    for attempt in range(20):
        try:
            os.replace(temp,path)
            return
        except PermissionError:
            time.sleep(.025)
    print('missed heartbeat',temp,flush=True)



def progress(workers,finished):
    counts=lambda folder,ext:len(list(folder.glob('*.'+ext)))
    info=dict(time=time.time(),finished=finished,design=first['design'],deadline=limit['deadline'],
              stop_select=limit['stop_select'],stop_scores=limit['stop_scores'],
              processes={tag:p.pid for tag,p in workers.items()},pid=os.getpid(),reused=len(cfg['reused']),
              not_admitted=cfg['blocked'],planned=len(tasks),started=counts(b.RAW,'start'),
              selected=counts(b.RAW,'json'),failed=counts(b.RAW,'error'),
              score_started=counts(b.SCORED,'start'),scored=counts(b.SCORED,'json'),
              score_failed=counts(b.SCORED,'error'),unfinished_selectors=pending(b.RAW),
              unfinished_scores=pending(b.SCORED))
    atomic(b.OUT/'progress.json',info)
    return info


def run():
    assert not (b.OUT/'done.json').exists()
    from importlib.metadata import version
    prior=b.read(b.OUT/'continuation.json')
    assert prior['controller']==b.sha(b.HERE/'benchmark_four_hours.py')
    assert prior['deadline']==limit
    entry=b.read(b.ENTRY)
    assert entry['deadline']==limit['stop_scores'] and entry['stop_select']==limit['stop_select']
    assert entry['time']==first['time'] and entry['design']==first['design']
    assert all(version(name)==v for name,v in cfg['versions'].items())
    recovery=b.read(b.OUT/'recovery.json')
    assert recovery['controller']==b.sha(b.HERE/'benchmark_recovery.py')
    prior=b.read(b.OUT/'continuation2.json')
    assert prior['controller']==b.sha(b.HERE/'benchmark_resume.py') and prior['deadline']==limit
    last=stale=b.read(b.OUT/'progress.json')
    assert last['pid']==prior['pid'] and last['deadline']==limit['deadline']
    assert not last['finished'] and time.time()-last['time']>180
    assert time.time()<limit['stop_select']
    inventory=lambda:{str(p.relative_to(b.OUT)):b.sha(p) for folder in [b.RAW,b.SCORED]
                      for p in folder.glob('*') if p.is_file()}
    before=inventory()
    assert all(before[k]==v for k,v in prior['existing'].items())
    for pid in [last['pid'],*last['processes'].values()]:
        if psutil.pid_exists(pid):
            assert psutil.Process(pid).create_time()>last['time'],pid
    for root in [b.RAW,b.SCORED]:
        for file in root.glob('*.json'):
            assert file.with_suffix('.start').exists()
            assert b.sha(file.with_suffix('.npz'))==b.read(file)['sha' if root==b.RAW else 'saved']
            if root==b.SCORED:
                assert b.read(file)['subset']==b.sha(b.RAW/file.name)
    assert set(pending(b.RAW))==set(last['unfinished_selectors'])
    assert set(pending(b.SCORED))==set(last['unfinished_scores'])
    untouched=[job(n,m) for n,m in tasks if not (b.RAW/(job(n,m)+'.start')).exists()]
    assert len(untouched)==76 and len(tasks)==157
    time.sleep(6)
    assert stale==b.read(b.OUT/'progress.json') and before==inventory()
    receipt=dict(deadline=limit,controller=b.sha(Path(__file__)),prior_progress=last,
                 incomplete_selection=pending(b.RAW),incomplete_scores=pending(b.SCORED),
                 untouched=untouched,existing=before,pid=os.getpid(),time=time.time())
    b.save(b.OUT/'continuation3.json',receipt)
    workers={}
    disabled=set()
    def launch(tag,args,gpu):
        env=dict(os.environ)
        if not gpu:
            env['CUDA_VISIBLE_DEVICES']='-1'
        with (b.OUT/'logs'/(tag+'.log')).open('ab') as log:
            workers[tag]=subprocess.Popen([sys.executable,'-B','-u',str(b.HERE/'benchmark_completion.py'),
                args[0],str(b.ARCH),*args[1:]],cwd=b.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        print(time.time(),tag,workers[tag].pid,flush=True)
    def ready(suite):
        return [job(n,m) for n,m in tasks if cfg['inputs'][n]['suite']==suite
                and (b.RAW/(job(n,m)+'.json')).exists()
                and not (b.SCORED/(job(n,m)+'.start')).exists()]
    def stop(tag,why):
        p=workers.pop(tag)
        if p.poll() is None:
            p.kill()
            p.wait(timeout=15)
        print(time.time(),tag,why,flush=True)
    try:
        while time.time()<limit['stop_scores']:
            for tag,p in list(workers.items()):
                if p.poll() is not None:
                    if p.returncode:
                        disabled.add(tag)
                    stop(tag,'exit '+str(p.returncode))
                    continue
                if not tag.startswith('score') and time.time()>=limit['stop_select']:
                    stop(tag,'selection deadline')
                    continue
                try:
                    size=psutil.Process(p.pid).memory_info().rss
                except psutil.Error:
                    continue
                if size>12*2**30 or (psutil.virtual_memory().available<4*2**30 and size>5*2**30):
                    stop(tag,'memory limit')
                    # An interrupted identity retains its exclusive .start. Do not replay it.
            if time.time()<limit['stop_select']:
                for queue,count in cfg['workers'].items():
                    for i in range(count):
                        tag=queue+str(i)
                        if tag in workers or tag in disabled:
                            continue
                        if queue=='neural' and ('score-noise' in workers or ('score-noise' not in disabled and ready('noise'))):
                            continue
                        if any(not (b.RAW/(job(n,m)+'.start')).exists() for n,m in cfg['tasks'][queue][i::count]):
                            launch(tag,['select',queue,str(i)],queue=='neural')
            for suite in ('rf','noise'):
                tag='score-'+suite
                if tag in workers or tag in disabled or (suite=='noise' and ('neural0' in workers)):
                    continue
                keys=ready(suite)
                if keys:
                    launch(tag,[tag,*keys],suite=='noise')
            progress(workers,False)
            if not workers and not any(ready(k) and 'score-'+k not in disabled for k in ('rf','noise')):
                break
            time.sleep(4)
    finally:
        for tag in list(workers):
            stop(tag,'close')
        b.save(b.OUT/'done.json',progress(workers,True))


if __name__=='__main__':
    if sys.argv[1]=='check':
        print('remaining at handoff',pending(b.RAW),pending(b.SCORED))
    else:
        assert sys.argv[1]=='run'
        run()
