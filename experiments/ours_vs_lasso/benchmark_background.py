"""One additional background window for the untouched Table 2 and 3 requests."""
import os
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import psutil
import benchmark_finish as prev
from benchmark_finish import b, cfg, job, tasks, pending

SNAPSHOT = b.OUT / "continuation4.json"
NEW_ENTRY = b.OUT / "background-start.json"
SCRIPT = Path(__file__).resolve()


def inventory():
    return {str(p.relative_to(b.OUT)): b.sha(p) for folder in (b.RAW, b.SCORED)
            for p in folder.iterdir() if p.is_file()}


def prepare():
    assert not NEW_ENTRY.exists() and not (b.OUT / 'done.json').exists()
    last = b.read(b.OUT / 'progress.json')
    prior = b.read(b.OUT / 'continuation3.json')
    assert prior['controller'] == b.sha(Path(prev.__file__))
    assert prior['deadline'] == prev.limit and last['deadline'] == prev.limit['deadline']
    assert last['pid'] == prior['pid'] and not last['finished']
    assert time.time() > last['deadline'] and time.time()-last['time'] > 180
    for pid in [last['pid'], *last['processes'].values()]:
        if psutil.pid_exists(pid):
            assert psutil.Process(pid).create_time() > last['time'], pid
    before = inventory()
    assert all(before[k] == v for k,v in prior['existing'].items())
    assert all(version(k) == v for k,v in cfg['versions'].items())
    for n, rec in cfg['inputs'].items():
        assert b.sha(b.CACHE / (n+'.npz')) == rec['sha'], n
    for folder in (b.RAW,b.SCORED):
        for p in folder.glob('*.json'):
            assert p.with_suffix('.start').exists()
            assert b.sha(p.with_suffix('.npz')) == b.read(p)['sha' if folder==b.RAW else 'saved']
            if folder == b.SCORED:
                assert b.read(p)['subset'] == b.sha(b.RAW / p.name)
    missing, scores = sorted(pending(b.RAW)), sorted(pending(b.SCORED))
    assert missing == sorted(last['unfinished_selectors']) and scores == sorted(last['unfinished_scores'])
    untouched = [job(n,m) for n,m in tasks if not (b.RAW / (job(n,m)+'.start')).exists()]
    assert len(tasks) == 157 and len(untouched) == 61 and set(untouched) <= set(prior['untouched'])
    assert len(missing) == 25 and len(scores) == 2
    assert all((b.SCORED / p.with_suffix('.start').name).exists() for p in b.RAW.glob('*.json'))
    assert (len(list(b.RAW.glob('*.json'))), len(list(b.SCORED.glob('*.json')))) == (70,68)
    assert last == b.read(b.OUT / 'progress.json') and before == inventory()
    b.save(SNAPSHOT, dict(prior_progress=last, existing=before, incomplete_selection=missing,
           incomplete_scores=scores, untouched=untouched, time=time.time(), design=b.sha(b.DESIGN),
           previous_budget=prev.limit, background_seconds=14400))
    print('Verified',len(before),'prior files,',len(untouched),'untouched jobs')


if __name__ == '__main__' and sys.argv[1] == 'prepare':
    prepare()


def ready(suite, allowed):
    return [job(n,m) for n,m in tasks if cfg['inputs'][n]['suite']==suite and job(n,m) in allowed
            and (b.RAW / (job(n,m)+'.json')).exists()
            and not (b.SCORED / (job(n,m)+'.start')).exists()]


def worker(mode):
    entry = b.read(NEW_ENTRY)
    assert entry['script']==b.sha(SCRIPT) and entry['snapshot']==b.sha(SNAPSHOT)
    b.ENTRY = NEW_ENTRY
    allowed = set(b.read(SNAPSHOT)['untouched'])
    if mode=='select':
        queue, i = sys.argv[3], int(sys.argv[4])
        assert queue in ('vae','cg')
        for n,m in cfg['tasks'][queue][i::cfg['workers'][queue]]:
            assert job(n,m) in allowed or (b.RAW / (job(n,m)+'.start')).is_file()
        b.selector(queue,i)
    else:
        assert mode in ('score-noise','score-rf') and set(sys.argv[3:]) <= allowed
        b.evaluate(mode[6:],sys.argv[3:])


def run():
    snapshot = b.read(SNAPSHOT)
    assert snapshot['design']==b.sha(b.DESIGN) and not (b.OUT/'done.json').exists()
    assert snapshot['existing']==inventory() and snapshot['prior_progress']==b.read(b.OUT/'progress.json')
    assert all(version(k)==v for k,v in cfg['versions'].items())
    assert psutil.virtual_memory().available > 8*2**30
    assert all(b.sha(b.CACHE / (n+'.npz'))==rec['sha'] for n,rec in cfg['inputs'].items())
    allowed = set(snapshot['untouched'])
    assert len(allowed)==61 and {job(n,m) for n,m in tasks if not (b.RAW/(job(n,m)+'.start')).exists()}==allowed
    assert all(not (b.SCORED/(k+'.start')).exists() for k in allowed)
    paper = b.ROOT/'docs/ours-vs-lasso/paper'
    receipt = b.read(b.ROOT/'results/analyses/benchmark_completion_20261218/publication.json')
    assert receipt['counts']==dict(OK=76,I=27,P=61,X=1,M=4)
    assert all(b.sha(paper/k)==v for k,v in receipt['hashes'].items())
    assert all(not (b.OUT/f).exists() for f in ['done.json',NEW_ENTRY.name])
    start = time.time()
    end = start + snapshot['background_seconds']
    prev.limit = dict(start=start,deadline=end,stop_select=end-900,stop_scores=end-270)
    entry = dict(time=start,deadline=prev.limit['stop_scores'],stop_select=prev.limit['stop_select'],
                 report_by=end,pid=os.getpid(),design=b.sha(b.DESIGN),script=b.sha(SCRIPT),
                 snapshot=b.sha(SNAPSHOT),prior_paper=receipt)
    b.save(NEW_ENTRY,entry)
    running, disabled = {},set()
    def note(*args):
        with (b.OUT/'logs/background.log').open('a',encoding='utf8') as log:
            print(time.strftime('%Y-%m-%d %H:%M:%S'),*args,file=log)
    def launch(tag,args,cuda=False):
        env=os.environ.copy()
        if not cuda:
            env['CUDA_VISIBLE_DEVICES']='-1'
        with (b.OUT/'logs'/('background-'+tag+'.log')).open('ab') as log:
            running[tag]=subprocess.Popen([sys.executable,'-B','-u',str(SCRIPT),args[0],str(b.ARCH),*args[1:]],
                env=env,cwd=b.ROOT,stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        note('started',tag,running[tag].pid)
    def close(tag,why):
        p=running.pop(tag)
        if p.poll() is None:
            p.kill()
            p.wait(timeout=15)
        note('stopped',tag,why,p.returncode)
    note('background window',os.getpid(),start,end,'untouched',len(allowed))
    try:
        while time.time()<prev.limit['stop_scores']:
            for tag,p in list(running.items()):
                if p.poll() is not None:
                    if p.returncode:
                        disabled.add(tag)
                    close(tag,'exit')
                elif tag[0:5]!='score' and time.time()>=prev.limit['stop_select']:
                    close(tag,'selection deadline')
                else:
                    try:
                        rss=psutil.Process(p.pid).memory_info().rss
                    except psutil.Error:
                        continue
                    if rss>12*2**30 or (psutil.virtual_memory().available<4*2**30 and rss>5*2**30):
                        close(tag,'memory guard')
            if time.time()<prev.limit['stop_select']:
                for q in ('vae','cg'):
                    count=cfg['workers'][q]
                    for i in range(count):
                        tag=q+str(i)
                        if tag in running or tag in disabled:
                            continue
                        if any(job(n,m) in allowed and not (b.RAW/(job(n,m)+'.start')).exists()
                               for n,m in cfg['tasks'][q][i::count]):
                            launch(tag,['select',q,str(i)])
            for suite in ('rf','noise'):
                tag='score-'+suite
                if tag not in running and tag not in disabled:
                    keys=ready(suite,allowed)
                    if keys:
                        launch(tag,[tag,*keys],suite=='noise')
            prev.progress(running,False)
            if not running:
                break
            time.sleep(5)
    finally:
        for tag in list(running):
            close(tag,'close')
    after=inventory()
    assert all(after[k]==v for k,v in snapshot['existing'].items())
    assert all(Path(k).stem in allowed for k in after.keys()-snapshot['existing'].keys())
    final=prev.progress(running,True)
    final.update(disabled=sorted(disabled),prior_verified=len(snapshot['existing']))
    b.save(b.OUT/'done.json',final)
    note('closed',final['selected'],final['scored'],final['disabled'])
    from paper_benchmark_refresh import FOLDER,br,report,update
    import csv, io
    rows=list(br.audit().values())
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    update(FOLDER/'coverage.csv',buf.getvalue().encode('utf8'))
    report(rows,final,True)
    note('verified',sum(r['status']=='OK' for r in rows),'paper kept at the first snapshot')


if __name__=='__main__':
    if sys.argv[1]=='run':
        run()
    elif sys.argv[1]!='prepare':
        worker(sys.argv[1])
