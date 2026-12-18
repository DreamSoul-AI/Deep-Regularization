"""Frozen local baseline study. Selection and evaluation have separate receipts."""
import os
import sys
import time
import json
import hashlib
import traceback
import subprocess
from pathlib import Path
from importlib.metadata import version

if not __debug__:
    raise RuntimeError("assertions required")
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'results/studies/benchmark_completion_20261218'
PLAN=ROOT/'docs/plans/PLAN_20261218_BENCHMARK_COMPLETION.md'
CACHE=ROOT/'.tmp/benchmark_completion_20261218'
DESIGN=OUT/'design.json'
ENTRY=OUT/'start.json'
RAW=OUT/'raw'
SCORED=OUT/'predictions'
ARCH=Path(sys.argv[2]).resolve()
SRC=Path('E:/workspace/fs-generative-20261216')
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ.update(GIT_CONFIG_COUNT='1',GIT_CONFIG_KEY_0='safe.directory',
                  GIT_CONFIG_VALUE_0=(ARCH/'.tmp/neurips23-upstream').as_posix())


def read(p):
    return json.loads(p.read_bytes())


def save(path,obj):
    data=json.dumps(obj,allow_nan=False,indent=2)
    with path.open('x',encoding='utf8') as dst:
        dst.write(data+'\n')


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def files():
    return [PLAN,Path(__file__),HERE/'benchmark_inputs.py',HERE/'benchmark_selectors.py',
            HERE/'author_vae.py',HERE/'generative_bench.py',HERE/'generative_selectors.py',
            HERE/'fsb_cgdfs.py',HERE/'fsb_panel.py',OUT/'rf.json',OUT/'noise.json']


def verify_sources(design):
    assert design['archive']==str(ARCH)
    for path,digest in design['sources'].items():
        assert sha(Path(path))==digest,path
    for key in ['mm','cg']:
        for file,digest in design[key].items():
            assert sha(Path(design['paths'][key])/file)==digest,file


def preflight(hours):
    import benchmark_selectors as s
    import author_vae as v
    import generative_bench as b
    import numpy as np
    import torch
    import xgboost
    import lassonet
    from sklearn.linear_model import LogisticRegression
    assert b.reference()==b.read(b.OUT/'noise/freeze.json')['config']['source']
    assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=2048*2**20
    inputs={}
    for suite in ['rf','noise']:
        entry=read(OUT/(suite+'.json'))
        assert entry['script']==sha(HERE/'benchmark_inputs.py')
        assert entry['source']==sha(b.OUT/suite/'freeze.json')
        inputs.update(entry['inputs'])
    assert len(inputs)==24
    for name,rec in inputs.items():
        d=rec['info']
        p=CACHE/(name+'.npz')
        assert sha(p)==rec['sha']
        with np.load(p) as z:
            assert set(z.files)==({'x','y','xv','yv'} if name in s.MC else {'x','y'})
            assert z['x'].shape==(d['n'],d['d']) and z['y'].shape==(d['n'],)
            if name in s.MC:
                assert z['xv'].shape==(len(z['yv']),d['d'])
                assert len(np.unique(z['y']))==rec['classes']
    paths=dict(mm=str(SRC/'MarkerMap'),cg=str(SRC/'cgdfs'))
    previous=OUT.parent/'fm_author_20261216'
    native=read(previous/'design.json')
    cg=read(OUT.parent/'fsb_cgdfs_20261216/design.json')
    v.NAMES['MM-U']='unsupervised_mm'
    vae=v.load(Path(paths['mm']))
    for name in inputs:
        rec=inputs[name]
        d=rec['info']
        for method in s.MM:
            typ,create,kw=v.config(Path(paths['mm']),method,d['d'],d['k'],rec['classes'])
            assert hasattr(vae,typ)
    tasks={key:[] for key in ['vae','cg','classical','neural']}
    reused={}
    blocked=[]
    for name in sorted(inputs,key=lambda n:inputs[n]['info']['n']*inputs[n]['info']['k']):
        rec=inputs[name]
        info=rec['info']
        for m in s.MM:
            key=name+'-'+m
            src=previous/'remaining/predictions'/(key+'.json')
            if src.exists():
                old=read(src)
                assert sha(src.with_suffix('.npz'))==old['saved']
                raw,=[p for p in previous.glob('**/raw/'+key+'.json') if sha(p)==old['subset']]
                assert native['inputs'][name]['info']==info
                with np.load(src.with_suffix('.npz')) as a:
                    assert sorted(read(raw)['chosen'])==sorted(a['idx'].tolist())
                    assert b.real.digest(a['target'].astype(np.int64).ravel())==info['split']
                reused[key]=dict(path=str(src),sha=sha(src),raw=str(raw))
            elif 16*info['k']*info['d']>12*2**30:
                blocked.append([name,m])
            else:
                tasks['vae'].append([name,m])
        tasks['cg'].append([name,'CGDFS'])
    tasks['classical']=[[name,m] for m in s.CLASSIC for name in s.MC]
    tasks['neural']=[[name,m] for m in s.SPARSE for name in s.MC]
    all_keys=[n+'-'+m for n,m in sum(tasks.values(),[])+blocked]+list(reused)
    assert len(set(all_keys))==len(all_keys)==169 and len(reused)==8
    assert not ENTRY.exists()
    cfg=dict(inputs=inputs,tasks=tasks,reused=reused,blocked=blocked,paths=paths,
             archive=str(ARCH),mm=native['upstream'],cg=cg['upstream'],
             versions={n:version(n) for n in ('torch','numpy','scikit-learn','xgboost','lassonet','pytorch-lightning')},
             sources={str(f):sha(f) for f in [*files(),*sorted(b.SRC.glob('*.py'))]},hours=hours,
             workers={'vae':4,'cg':1,'classical':1,'neural':1})
    verify_sources(cfg)
    print('preflight',len(inputs),len(reused),len(blocked),{k:len(v) for k,v in tasks.items()},flush=True)
    return cfg


def get_design():
    assert sha(DESIGN)==read(ENTRY)['design']
    d=read(DESIGN)
    verify_sources(d)
    return d


def selector(queue,slot):
    cfg=get_design()
    import benchmark_selectors as s
    import numpy as np
    import torch
    torch.set_num_threads(1)
    if queue=='neural':
        assert torch.cuda.is_available()
    else:
        assert not torch.cuda.is_available()
    for name,m in cfg['tasks'][queue][slot::cfg['workers'][queue]]:
        key=name+'-'+m
        prefix=RAW/key
        rec=cfg['inputs'][name]
        if prefix.with_suffix('.start').exists():
            continue
        if time.time()>=read(ENTRY)['stop_select']:
            break
        assert sha(CACHE/(name+'.npz'))==rec['sha']
        started=time.time()
        save(prefix.with_suffix('.start'),dict(pid=os.getpid(),time=started,sha=rec['sha']))
        print('start',key,flush=True)
        path=prefix.with_suffix('.npz')
        def dump(**arrays):
            with path.open('xb') as stream:
                np.savez_compressed(stream,**arrays)
        try:
            idx,meta=s.select((name,m),rec,cfg['paths'],dump)
            assert np.issubdtype(idx.dtype,np.integer)
            assert idx.shape==(rec['info']['k'],) and len(set(idx))==len(idx)
            assert 0<=idx.min()<=idx.max()<rec['info']['d']
            with np.load(path) as z:
                assert np.array_equal(z['idx'],idx)
            result=dict(name=name,method=m,input=rec['sha'],sha=sha(path),chosen=idx.tolist(),
                        meta=meta,seconds=time.time()-started)
            save(prefix.with_suffix('.json'),result)
            print('selected',key,round(result['seconds'],1),flush=True)
        except Exception:
            save(prefix.with_suffix('.error'),dict(time=time.time(),trace=traceback.format_exc()))
            print('failed',key,traceback.format_exc()[-300:],flush=True)
        import gc
        gc.collect()


def evaluate(suite,keys):
    import optree
    import generative_bench as b
    import numpy as np
    cfg=get_design()
    assert b.MODE=='score-'+suite
    assert b.sklearn.__version__==b.read(b.OUT/suite/'freeze.json')['config']['sklearn']
    import benchmark_inputs as bi
    if suite=='noise':
        from multiclass_p0 import mc,CASE,data_for
        from higgs_hpo_data import Higgs,CASES,case_name
        os.chdir(ARCH)
        modules=mc.upstream(mc.REPO,mc.DATA)
    for key in keys:
        if time.time()>=read(ENTRY)['deadline']:
            break
        path=SCORED/key
        src=RAW/(key+'.json')
        record=read(src)
        name=record['name']
        rec=cfg['inputs'][name]
        info=rec['info']
        assert rec['suite']==suite and record['input']==rec['sha'] and record['sha']==sha(src.with_suffix('.npz'))
        idx=np.array(record['chosen'])
        assert len(idx)==len(set(idx))==info['k']
        if suite=='noise':
            idx=np.sort(idx)
        save(path.with_suffix('.start'),dict(time=time.time(),selection=sha(src)))
        try:
            if suite=='rf':
                b.REAL=(name,)
                n,x,y,k,details,other=next(b.rf())
                bi.verify(n,x,y,k,details,info)
            elif name.startswith('higgs-'):
                case,=[i for i,c in enumerate(CASES) if 'higgs-'+case_name(*c)==name]
                other=Higgs(case)
                assert other.fingerprint==info['train'] and b.real.digest(other.y['test'])==info['split']
                x=y=None
            else:
                old,raw,labels,meta,norm,_=data_for(name,CASE,modules)
                assert old['train']==info['train'] and b.real.digest(labels['test'])==info['split']
                other=(modules,raw,labels,meta,norm)
                x=y=None
            metrics,arrays=b.evaluate(suite,info,x,y,other,idx)
            assert np.isfinite(arrays['pred']).all()
            with path.with_suffix('.npz').open('xb') as dst:
                np.savez_compressed(dst,idx=idx,**arrays)
            save(path.with_suffix('.json'),dict(metrics,subset=sha(src),saved=sha(path.with_suffix('.npz'))))
            print('scored',key,flush=True)
            del x,y,other,arrays
        except Exception:
            save(path.with_suffix('.error'),dict(time=time.time(),trace=traceback.format_exc()))
            print('score failed',key,traceback.format_exc()[-300:],flush=True)


def supervise():
    import psutil
    d=read(DESIGN)
    verify_sources(d)
    assert not ENTRY.exists()
    RAW.mkdir()
    SCORED.mkdir()
    (OUT/'logs').mkdir()
    start=time.time()
    deadline=start+3600*d['hours']
    save(ENTRY,dict(design=sha(DESIGN),time=start,pid=os.getpid(),stop_select=deadline-900,deadline=deadline))
    all_jobs=sum(d['tasks'].values(),[])
    running={}
    logs={}
    blocked=set()
    def spawn(tag,args,cuda):
        fp=(OUT/'logs'/(tag+'.log')).open('ab')
        env=dict(os.environ)
        if not cuda:
            env['CUDA_VISIBLE_DEVICES']='-1'
        cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),args[0],str(ARCH),*args[1:]]
        running[tag]=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=fp,stderr=subprocess.STDOUT,
                                      creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        logs[tag]=fp
    def stop(tag,reason):
        proc=running[tag]
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        print(tag,reason,flush=True)
    def selected(queue,slot):
        tasks=d['tasks'][queue][slot::d['workers'][queue]]
        return all((RAW/(n+'-'+m+'.start')).exists() for n,m in tasks)
    def ready(suite):
        return [n+'-'+m for n,m in all_jobs if d['inputs'][n]['suite']==suite and
                (RAW/(n+'-'+m+'.json')).exists() and not (SCORED/(n+'-'+m+'.start')).exists()]
    def status(done):
        count=lambda root,suffix:len(list(root.glob('*.'+suffix)))
        row=dict(time=time.time(),finished=done,design=sha(DESIGN),deadline=deadline,
                 processes={tag:p.pid for tag,p in running.items()},reused=len(d['reused']),
                 not_admitted=d['blocked'],planned=len(all_jobs),
                 started=count(RAW,'start'),selected=count(RAW,'json'),failed=count(RAW,'error'),
                 score_started=count(SCORED,'start'),scored=count(SCORED,'json'),score_failed=count(SCORED,'error'))
        tmp=OUT/'progress.tmp'
        save(tmp,row)
        tmp.replace(OUT/'progress.json')
        return row
    while time.time()<deadline:
        for tag,proc in list(running.items()):
            if proc.poll() is None:
                try:
                    rss=psutil.Process(proc.pid).memory_info().rss
                except psutil.Error:
                    continue
                if rss>12*2**30 or (psutil.virtual_memory().available<4*2**30 and rss>5*2**30):
                    stop(tag,'memory guard')
                elif time.time()>=deadline-900 and not tag.startswith('score'):
                    stop(tag,'selection limit')
                else:
                    continue
            logs.pop(tag).close()
            running.pop(tag)
            if proc.returncode:
                blocked.add(tag)
                print('worker stopped',tag,proc.returncode,flush=True)
        if time.time()<deadline-900:
            for queue,count in d['workers'].items():
                for slot in range(count):
                    tag=queue+str(slot)
                    if tag not in running and tag not in blocked and not selected(queue,slot):
                        spawn(tag,['select',queue,str(slot)],queue=='neural')
        for suite in ('rf','noise'):
            tag='score-'+suite
            if tag in blocked or tag in running or (suite=='noise' and 'neural0' in running):
                continue
            pending=ready(suite)
            if pending:
                spawn(tag,[tag,*pending],suite=='noise')
        status(False)
        if not running:
            break
        time.sleep(6)
    for tag in list(running):
        stop(tag,'deadline')
        logs.pop(tag).close()
        running.pop(tag)
    save(OUT/'done.json',status(True))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode in ('check','freeze'):
        design=preflight(float(sys.argv[3]))
        if mode=='freeze':
            save(DESIGN,design)
            print('freeze',sha(DESIGN))
    elif mode=='select':
        selector(sys.argv[3],int(sys.argv[4]))
    elif mode in ('score-rf','score-noise'):
        evaluate(mode.split('-')[1],sys.argv[3:])
    elif mode=='run':
        supervise()
    else:
        raise ValueError(mode)
