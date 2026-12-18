"""Continue only untouched MarkerMap and GlobalGate requests after the ConcreteVAE stop."""
import sys
import os
import time
import tempfile
import gc
import io
import traceback
import subprocess
import contextlib
from pathlib import Path

import author_bench as a

b=a.b
np=b.np
parent=a.OUT
out=parent/'unstarted'
V=('MarkerMap','GlobalGate')
slots=a.WORKERS
read=b.read
sha=b.hash_file


def inventory():
    first=read(parent/'design.json')
    assert first==a.design()
    assert sha(parent/'design.json')==read(parent/'start.json')['design']
    raw=parent/'raw'
    success=sorted(p.stem for p in raw.glob('*.json'))
    failures=sorted(p.stem for p in raw.glob('*.error'))
    started={p.stem for p in raw.glob('*.start')}
    assert set(success).isdisjoint(failures) and set(success+failures)==started
    assert len(failures)==3*slots
    assert all(n.endswith('-ConcreteVAE') and 'isfinite(val)' in read(raw/(n+'.error'))['trace'] for n in failures)
    jobs=[(n,m) for n in first['inputs'] for m in V if n+'-'+m not in started]
    assert len(jobs)+sum(not n.endswith('-ConcreteVAE') for n in success)==248
    return dict(parent=sha(parent/'design.json'),wrapper=sha(Path(__file__)),inputs=first['inputs'],
                original={p.name:sha(p) for p in raw.iterdir()},jobs=[list(job) for job in jobs],
                start=read(parent/'start.json')['time'],limit=first['limit'],failures=failures)


def train(slot):
    import author_vae as v
    b.torch.set_num_threads(1)
    fixed=read(out/'design.json')
    assert fixed['wrapper']==sha(Path(__file__)) and fixed['parent']==sha(parent/'design.json')
    data=read(parent/'design.json')['inputs']
    net=v.load(a.SRC)
    failed=0
    for name,method in fixed['jobs'][slot::slots]:
        assert time.time()-fixed['start']<fixed['limit']
        task=name+'-'+method
        assert not (parent/'raw'/(task+'.start')).exists()
        src=parent/'data'/(name+'.npz')
        rec=data[name]
        info=rec['info']
        assert sha(src)==rec['sha']
        with np.load(src) as z:
            x,y=z['x'],z['y']
        dest=out/'raw'/task
        b.save(dest.with_suffix('.start'),dict(time=time.time(),slot=slot))
        cwd=Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as d:
                os.chdir(d)
                try:
                    with contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO()):
                        ix,meta=v.fit(a.SRC,net,method,x,y,info['k'],info['seed'])
                finally:
                    os.chdir(cwd)
            assert 25<=meta['epochs']<=100 and meta['steps']==meta['epochs']*((meta['train_rows']+63)//64)
            b.save(dest.with_suffix('.json'),dict(**meta,name=name,chosen=ix.tolist(),input=rec['sha']))
            print(slot,task,meta['epochs'],meta['seconds'],flush=True)
        except Exception as ex:
            b.save(dest.with_suffix('.error'),dict(error=repr(ex),trace=traceback.format_exc(),input=rec['sha']))
            failed+=1
            if failed>=3:
                raise
        gc.collect()


def launch():
    fixed=read(out/'design.json')
    assert fixed==inventory()
    (out/'raw').mkdir()
    b.save(out/'start.json',dict(time=time.time(),design=sha(out/'design.json')))
    args=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker',str(b.REF),str(a.SRC)]
    processes=[subprocess.Popen(args+[str(i)]) for i in range(slots)]
    codes=[p.wait() for p in processes]
    assert codes==[0]*slots,codes
    assert fixed==inventory()
    for name,method in fixed['jobs']:
        dest=out/'raw'/(name+'-'+method)
        assert dest.with_suffix('.json').is_file()!=dest.with_suffix('.error').is_file()
    b.save(out/'done.json',dict(time=time.time(),count=len(fixed['jobs'])))


if __name__=='__main__':
    if b.MODE=='freeze':
        fixed=inventory()
        out.mkdir()
        b.save(out/'design.json',fixed)
        print('unstarted',len(fixed['jobs']),sha(out/'design.json'))
    elif b.MODE=='run':
        launch()
    elif b.MODE=='worker':
        train(int(sys.argv[4]))
    elif b.MODE.startswith('score-'):
        # All real inputs follow the synthetic panel and were unstarted at stop.
        assert (out/'done.json').exists()
        suite=b.MODE.split('-')[1]
        assert all([n,m] in read(out/'design.json')['jobs'] for n in a.SUBSETS[suite] for m in V)
        a.OUT=out
        a.VAE=V
        cfg=read(parent/'design.json')
        for name in a.SUBSETS[suite]:
            assert cfg['inputs'][name]['info']==read(b.OUT/suite/'freeze.json')['inputs'][name]
        assert read(out/'design.json')['inputs']==cfg['inputs']
        a.evaluate(suite)
