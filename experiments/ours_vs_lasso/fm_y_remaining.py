"""Ten original identities after a CUDA stop. Never start the failed identity again."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from . import fm_y_mask as m

w, f, read, sha = m.w, m.f, m.read, m.sha
OUT=m.OUT.with_name('fm_y_remaining_20261216')
LOCK=OUT/'design.json'
STATE=OUT/'state.json'
PLAN=f.ROOT/'docs/plans/PLAN_20261216_Y_MASK_UNSTARTED.md'
ERROR='26121623-Release-2000'


def design():
    assert read(m.LOCK)==m.design()
    original=read(m.STATE)
    assert original['status']=='stopped' and original['design']==sha(m.LOCK)
    assert original['current']==ERROR and 'CUDA error: unknown error' in original['error']
    jobs=[(k,a) for k in w.CASES for a in m.ARMS]
    ids=['-'.join(pair) for pair in jobs]
    assert ids[21]==ERROR and ids[:21]==list(original['fits'])
    assert set(ids[:21])=={p.stem for p in (m.OUT/'raw').glob('*.npz')}
    for name,rec in original['fits'].items():
        assert sha(m.OUT/'raw'/(name+'.npz'))==rec['sha']
    assert read(w.OUT/'state.json')['status']=='done'
    return dict(parent={p.relative_to(m.OUT).as_posix():sha(p) for p in m.OUT.rglob('*') if p.is_file()},
                jobs=[list(pair) for pair in jobs[22:]],start=original['start'],limit=read(m.LOCK)['limit'],
                code=sha(Path(__file__)),plan=sha(PLAN),warm=sha(w.OUT/'verified.json'))


def run():
    fixed=read(LOCK)
    assert fixed==design()
    (OUT/'raw').mkdir()
    state=dict(status='running',start=time.time(),design=sha(LOCK),fits={})
    def save():
        state['since_parent']=time.time()-fixed['start']
        f.util.save(STATE,state)
        if state['since_parent']>fixed['limit']:
            raise TimeoutError()
    try:
        save()
        original=read(w.OUT/'design.json')
        with torch.cuda.stream(torch.cuda.Stream()):
            draws,tag=f.path.schedule(512,f.D,'cuda')
            assert tag==original['draws']
            for key,arm in fixed['jobs']:
                task=key+'-'+arm
                assert task!=ERROR and not (m.OUT/'raw'/(task+'.npz')).exists()
                state['current']=task
                save()
                data=w.data_for(key)
                ref=original['cases'][key]
                assert f.util.digest(data)==ref['input']
                x,y=[torch.from_numpy(data[t]).cuda() for t in ('x','y')]
                a=f.arrays(x,y,draws)
                base=w.restored(key)
                pre=f.warm(base,m.schedule(a,arm),'FM')
                warm=f.util.digest(pre[0].state_dict())
                values,model=f.sparse(pre,a,'PQI')
                assert f.util.digest(base.state_dict())==ref['start']
                p=OUT/'raw'/(task+'.npz')
                with p.open('xb') as stream:
                    np.savez_compressed(stream,**values)
                state['fits'][task]=dict(x=ref['start'],warm=warm,model=model,sha=sha(p))
                save()
                print(len(state['fits']),task,state['since_parent'],flush=True)
        assert len(state['fits'])==10 and fixed==design()
        state['status']='done'
        save()
    except BaseException as ex:
        state.update(status='stopped',error=repr(ex))
        f.util.save(STATE,state)
        raise


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='freeze':
        fixed=design()
        OUT.mkdir()
        with LOCK.open('x') as out:
            json.dump(fixed,out,indent=2)
        print(sha(LOCK),fixed['jobs'])
    elif sys.argv[1]=='run':
        run()
    elif sys.argv[1]=='report':
        from .report_y_remaining import report
        report()
    else:
        raise ValueError(sys.argv[1])
