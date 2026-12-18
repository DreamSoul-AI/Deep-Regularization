"""Close the two previously stopped batches, locking each previously untouched identity."""
from pathlib import Path
import subprocess
import sys
import time

import author_unstarted as prev

a, b, np = prev.a, prev.b, prev.np
root, second = prev.parent, prev.out
out = root / 'remaining'
sha, read = prev.sha, prev.read
plan = b.ROOT/'docs/plans/PLAN_20261216_AUTHOR_REMAINING.md'


def finished(folder):
    raw = folder/'raw'
    assert sha(folder/'design.json') == read(folder/'start.json')['design']
    starts = {p.stem for p in raw.glob('*.start')}
    accepted = {p.stem for p in raw.glob('*.json')}
    failed = {p.stem for p in raw.glob('*.error')}
    assert not accepted & failed and starts == accepted | failed
    for name in failed:
        assert 'isfinite(val)' in read(raw/(name+'.error'))['trace']
    return starts


def inventory():
    assert prev.inventory() == read(second/'design.json')
    first, later = finished(root), finished(second)
    assert first.isdisjoint(later)
    parent = read(second/'design.json')
    jobs = [entry for entry in parent['jobs'] if '-'.join(entry) not in later]
    assert len(jobs) + len(later) == len(parent['jobs']) and jobs
    assert all('-'.join(job) not in first for job in jobs)
    records = {str(p.relative_to(root)): sha(p) for folder in [root, second]
               for p in [folder/'start.json',folder/'design.json',*(folder/'raw').iterdir()]}
    return dict(parent=parent['parent'], wrapper=sha(Path(prev.__file__)),
                locks=records, controller=sha(Path(__file__)), protocol=sha(plan),
                jobs=jobs, start=parent['start'], limit=parent['limit'])


def check():
    recipe = read(out/'design.json')
    assert recipe['controller'] == sha(Path(__file__)) and recipe['protocol'] == sha(plan)
    assert all(sha(root/name) == digest for name, digest in recipe['locks'].items())
    assert recipe['wrapper'] == sha(Path(prev.__file__))
    for name, method in recipe['jobs']:
        for folder in (root, second):
            assert not any((folder/'raw').glob(name+'-'+method+'.*'))
    return recipe


def execute():
    assert inventory() == check()
    (out/'raw').mkdir()
    b.save(out/'start.json',dict(time=time.time(),design=sha(out/'design.json')))
    cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker',str(b.REF),str(a.SRC)]
    procs=[subprocess.Popen(cmd+[str(i)]) for i in range(prev.slots)]
    codes=[p.wait() for p in procs]
    fixed=check()
    attempted=finished(out)
    assert attempted.issubset({'-'.join(job) for job in fixed['jobs']})
    if not any(codes):
        assert len(attempted)==len(fixed['jobs'])
    b.save(out/'closed.json',dict(end=time.time(),codes=codes,count=len(attempted),
                                   omitted=len(fixed['jobs'])-len(attempted)))
    print(read(out/'closed.json'))
    if any(codes):
        raise SystemExit(1)


def downstream(suite):
    check()
    assert (out/'closed.json').is_file()
    frozen = read(b.OUT/suite/'freeze.json')
    assert b.reference()==frozen['config']['source']
    if suite=='rf':
        b.REAL=tuple(a.SUBSETS[suite])
    b.save(out/(suite+'.start.json'),dict(start=time.time()))
    counted=[]
    for name,x,y,k,info,other in dict(rf=b.rf,noise=b.noise)[suite]():
        assert name in a.SUBSETS[suite]
        cfg=read(root/'design.json')['inputs'][name]
        assert cfg['info']==frozen['inputs'][name] and k==cfg['info']['k']
        a.identity(x,y,cfg['info'])
        for method in prev.V:
            key=name+'-'+method
            found=[f/'raw'/(key+'.json') for f in (root,second,out) if (f/'raw'/(key+'.json')).exists()]
            if not found:
                continue
            src,=found
            result=read(src)
            assert result['input']==cfg['sha'] and result['method']==method
            idx=np.array(result['chosen'])
            if suite=='noise':
                idx=np.sort(idx)
            dest=out/'predictions'/key
            dest.parent.mkdir(exist_ok=True)
            b.save(dest.with_suffix('.start'),dict(time=time.time()))
            scores,arrays=b.evaluate(suite,info,x,y,other,idx)
            with dest.with_suffix('.npz').open('xb') as stream:
                np.savez_compressed(stream,idx=idx,**arrays)
            b.save(dest.with_suffix('.json'),dict(scores,subset=sha(src),saved=sha(dest.with_suffix('.npz'))))
            counted.append(key)
            print(key,'scored')
        if name==a.SUBSETS[suite][-1]:
            break
    b.save(out/(suite+'.done.json'),dict(end=time.time(),scored=counted))


if __name__=='__main__':
    if b.MODE=='freeze':
        data=inventory()
        out.mkdir()
        b.save(out/'design.json',data)
        print('untouched',len(data['jobs']),sha(out/'design.json'))
    elif b.MODE=='run':
        execute()
    elif b.MODE=='worker':
        check()
        prev.out=out
        prev.train(int(sys.argv[4]))
    elif b.MODE.startswith('score-'):
        downstream(b.MODE.split('-')[1])
