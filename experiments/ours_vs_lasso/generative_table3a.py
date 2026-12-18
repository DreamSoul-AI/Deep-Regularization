"""Score the exact same fixed subsets in paper Table 3A column order, without selection."""
import time
from pathlib import Path

import generative_bench as b

assert b.MODE in ('freeze-3a','score-3a')
src=b.OUT/'noise'
dest=b.OUT/'table3a'
dest.mkdir(exist_ok=True)
old=b.read(src/'freeze.json')
assert old['config']['source']==b.reference()
assert b.read(src/'score.done.json')['count']==26
items={}
for name,rec in old['inputs'].items():
    if name.startswith('higgs-'):
        continue
    anchor=b.read(b.DOC/f'multiclass/p0/auto-admm/{name}/lock.json')
    assert (anchor['train_hash'],anchor['k'],anchor['mlp_config'],anchor['mlp_seed'])==(
        rec['train'],rec['k'],rec['config'],1)
    for m in b.METHODS:
        key=name+'-'+m
        p=src/(key+'-select.npz')
        assert b.hash_file(p)==b.read(p.with_suffix('.json'))['sha256']
        with b.np.load(p) as a:
            idx=b.np.sort(a['idx'])
        assert len(b.np.unique(idx))==rec['k']
        items[key]=dict(cols=idx.tolist(),source=b.hash_file(p))
assert len(items)==14
lock=dict(items=items,parent=b.hash_file(src/'freeze.json'),script=b.hash_file(Path(__file__)),
          rule='Ascending original column index for every selected subset',
          executable=b.hash_file(b.SRC/'table3_auto_admm.py'),mlp_seed=1,limit_seconds=2400)
if b.MODE=='freeze-3a':
    b.save(dest/'freeze.json',lock)
    print('Table 3A: 14 fixed subsets verified')
else:
    assert lock==b.read(dest/'freeze.json')
    start=time.time()
    b.save(dest/'score.start.json',dict(start=start,freeze=b.hash_file(dest/'freeze.json')))
    cases=b.noise()
    for j in range(7):
        name,x,y,k,info,other=next(cases)
        rec=old['inputs'][name]
        assert rec['x']==b.real.digest(x) and rec['y']==b.real.digest(b.np.asarray(y,dtype=b.np.int64).ravel())
        assert all(rec[key]==value for key,value in info.items())
        for m in b.METHODS:
            assert time.time()-start<2400
            key=name+'-'+m
            ts=time.time()
            idx=b.np.array(items[key]['cols'])
            result,extra=b.evaluate('noise',info,x,y,other,idx)
            path=dest/(key+'-score.npz')
            with path.open('xb') as f:
                b.np.savez_compressed(f,idx=idx,**extra)
            b.save(path.with_suffix('.json'),dict(name=name,method=m,sha256=b.hash_file(path),
                                               seconds=time.time()-ts,**result))
            print(key,round(time.time()-ts,2),flush=True)
    assert time.time()-start<2400
    b.save(dest/'score.done.json',dict(count=14,end=time.time()))
