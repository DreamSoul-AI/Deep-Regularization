"""Make nested redacted training sets from the verified original data only."""
from pathlib import Path
import torch
import numpy as np
from . import ssl_two_columns as s
from . import few_noise_ssl as few

BUDGETS = (2,3,5,8,10,20,40,70)
WIDTHS = (2,7,12,32,64,128)
OLD = {(k,d) for k in (5,10,70) for d in (2,7,12)}
NEW = [(k,d) for d in WIDTHS for k in BUDGETS if (k,d) not in OLD]
INPUTS = 'ssl-two-columns-20261226-final-grid-inputs'


def build(approved):
    out = s.output_path(approved, INPUTS)
    out.mkdir()
    records=[]
    for c,coords,y,split in s.all_inputs():
        seed = s.case_seed(c)
        name = c['name']
        path = s.ORIGINAL/'cases'/(name+'.npz')
        if s.sha(path)!=c['sha256']:
            raise ValueError(path)
        with np.load(path, allow_pickle=False) as raw:
            x = raw['x'][:,:128].copy()
        if not np.array_equal(coords,x[:,:2]) or not np.all(abs(x)<=1):
            raise ValueError(name)
        ids = np.random.default_rng(seed).permutation(split['train'])
        for k in BUDGETS:
            li,ui = ids[:k],ids[k:]
            if k in (5,10,70):
                with np.load(approved/few.PREP/f'{name}-{k}.npz',allow_pickle=False) as prior:
                    assert np.array_equal(prior['x'],x[li,:12])
                    assert np.array_equal(prior['y'],y[li])
                    assert np.array_equal(prior['aux'],x[ui,:12])
            file = out/f'{name}-{k}.npz'
            with file.open('xb') as stream:
                np.savez(stream,x=x[li],y=y[li],aux=x[ui],test=x[split['test']])
            records.append(dict(name=name,seed=seed,k=k,file=file.name,sha=s.sha(file),
                                source=c['sha256'],labeled=s.fingerprint(li),hidden=s.fingerprint(ui)))
    s.save_json(out/'manifest.json',records)
    print(len(records),s.sha(out/'manifest.json'),torch.cuda.is_initialized())


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--approved',type=Path,required=True)
    build(p.parse_args().approved)
