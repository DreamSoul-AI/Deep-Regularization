"""Prepare 5/10/70-label training files on the original coordinates. No CUDA."""
from pathlib import Path

import torch
import numpy as np

from . import ssl_two_columns as s
from . import softmatch_two_columns as sm

PREP = 'ssl-two-columns-20261226-few-noise-inputs'
BUDGETS = (5,10,70)


def partition(train, seed, k):
    if k not in BUDGETS:
        raise ValueError(k)
    indices = np.random.default_rng(seed).permutation(train)
    return indices[:k], indices[k:]


def build(approved):
    dest = s.output_path(approved, PREP)
    if s.sha(approved/sm.PREP/'manifest.json') != sm.MANIFEST:
        raise RuntimeError('Redacted reference changed')
    dest.mkdir()
    records = []
    for c, coords, y, split in s.all_inputs():
        name, seed = c['name'], s.case_seed(c)
        original = s.ORIGINAL/'cases'/(name+'.npz')
        if s.sha(original) != c['sha256']:
            raise RuntimeError(name)
        with np.load(original, allow_pickle=False) as source:
            x = source['x'][:,:12].copy()
        if not np.array_equal(x[:,:2],coords) or not np.all(abs(x)<=1):
            raise ValueError(name)
        test = x[split['test']]
        for k in BUDGETS:
            li, ui = partition(split['train'], seed, k)
            if k == 70:
                with np.load(approved/sm.PREP/(name+'.npz'), allow_pickle=False) as prev:
                    assert np.array_equal(x[li,:2],prev['labeled_x'])
                    assert np.array_equal(x[ui,:2],prev['unlabeled_x'])
                    assert np.array_equal(test[:,:2],prev['test_x'])
                    assert np.array_equal(y[li],prev['labeled_y'])
            path = dest/f'{name}-{k}.npz'
            with path.open('xb') as f:
                np.savez(f,x=x[li], y=y[li], aux=x[ui], test=test)
            records.append(dict(name=name,seed=seed,k=k,file=path.name,sha=s.sha(path),
                                original=c['sha256'],labeled=s.fingerprint(li),hidden=s.fingerprint(ui)))
    s.save_json(dest/'manifest.json',records)
    print(len(records),s.sha(dest/'manifest.json'),torch.cuda.is_initialized())


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--approved',type=Path,required=True)
    build(p.parse_args().approved)
