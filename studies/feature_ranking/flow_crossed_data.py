"""Shared data/manifest contract for the crossed initialization study.

Importing this module is standard-library-only. Data loading initializes Torch
before NumPy on Windows, but performs no model construction or inference.
"""

import csv
from hashlib import sha256
import json
from pathlib import Path


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def load_plan(path):
    path=Path(path)
    protocol=read(path/'protocol.json')
    assert protocol['dimension']==2048 and protocol['data_seeds']==protocol['initialization_seeds']==[0,1,2]
    with (path/'jobs.csv').open() as f:jobs=list(csv.DictReader(f))
    cases=read(path/'data-cases.json');locks=read(path/'evaluation-lock.json')
    identities=set()
    for row in jobs:
        key=(row['task'],int(row['data_seed']),int(row['initialization_seed']),int(row['fold']),row['arm'])
        assert key not in identities;identities.add(key)
        meta=cases[row['case']]
        expected=sha256(json.dumps(meta,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        assert row['metadata_sha256']==expected
        assert key[:2]==(meta['task'],meta['data_seed']) and key[3]==meta['fold']
        assert int(row['head_seed'])==177+key[2]
        assert row['training_enabled']=='False'
        assert (key[1]==key[2])==bool(row['reusable_result'])
        if key[1]!=key[2]:assert not row['warm_checkpoint'] and not row['short_checkpoint'] and not row['long_checkpoint']
        assert not set(locks[row['case']]['common_high_noise_positions'])&set(meta['support'])
    expected={(t,d,i,f,a) for t in ('ring','xor') for d in range(3) for i in range(3) for f in range(6)
              for a in ('direct_ce','gaussian_endpoint_mse','discrete_posterior_ce')}
    assert identities==expected and len(cases)==len(locks)==36
    return jobs,cases,locks


def load_arrays(meta):
    import torch  # Initialize first; this is not a model or a CUDA operation.
    import numpy as np
    from .ranking_seed_sweep import generate_cases
    from .prepare_discrete_label_comparison import fingerprint

    seed,fold,task=meta['data_seed'],meta['fold'],meta['task']
    if seed==0:
        source=Path(meta['source_512']);assert digest(source)==meta['source_sha256']
        with np.load(source,allow_pickle=False) as f:case={k:f[k].copy() for k in ('x','y','train','test')}
    else:
        case=next(c for f,c in enumerate(generate_cases(seed,task,512)) if f==fold)
    task_index=1 if task=='ring' else 0
    stock=(2*np.random.default_rng(np.random.SeedSequence([seed,512,task_index])).random((1000,1536))-1).astype(np.float32)
    raw=np.column_stack((case['x'].astype(np.float32),stock))
    expected_y=(abs(.5*np.sqrt(raw[:,0]**2+raw[:,1]**2)-.35)<=.1151 if task=='ring' else raw[:,0]*raw[:,1]<=0)
    assert np.array_equal(expected_y,case['y'].astype(bool))
    order=np.random.default_rng(15).permutation(case['train'])
    parts=dict(train=order[128:],val=order[:128],test=case['test'])
    assert fingerprint(raw)==meta['raw_x_sha256'] and fingerprint(case['y'])==meta['y_sha256']
    assert {k:fingerprint(v) for k,v in parts.items()}==meta['split_sha256']
    permutation=np.asarray(meta['permutation']);assert np.array_equal(np.sort(permutation),np.arange(2048))
    assert np.flatnonzero(permutation<2).tolist()==meta['support']
    x=raw[:,permutation].copy();y=case['y'].astype(np.int64)
    return {k:x[v].copy() for k,v in parts.items()},{k:y[v].copy() for k,v in parts.items()}


def noise_pairs(meta,lock):
    import torch  # Match project Windows initialization order.
    import numpy as np
    pool=[j for j in range(2048) if j not in meta['support']]
    pairs=np.random.default_rng(lock['random_noise_seed']).choice(pool,16,replace=False).reshape(8,2).tolist()
    if lock['random_noise_pairs'] is not None:assert pairs==lock['random_noise_pairs']
    return pairs


def index_path(output,row):
    return Path(output)/f"{row['task']}-data{row['data_seed']}-init{row['initialization_seed']}-fold{row['fold']}"/f"{row['arm']}-index.json"


def validate_lease(path,pid):
    if path is None:raise RuntimeError('Execution requires a live shared-GPU registration receipt')
    value=read(path);record=value.get('record',{})
    assert value.get('decision') in ('running','started','active')
    assert record.get('state')=='running' and record.get('pool')=='local'
    assert str(record.get('job','')).startswith(f'pid:{pid}@'),'Registration belongs to another process'
    return record


def progress(output,**fields):
    path=Path(output)/'execution-progress.json'
    temp=path.with_suffix('.json.partial')
    temp.write_text(json.dumps(fields,indent=2),encoding='utf-8');temp.replace(path)


def failure(output,error):
    output=Path(output)
    context=read(output/'execution-progress.json') if (output/'execution-progress.json').exists() else {}
    (output/'failure.json').write_text(json.dumps(dict(status='failed',context=context,error=repr(error)),indent=2),encoding='utf-8')
