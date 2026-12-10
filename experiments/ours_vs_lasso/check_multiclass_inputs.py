"""Verify both source packages and rebuild training-array fingerprints without the benchmark loader."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder

from check_multiclass_results import ROOT, NAMES, KINDS, digest

DATA = Path('.tmp/neurips23-data')
PARTS = ('train','val','test')


def extra(x, kind, n):
    rng=np.random.RandomState(0)
    k=x.shape[1]
    if kind=='random_feats':
        return rng.randn(len(x),n)
    a=rng.randint(k,size=k*9)[:n]
    if kind=='secondorder_feats':
        b=rng.randint(k,size=k*9)[:n]
        return x[:,a]*x[:,b]
    u=x[:,a]
    return u*.5 + .5*rng.randn(len(x),n)*np.nanstd(u,axis=0)


def run():
    manifest={}
    for ds in NAMES:
        folder=DATA/ds
        prefix='N' if ds in ('aloi','helena','jannis') else 'X_num'
        paths=[folder/f'{key}_{p}.npy' for key in [prefix,'y'] for p in PARTS]
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[folder/'info.json']}
        raw=np.concatenate([np.load(p) for p in paths[:3]])
        label=LabelEncoder().fit_transform(np.concatenate([np.load(p) for p in paths[3:]]))
        with np.load(ROOT/'neurips23'/ds/'split.npz') as z:
            tr=z['train']
            assert np.array_equal(z['labels'],label)
        obj=dict(package='RTDL 2021' if prefix=='N' else 'RTDL 2022',
                 files=files,raw=digest(raw),labels=digest(label),inputs={})
        for kind in KINDS:
            for pct in (50,75):
                case=f'{kind}-{pct}'
                u=extra(raw,kind,raw.shape[1]*(1 if pct==50 else 3))
                # Hash blocks in the stored order to bound memory for Covertype.
                h=hashlib.sha256()
                for start in range(0,len(tr),4096):
                    ii=tr[start:start+4096]
                    h.update(np.ascontiguousarray(np.column_stack([raw[ii],u[ii]])).view(np.uint8))
                obj['inputs'][case]=h.hexdigest()
                del u
        print(ds,raw.shape,len(tr),'verified source rows and generated all six training hashes',flush=True)
        manifest[ds]=obj
    output=ROOT/'inputs.json'
    if output.exists():
        assert json.loads(output.read_bytes())==manifest
    else:
        output.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    run()
