"""Check the native Pearson mRMR interface before fitting an infeasible top-k request."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from pymrmre import mrmr
from sklearn.preprocessing import StandardScaler
from real_benchmark import load_nips, digest

p = argparse.ArgumentParser()
p.add_argument('--base',type=Path,required=True)
args = p.parse_args()
sys.path.insert(0,str((args.base/'Feature-Selection-Benchmark').resolve()))
from src.core import run_fs_method

x, y, _, _ = load_nips(args.base/'data','dexter')
x = StandardScaler(copy=False).fit_transform(x)
zero = np.all(x==0,axis=0)
d = x.shape[1]
record = dict(dataset='dexter', rows=len(y), columns=d, k=d//2, training_hash=digest(y.astype(np.int64)),
              all_zero_after_scaling=int(zero.sum()), upper_bound=int((~zero).sum()), probes=[])
assert record['upper_bound'] < record['k']
for dim in [24, 48, 95]:
    k = dim//2
    support = np.flatnonzero(~zero[:dim])
    a = x[:,:dim].copy()
    names = mrmr.mrmr_ensemble(features=pd.DataFrame(a,columns=[f'x{i}' for i in range(dim)]),
              targets=pd.DataFrame({'y':y}),solution_length=k,solution_count=1).iloc[0][0]
    assert len(names)==k and 'y' in names
    assert all(int(n[1:]) in support for n in names if n!='y')
    try:
        run_fs_method('dexter','mrmr',a,a,y,a,a,k,_2k=False)
    except ValueError as error:
        msg = str(error)
        assert 'invalid literal for int' in msg
    else:
        raise AssertionError('Native method accepted the target placeholder')
    record['probes'].append(dict(d=dim,k=k,nonzero=len(support),target_fallbacks=names.count('y'),
                                 error=msg))
print(record,flush=True)
Path('docs/ours-vs-lasso/binary-main/dexter-mrmr-check.json').write_text(
    json.dumps(record,indent=2),encoding='utf8')
