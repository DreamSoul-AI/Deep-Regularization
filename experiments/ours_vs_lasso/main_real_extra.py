"""Replay missing binary cells where the original selector can return k features."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from real_benchmark import load_nips, SEED, digest
import sklearn

ROOT = Path('docs/ours-vs-lasso/binary-main/extra')
CASES = {'dexter':'mrmr', 'dorothea':'relief'}


def run(base, ds, evaluate):
    ROOT.mkdir(exist_ok=True, parents=True)
    bench = base/'Feature-Selection-Benchmark'
    ref = json.loads((bench/f'results/external-data/{ds}-rf.json').read_bytes())
    x, y, xt, yt = load_nips(base/('data' if ds=='dexter' else '.tmp/fsb-real-20261205'), ds)
    assert np.array_equal(yt, ref['y'])
    method = CASES[ds]
    k = x.shape[1]//2
    path = ROOT/f'{ds}-{method}.npz'
    scale = StandardScaler(copy=False)
    x = scale.fit_transform(x)
    train = digest(y.astype(np.int64))
    start = time.monotonic()
    if not evaluate:
        if path.exists():
            return
        sys.path.insert(0,str(bench.resolve()))
        np.random.seed(SEED)
        if method=='mrmr':
            eligible = int(np.count_nonzero(np.any(x != 0, axis=0)))
            if eligible < k:
                raise ValueError(f'Pearson mRMR has at most {eligible} candidate columns for k={k}. '
                                 'See check_mrmr_budget.py for the native wrapper failure.')
            from src.core import run_fs_method
            _,_,scores,_ = run_fs_method(ds, method, x, x, y, xt, xt, k, _2k=False)
        else:
            from src.relief import relief
            scores = relief(x,y)
        assert len(scores)==x.shape[1] and np.isfinite(scores).all()
        np.savez_compressed(path, scores=scores, train=train, seconds=time.monotonic()-start)
        print(ds, 'fitted', time.monotonic()-start, flush=True)
        return
    assert np.__version__=='1.24.4' and sklearn.__version__=='1.3.2'
    with np.load(path) as f:
        assert str(f['train'])==train
        idx = np.argsort(f['scores'])[-k:]
    xt = scale.transform(xt)
    model = RandomForestClassifier(n_estimators=500,random_state=SEED,n_jobs=2)
    prob = model.fit(x[:,idx],y).predict_proba(xt[:,idx])[:,1]
    np.savez_compressed(ROOT/f'{ds}-{method}-pred.npz',selected=idx,y=yt,prob=prob)
    auc, ap = roc_auc_score(yt,prob),average_precision_score(yt,prob)
    record = dict(dataset=ds,method=method,score=float(np.sqrt(np.float32(auc)*np.float32(ap))),
                  auroc=auc,aupr=ap,test_hash=digest(yt.astype(np.int64)),k=k,seed=SEED,
                  sklearn=sklearn.__version__,numpy=np.__version__)
    path.with_suffix('.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    print(record,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--dataset',choices=list(CASES),required=True)
    p.add_argument('--evaluate',action='store_true')
    args=p.parse_args()
    run(args.base,args.dataset,args.evaluate)
