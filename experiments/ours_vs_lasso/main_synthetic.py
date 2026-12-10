"""Matched full-fold synthetic ranking. No benchmark test rows reach a selector."""
import argparse
import contextlib
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from sklearn.model_selection import KFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from baseline_suite import ATTRIBUTIONS, metrics
from real_benchmark import load_flow

TASKS = {'xor': 2, 'ring': 2, 'ring+xor': 4, 'ring+xor+sum': 6}
DIMS = [128, 256, 512, 1024, 2048]
SEED = 51966
OUT = Path('.tmp/binary-main/synthetic')
REF = Path('docs/ours-vs-lasso/current-dropout')
INDEX = {(r['dimension'], r['task'], r['fold']): r['case_sha256']
         for name in ['results.jsonl', 'highdim/results.jsonl']
         for r in map(json.loads, (REF/name).read_bytes().splitlines())}


def digest(**arrays):
    h = hashlib.sha256()
    for name, a in sorted(arrays.items()):
        h.update(repr((name, a.shape, a.dtype.str)).encode('ascii'))
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def cases(generator, task, d, seed=0):
    np.random.seed(seed)
    x, knock, y = generator.generate_dataset(task, 1000, d)
    x = 2*x - 1
    for fold, (train, test) in enumerate(KFold(6).split(x)):
        # Remaining column permutations cannot depend on the fitting RNG.
        perm = np.random.permutation(d)
        state = np.random.get_state()
        sha = digest(x=x, y=y, train=train, test=test, permutation=perm)
        if seed == 0 and d != 256:
            assert sha == INDEX[d, task, fold], (task, d, fold)
        yield dict(task=task, d=d, fold=fold, sha=sha, data_seed=seed, n=len(train)), (
            x[train][:, perm], y[train], 2*knock[train][:, perm]-1,
            np.flatnonzero(perm < TASKS[task]))
        np.random.set_state(state)


def save(meta, name, score, support, start, **kwargs):
    rec = dict(**meta, method=name, seconds=time.monotonic()-start, **kwargs)
    score = np.asarray(score).reshape(-1)
    rec.update(metrics=metrics(score, support, expected_dim=meta['d']), support=support.tolist())
    path = location(meta, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.partial').open('wb') as stream:
        np.savez_compressed(stream, scores=score, record=json.dumps(rec, allow_nan=False))
    path.with_suffix('.partial').replace(path)
    print(path.stem, name, rec['metrics']['recall_at_k'], round(rec['seconds'], 2), flush=True)


def location(meta, name):
    return OUT/name/'{data_seed}-{d}-{task}-{fold}.npz'.format(**meta)


def baseline(core, method, meta, data):
    a, y, b, support = data
    names = ATTRIBUTIONS if method == 'attributions' else (
        ['rf', 'treeshap'] if method == 'forest' else [method])
    if all(location(meta, n).exists() for n in names):
        return
    seed = SEED
    np.random.seed(seed)
    torch.manual_seed(seed)
    start = time.monotonic()
    mean, sd = a.mean(0), a.std(0) + 1e-8
    x, knock = (a-mean)/sd, (b-mean)/sd
    idx = np.linspace(0, len(x)-1, 128).astype(int)
    cal = x[idx]
    with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
        if method == 'attributions':
            model = core.NNwrapper.create(meta['task'], meta['d'], 2)
            model.fit(x, y)
        if method == 'forest':
            model = core.RandomForestClassifier(n_estimators=500, n_jobs=1, random_state=seed)
            model.fit(x, y)
    for name in names:
        if location(meta, name).exists():
            continue
        with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
            if method == 'attributions':
                score = core.run_fa_method(model, cal.astype('float32'), name)
            elif name == 'rf':
                score = model.feature_importances_
            elif name == 'treeshap':
                import shap
                vals = np.asarray(shap.TreeExplainer(model).shap_values(cal))
                vals = vals[:, :, 1] if vals.shape == (*cal.shape, 2) else vals[1]
                assert vals.shape == cal.shape
                score = np.abs(vals).mean(0)
            elif name == 'fsnet':
                model = core.FSNet(core.Model(len(support), 2), meta['d'], 30, len(support), 2)
                model.fit(x, y)
                score = model.get_feature_importances()
            else:
                _, _, score, _ = core.run_fs_method(meta['task'], name, x, knock, y,
                                                    cal, knock[idx], len(support), _2k=False)
        save(meta, name, score, support, start, seed=seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', required=True, type=Path)
    p.add_argument('--methods', nargs='+', required=True)
    p.add_argument('--dims', type=int, nargs='+', default=DIMS)
    p.add_argument('--folds', type=int, nargs='+', default=list(range(6)))
    p.add_argument('--tasks', nargs='+', default=list(TASKS))
    args = p.parse_args()
    torch.set_num_threads(1)
    sys.path.insert(0, str(args.benchmark.resolve()))
    from src import data as generator
    if args.methods == ['flow']:
        api = load_flow(Path('.tmp/neurips23-cache').resolve())
    else:
        from src import core
        if 'lassonet' in args.methods:
            import lassonet
            lassonet.LassoNetClassifier = partial(lassonet.LassoNetClassifier, device='cpu')
    for method in args.methods:
        for d in args.dims:
            for task in args.tasks:
                for meta, data in cases(generator, task, d):
                    if meta['fold'] not in args.folds:
                        continue
                    if method == 'flow':
                        if location(meta, method).exists():
                            continue
                        x, y, _, support = data
                        start = time.monotonic()
                        fit = api.fit_current(x, y, seed=0, task='ring' if task=='ring' else 'xor',
                                              device='cuda')
                        save(meta, method, fit['scores'].numpy(), support, start,
                             seed=0, config=fit['config'])
                        del fit
                    else:
                        baseline(core, method, meta, data)


if __name__ == '__main__':
    main()
