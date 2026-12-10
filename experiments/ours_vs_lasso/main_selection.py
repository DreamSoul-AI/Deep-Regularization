"""Choose regularization without benchmark test labels. Resume from score files."""
import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from real_benchmark import SEED, load_flow, load_nips, digest
from main_synthetic import TASKS, DIMS, cases, save, location
from higgs_claim_runs import put_json

DEST = Path('.tmp/binary-main')
DOC = Path('docs/ours-vs-lasso')
DEV = 1729
FACTORS = (1., .25, 2.)


def fit(api, x, y, task, factor, batch):
    from unittest.mock import patch
    recipe = 'ring' if task == 'ring' else 'xor'
    c = api.flow.PENALTIES[recipe] * factor
    with patch.object(api.flow, 'BATCH', batch):
        return api.fit_current(x, y, seed=0, task=recipe, penalty=c, device='cuda')


def syn(api, gen, flex=False):
    if flex:
        from ranking_lassoflexnet import fit_flex, FlexConfig
    else:
        decisions = {}
        for task in TASKS:
            meta, (x, y, _, support) = next(cases(gen, task, 1024, DEV))
            values = {}
            for factor in FACTORS:
                name = f'dev{factor:g}'
                path = location(meta, name)
                if not path.exists():
                    start = time.monotonic()
                    result = fit(api, x, y, task, factor, 256)
                    save(meta, name, result['scores'].numpy(), support, start, seed=0, config=result['config'])
                    del result
                with np.load(path) as f:
                    record = json.loads(str(f['record']))
                    assert record['sha'] == meta['sha']
                    values[factor] = record['metrics']['recall_at_k']
            # Before touching benchmark seed 0. Ties use the original factor first.
            decisions[task] = dict(dev=values, factor=max(FACTORS, key=values.get))
        put_json(DEST/'synthetic-dev.json', decisions)
    for d in ([128, 256, 1024, 2048] if flex else DIMS):
        for task in TASKS:
            for meta, (x, y, _, support) in cases(gen, task, d):
                name = 'flex' if flex else 'chosen'
                path = location(meta, name)
                if path.exists():
                    with np.load(path) as f:
                        r = json.loads(str(f['record']))
                        assert r['sha'] == meta['sha']
                        if not flex:
                            assert r['factor'] == decisions[task]['factor']
                    continue
                start = time.monotonic()
                if flex:
                    x = (x-x.mean(0))/(x.std(0)+1e-8)
                    scores, ckpt = fit_flex(x, y, config=FlexConfig(), device='cuda')
                    save(meta, name, scores, support, start, seed=1, selected_lambda=ckpt['selected_lambda'],
                         history=ckpt['history'])
                    del ckpt
                else:
                    factor = decisions[task]['factor']
                    result = fit(api, x, y, task, factor, 256)
                    save(meta, name, result['scores'].numpy(), support, start, seed=0, factor=factor,
                         config=result['config'])
                    del result


def real(api, data):
    # Only create inner splits from the challenge training block. No valid label is used.
    for name, k in [('madelon',20), ('arcene',7000), ('gisette',3500), ('dexter',10000)]:
        x, y, _, _ = load_nips(data, name)
        rows, hold = train_test_split(np.arange(len(y)), train_size=.75, random_state=SEED, stratify=y)
        rows.sort()
        z = StandardScaler().fit_transform(x[rows]).astype(np.float32)
        scores = {}
        with np.load(DOC/'real-benchmark'/'evidence'/f'{name}-flow.npz') as f:
            assert np.array_equal(rows, f['rows'])
            assert str(f['training_hash']) == digest(y.astype(np.int64))
            config = json.loads(str(f['config']))
            assert config['batch_size']==64 and config['penalty']==api.flow.PENALTIES['xor']
            scores[1.] = f['scores'].copy()
        # One extra training run for wide tasks. MADELON also tests stronger shrinkage.
        for factor in (FACTORS[1:] if name=='madelon' else FACTORS[1:2]):
            path = DEST/f'{name}-dev-{factor}.npz'
            if not path.exists():
                result = fit(api, z, y[rows], name, factor, 64)
                np.savez_compressed(path, scores=result['scores'].numpy(), rows=rows,
                                    config=json.dumps(result['config']))
                del result
            with np.load(path) as f:
                assert np.array_equal(f['rows'], rows)
                scores[factor] = f['scores'].copy()
        values = {}
        for factor, s in scores.items():
            top = np.argsort(s)[-k:]
            rf = RandomForestClassifier(n_estimators=500, n_jobs=2, random_state=SEED)
            rf.fit(x[rows][:, top], y[rows])
            prob = rf.predict_proba(x[hold][:, top])[:, 1]
            values[factor] = float(np.sqrt(roc_auc_score(y[hold], prob)*average_precision_score(y[hold], prob)))
            np.savez_compressed(DEST/f'{name}-inner-{factor}.npz', scores=s, prob=prob, rows=rows,
                                hold=hold, y=y[hold], selected=top)
        factor = max(values, key=values.get)
        put_json(DEST/f'{name}-choice.json', dict(dataset=name, values=values, factor=factor, k=k))
        print(name, values, factor, flush=True)
        if factor == 1.:
            continue
        path = DEST/'tuned'/f'{name}-flow.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with np.load(path) as f:
                assert json.loads(str(f['config']))['penalty'] == factor*api.flow.PENALTIES['xor']
            continue
        result = fit(api, StandardScaler().fit_transform(x).astype(np.float32), y, name, factor, 256)
        config = result['config']
        config.update(profile='full', selector_rows=len(y), seed=0)
        with np.load(DOC/'real-benchmark'/'full'/'evidence'/f'{name}-flow.npz') as f:
            assert str(f['training_hash']) == digest(y.astype(np.int64))
            np.savez_compressed(path, scores=result['scores'].numpy(), rows=np.arange(len(y)),
                                config=json.dumps(config), training_hash=f['training_hash'], test_hash=f['test_hash'])
        del result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('job', choices=['synthetic','real','flex'])
    p.add_argument('--base', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    api = load_flow(Path('.tmp/neurips23-cache').resolve())
    if args.job == 'real':
        real(api, args.base/'data')
    else:
        spec = importlib.util.spec_from_file_location('generator', args.base/'Feature-Selection-Benchmark/src/data.py')
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        syn(api, gen, args.job == 'flex')
