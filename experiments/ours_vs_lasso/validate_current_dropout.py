"""Validate the selected dropout method against the paired no-dropout control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
from sklearn.model_selection import KFold
import torch

from src.feature_selection_data import generate_dataset
from experiments.ours_vs_lasso.current_method import CONFIG, DROPOUT, fit_current
from experiments.ours_vs_lasso.effective_gate_warmup import ROOT, fit, sha, write_json

OUT = ROOT / '.tmp/current-dropout-transfer-v1'
DOC = ROOT / 'docs/ours-vs-lasso/current-dropout'
PRIOR = ROOT / 'docs/ours-vs-lasso/recipe-ablation-20261130'
DAG_SHA = 'ac259bc3f0941d4c490ba420e31ff7ab443d9a3d5ef983d6d5f541da19858427'
TASKS = {'xor': 2, 'ring': 2, 'ring+xor': 4, 'ring+xor+sum': 6}


def digest(arrays):
    h = hashlib.sha256()
    for name, array in sorted(arrays.items()):
        h.update(repr((name, array.shape, array.dtype.str)).encode('ascii'))
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def make_cases(dimension, task, dag):
    if task == 'dag':
        assert sha(dag) == DAG_SHA
        with np.load(dag, allow_pickle=False) as data:
            x, y = data['X'].astype(np.float32), data['y']
            sizes = {'chain': int(data['k']), 'chain_fork': int(data['k2'])}
        assert x.shape == (1000, 2000) and sizes == {'chain': 7, 'chain_fork': 81}
        perm = np.random.default_rng(208609610 + 709).permutation(dimension)
    else:
        np.random.seed(0)
        x, _, y = generate_dataset(task, 1000, dimension)
        x = 2. * x - 1.
        sizes = {'support': TASKS[task]}
    assert set(np.unique(y)) == {0, 1} and np.isfinite(x).all()
    for fold, (train, test) in enumerate(KFold(6).split(x)):
        if task != 'dag':
            perm = np.random.permutation(dimension)
        case = dict(x=x, y=y, permutation=perm, train=train, test=test)
        supports = {key: np.flatnonzero(perm < k).tolist() for key, k in sizes.items()}
        yield fold, case, supports


def rank(scores, truth):
    v = scores.detach().cpu().numpy()
    assert np.isfinite(v).all() and np.all(v >= 0)
    k = len(truth)
    order = np.argsort(-v, kind='stable')
    selected = [int(j) for j in order[:k] if v[j] > 0]
    hits = len(set(selected) & set(truth))
    edge = v[order[k-1]]
    tied = bool(edge > 0 and edge == v[order[k]])
    low = high = hits
    if tied:
        above, equal = set(np.flatnonzero(v > edge)), set(np.flatnonzero(v == edge))
        certain, possible = len(above & set(truth)), len(equal & set(truth))
        left = k - len(above)
        low = certain + max(0, left - (len(equal) - possible))
        high = certain + min(left, possible)
    return dict(k=k, truth=truth, selected=selected, hits=hits, recall=hits/k,
                boundary_tie=tied, hit_range=[low, high])


def prepare(dag):
    jobs = []
    for dimension, task in ([(p,t) for p in (128,512) for t in TASKS] + [(2000,'dag')]):
        for fold, case, truth in make_cases(dimension, task, dag):
            path = OUT / f'{dimension}-{task}-{fold}.npz'
            key = digest(case)
            if path.exists():
                with np.load(path, allow_pickle=False) as a:
                    assert digest(dict(a)) == key
            else:
                np.savez(path, **case)
            jobs.append((dimension,task,fold,path,key,truth))
    return jobs


def worker(job):
    dimension, task, fold, path, key, truth = job
    if platform.system() == 'Windows':
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(path, allow_pickle=False) as a:
        case = dict(a)
    assert digest(case) == key
    x = case['x'][case['train']][:,case['permutation']]
    y = case['y'][case['train']]
    reused = (dimension,task) == (512,'xor')
    if reused:
        olddir = ROOT / '.tmp/xor-warmup-20261130-v1'
        oldcase = olddir / 'cases' / f'xor-fold{fold}.npz'
        with np.load(oldcase, allow_pickle=False) as a:
            assert all(np.array_equal(v, a[k]) for k,v in case.items())
            assert a['support'].tolist() == truth['support']
        oldrows = [json.loads(s) for s in (PRIOR/'results.jsonl').read_text().splitlines()]
    rows = []
    for arm in ('off','on'):
        if reused:
            cell = '000' if arm == 'off' else '010'
            old, = [r for r in oldrows if (r['cell'],r['arm'],r['fold']) == (cell,'admm240',fold)]
            ck = (olddir if arm=='off' else ROOT/'.tmp/xor-recipe-ablation-20261130-v1') / old['checkpoint']
            assert sha(ck) == old['checkpoint_sha256'] and sha(oldcase) == old['data_sha256']
            state = torch.load(ck,weights_only=True,map_location='cpu')['final']
        else:
            ck = path.with_suffix('.'+arm+'.pt')
            if not ck.exists():
                if arm == 'on':
                    state = fit_current(x,y)
                else:
                    state, _ = fit(x,y,config=CONFIG,warmup_epochs=0,seed=0)
                tmp = ck.with_suffix('.partial')
                torch.save(dict(identity=key,arm=arm,state=state),tmp)
                tmp.replace(ck)
            saved = torch.load(ck,weights_only=True,map_location='cpu')
            assert (saved['identity'],saved['arm']) == (key,arm)
            state = saved['state']
        assert state['config'] == asdict(CONFIG) and state['warmup_epochs'] == state['seed'] == 0
        assert state['completed_epochs'] == len(state['trace']) == 240
        assert all(t['phase']=='admm' and t['prox']['certified'] for t in state['trace'])
        assert torch.equal(state['mean'],torch.tensor(x.mean(0))) and torch.equal(state['std'],torch.tensor(x.std(0)+1e-8))
        assert state['optimizer']['param_groups'][0]['weight_decay'] == 0.
        assert {int(s['step']) for s in state['optimizer']['state'].values()} == {3360}
        weights = state['model']
        scores = (weights['gate'] * torch.cat((weights['linear.weight'],weights['square_weight'])).norm(dim=0)).abs()
        assert torch.equal(scores,state['scores']) and torch.isfinite(state['dual']).all()
        if arm == 'off':
            initial, rng = state['initial'], state['torch_rng']
        else:
            assert state['recipe'] == asdict(DROPOUT) and torch.equal(rng,state['torch_rng'])
            assert all(torch.equal(v,state['initial'][k]) for k,v in initial.items())
        metrics = {label:rank(scores,ids) for label,ids in truth.items()}
        if reused:
            assert metrics['support']['selected'] == old['metrics']['selected']
            assert metrics['support']['recall'] == old['metrics']['recall']
        rows.append(dict(dimension=dimension,task=task,fold=fold,arm=arm,source='reused' if reused else 'new',
                         case_sha256=key,checkpoint=ck.relative_to(ROOT).as_posix(),checkpoint_sha256=sha(ck),metrics=metrics))
    print(f'{dimension} {task} fold {fold} paired and verified',flush=True)
    return rows


def run(dag, workers):
    OUT.mkdir(parents=True,exist_ok=True)
    files = [Path(__file__), DOC/'PROTOCOL.md', PRIOR/'results.jsonl', ROOT/'src/effective_gate.py',
             ROOT/'src/feature_selection_data.py', *[Path(__file__).with_name(f+'.py') for f in
             ('current_method','effective_gate_legacy_recipe','effective_gate_warmup')]]
    manifest = dict(sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},config=asdict(CONFIG),
                    recipe=asdict(DROPOUT),dag_sha256=sha(dag),seed=0,torch=torch.__version__,
                    numpy=np.__version__,python=platform.python_version())
    assert manifest['dag_sha256'] == DAG_SHA
    if (OUT/'manifest.json').exists():
        assert json.loads((OUT/'manifest.json').read_text()) == manifest
    write_json(OUT/'manifest.json',manifest)
    start = datetime.now(timezone.utc).isoformat()
    jobs = prepare(dag)
    # Start the largest inputs first. Each case runs its own matched pair.
    jobs.sort(key=lambda j:-j[0])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for pair in pool.map(worker,jobs) for r in pair]
    assert len({(r['dimension'],r['task'],r['fold'],r['arm']) for r in rows}) == len(rows) == 108
    assert sum(r['source']=='reused' for r in rows) == 12
    assert all(sha(ROOT/p)==h for p,h in manifest['sources'].items())
    rows.sort(key=lambda r:(r['dimension'],r['task'],r['fold'],r['arm']))
    (OUT/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    write_json(OUT/'verification.json',dict(status='passed',new=96,reused=12,workers=workers,started=start,
               ended=datetime.now(timezone.utc).isoformat(),results_sha256=sha(OUT/'results.jsonl')))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dag',type=Path,required=True)
    parser.add_argument('--workers',type=int,choices=range(1,7),default=6)
    args=parser.parse_args()
    run(args.dag,args.workers)
