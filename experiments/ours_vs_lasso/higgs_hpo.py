"""Higgs MLP studies. Replay Optuna from the validation ledger, then refit seeds 0..9."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
import warnings

import numpy as np
import optuna
from sklearn.metrics import roc_auc_score
import torch

from higgs_hpo_data import FACTORS, Higgs, REPO, REV, SEARCH_SEED, put_json, read


TRIALS = 100
SEEDS = tuple(range(10))
TPE_SEED = 10


def sampler_functions(method):
    filename = 'tune_baseline.py' if method == 'all' else 'tune_full_pipeline.py'
    body = subprocess.check_output(['git', 'show', f'{REV}:{filename}'], cwd=REPO)
    tree = ast.parse(body)
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ('sample_value_with_default', 'get_parameters')]
    assert len(tree.body) == 2 and b'100' in body and b'TPESampler' in body
    ns = {}
    exec(compile(tree, filename, 'exec'), ns)
    return ns['get_parameters'], hashlib.sha256(body).hexdigest()


def draw(study, method, get_parameters):
    trial = study.ask()
    factor = trial.suggest_categorical('penalty_multiplier', FACTORS) if method == 'flow' else None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        model, train = get_parameters('mlp', trial, SimpleNamespace(regularization=None), '_downstream')
    return trial, dict(number=trial.number, params=trial.params, factor=factor, model=model, train=train)


def auc(y, pred):
    """Exact binary AUROC by rank, including half credit for ties."""
    if not np.isfinite(pred).all():
        raise FloatingPointError('Non-finite logits')
    order = pred.argsort()
    values, target = pred[order], y[order].astype(np.int64)
    ends = np.r_[np.nonzero(values[1:] != values[:-1])[0], len(y) - 1]
    pos = target.cumsum()[ends]
    neg = ends + 1 - pos
    return float(np.dot(np.diff(np.r_[0, pos]), neg + np.r_[0, neg[:-1]]) / (2 * pos[-1] * neg[-1]))


def rates(h, lr):
    for epoch in range(h['epochs']):
        warm = min(1., (epoch + 1) / h['warmup_period'])
        yield lr * warm * h['lr_factor'] ** sum(epoch >= m for m in h['lr_schedule'])


def train(data, features, cfg, seed, *, final=False, graph=True, limit=None):
    """Keep batches on GPU. The captured step executes once per batch, including batch four."""
    h = data.hyp
    assert h['optimizer'] == 'adamw' and h['lr_decay'] == 'step' and h['warmup_type'] == 'linear'
    assert h['seed'] == SEARCH_SEED and h['use_patience'] and h['patience'] == 20
    torch.manual_seed(seed)
    x = features['train'].cuda()
    val = features['val'].cuda()
    y = torch.as_tensor(data.y['train'], device='cuda', dtype=torch.float32)
    val_y = data.y['val']
    n, d = x.shape
    net = data.mlp(d, 1, None, **cfg['model']).cuda()
    lr = torch.tensor(cfg['train']['lr'], device='cuda')
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=cfg['train']['weight_decay'],
                                  fused=True, capturable=True)
    bs = h['train_batch_size']
    batches = n // bs
    order = torch.empty(n, dtype=torch.long, device='cuda')
    first = torch.arange(bs, device='cuda')
    cursor = first.clone()
    generator = torch.Generator().manual_seed(seed)
    capture = torch.cuda.CUDAGraph() if graph else None

    def step():
        ids = order.index_select(0, cursor)
        cursor.add_(bs)
        optimizer.zero_grad(set_to_none=True)
        logits = net(x.index_select(0, ids), None)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y.index_select(0, ids))
        loss.backward()
        optimizer.step()

    best, best_epoch, history = -np.inf, 0, []
    for epoch, rate in enumerate(rates(h, cfg['train']['lr']), 1):
        net.train()
        lr.fill_(rate)
        order.copy_(torch.randperm(n, generator=generator))
        cursor.copy_(first)
        start = 0
        if epoch == 1 and graph:
            for _ in range(3):
                step()
            start = 3
            with torch.cuda.graph(capture):
                step()
        for _ in range(start, batches):
            if graph:
                capture.replay()
            else:
                step()
        net.eval()
        with torch.no_grad():
            pred = net(val, None).cpu().numpy()
        score = auc(val_y, pred)
        history.append(score)
        if score > best:
            best, best_epoch = score, epoch
            best_pred = pred.copy()
            if final:
                best_weights = {k: a.detach().clone() for k, a in net.state_dict().items()}
        if epoch - best_epoch > h['patience'] or epoch == limit:
            break
    assert int(cursor[0]) == bs * batches
    assert all(int(s['step']) == epoch * batches for s in optimizer.state.values())
    assert abs(best - roc_auc_score(val_y, best_pred)) < 1e-12
    result = dict(seed=seed, val_auroc=best, best_epoch=best_epoch, epochs=epoch, validation=history)
    if not final:
        assert 'test' not in features
        return result, best_pred
    net.load_state_dict(best_weights)
    with torch.no_grad():
        test = net(features['test'].cuda(), None).cpu().numpy()
    result.update(auroc=roc_auc_score(data.y['test'], test),
                  accuracy=float(((test >= 0) == data.y['test']).mean()))
    return result, test


def select(data, cfg, seed):
    if cfg['factor'] is None:
        return list(range(data.d))
    return data.ranking(cfg['factor'], seed)


def search(data, method, count=TRIALS):
    get_parameters, sha = sampler_functions(method)
    assert optuna.__version__ == '3.1.0'
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=TPE_SEED),
                                pruner=optuna.pruners.MedianPruner())
    folder = data.folder / method
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'trials.json'
    meta = dict(case=data.name, train_input_sha256=data.fingerprint, method=method, upstream=REV,
                source_sha256=sha, sampler='TPESampler', optuna=optuna.__version__, torch=torch.__version__,
                gpu=torch.cuda.get_device_name(), seed=TPE_SEED, hyp=data.hyp, n_trials=TRIALS)
    trials = []
    if path.exists():
        previous = read(path)
        assert previous['meta'] == meta
        trials = previous['trials']
    assert 0 < count <= TRIALS and len(trials) <= TRIALS
    for i in range(max(count, len(trials))):
        trial, cfg = draw(study, method, get_parameters)
        if i < len(trials):
            assert trials[i]['config'] == cfg
            result = trials[i]['result']
            assert result['seed'] == SEARCH_SEED and result['val_auroc'] == max(result['validation'])
        else:
            start = time.monotonic()
            cols = select(data, cfg, SEARCH_SEED)
            result, _ = train(data, data.inputs(cols), cfg, SEARCH_SEED)
            trials.append(dict(config=cfg, result=result, selected=cols, seconds=time.monotonic()-start))
            put_json(path, dict(meta=meta, trials=trials))
            print(time.strftime('%H:%M:%S'), data.name, method, i+1, 'of', TRIALS,
                  f"val={result['val_auroc']:.6f}", result['epochs'], 'epochs',
                  f"{trials[i]['seconds']:.1f}s", flush=True)
        study.tell(trial, result['val_auroc'])
    if len(trials) == TRIALS:
        best = trials[study.best_trial.number]
        assert best == max(trials, key=lambda t: t['result']['val_auroc'])
        lock = dict(config=best['config'], val_auroc=study.best_value,
                    ledger_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if (folder / 'winner.json').exists():
            assert read(folder / 'winner.json') == lock
        else:
            put_json(folder / 'winner.json', lock)
        return best['config']


def refit(data, method, cfg):
    folder = data.folder / method
    assert read(folder / 'winner.json')['config'] == cfg
    for seed in SEEDS:
        path = folder / f'seed{seed}.json'
        archive = path.with_suffix('.npz')
        if path.exists():
            old = read(path)
            assert old['config'] == cfg and old['result']['seed'] == seed
            assert old['sha256'] == hashlib.sha256(archive.read_bytes()).hexdigest()
            continue
        cols = select(data, cfg, seed)
        features = data.inputs(cols, ('train', 'val', 'test'))
        result, pred = train(data, features, cfg, seed, final=True)
        np.savez_compressed(archive, logits=pred, labels=data.y['test'], test=data.rows['test'], selected=cols)
        put_json(path, dict(config=cfg, result=result, selected=cols,
                            sha256=hashlib.sha256(archive.read_bytes()).hexdigest()))
        print(time.strftime('%H:%M:%S'), data.name, method, 'refit seed', seed, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=int, choices=range(6), nargs='+', default=list(range(6)))
    p.add_argument('--methods', nargs='+', choices=['flow', 'all'], default=['all', 'flow'])
    p.add_argument('--count', type=int, default=TRIALS)
    p.add_argument('--stage', choices=['search', 'both', 'refit'], default='both')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.cases:
            data = Higgs(i)
            for method in args.methods:
                print(time.strftime('%H:%M:%S'), 'Study', data.name, method, flush=True)
                if args.stage == 'refit':
                    assert (data.folder / method / 'winner.json').exists()
                cfg = search(data, method, args.count)
                if cfg and args.stage != 'search':
                    refit(data, method, cfg)
            del data


if __name__ == '__main__':
    main()
