"""Fixed-default Higgs pilot. Use the upstream data, preprocessing and MLP code."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
import time

import numpy as np
import sklearn
from sklearn.feature_selection import f_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import torch
import yaml

from real_benchmark import FLOW_REV, digest, fit_scores


REV = 'a02a7ee6989549738ec5924ec006839007342771'
PARTS = ('train', 'val', 'test')
CONDITIONS = [(kind, p) for kind in ('random_feats', 'secondorder_feats') for p in (.5, .75)]
SEEDS = (0, 1, 2)
K = 28


def upstream(repo, data):
    """Load only the three required modules from the pinned Git objects."""
    def source(filename):
        return subprocess.check_output(
            ['git', 'show', f'{REV}:{filename}'], cwd=repo).decode('utf-8')

    def module(name):
        body = source('deep_tabular/' + name + '.py')
        if name == 'utils/data_tools':
            # Local NPY files only. The upstream OpenML import is unused.
            body = body.replace('import openml\n', '').replace('/data/', data.resolve().as_posix() + '/')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'upstream.py'
            path.write_text(body, encoding='utf-8')
            return runpy.run_path(str(path))

    loader = module('utils/data_tools')
    mlp = module('models/mlp')['MLP']
    warmup = module('utils/warmup')['LinearWarmup']
    model = yaml.safe_load(source('config/model_downstream/mlp.yaml'))
    hyp = yaml.safe_load(source('config/hyp_downstream/hyp_for_neural_network.yaml'))
    return loader, mlp, warmup, model, hyp


def split_ids(folder):
    """Independently reconstruct the original row numbers and cross-check the loader."""
    x, y = [np.concatenate([np.load(folder / f'{prefix}_{p}.npy') for p in PARTS])
            for prefix in ('N', 'y')]
    assert x.shape == (98050, K) and y.shape == (len(x),) and set(y) == {0, 1}
    ids, test = train_test_split(np.arange(len(y)), test_size=.2, random_state=0, stratify=y)
    train, val = train_test_split(ids, test_size=.15 / .8, random_state=0, stratify=y[ids])
    return x, y, dict(train=train, val=val, test=test)


def evaluate(x, y, seed, model_type, warmup_type, model, hyp):
    """Train from scratch. Use validation AUROC for early stopping, then test once."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = model_type(x['train'].shape[1], 1, None, model['d_embedding'],
                     model['d_layers'], model['dropout'])
    optimizer = torch.optim.AdamW(net.parameters(), lr=hyp['lr'],
                                  weight_decay=float(hyp['weight_decay']))
    warmup = warmup_type(optimizer, warmup_period=hyp['warmup_period'])
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=hyp['lr_schedule'], gamma=hyp['lr_factor'])
    criterion = torch.nn.BCEWithLogitsLoss()
    best = -np.inf
    bs, n = hyp['train_batch_size'], len(y['train'])
    for epoch in range(1, hyp['epochs'] + 1):
        net.train()
        order = torch.randperm(n, generator=generator)[:n // bs * bs]
        for ids in order.split(bs):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(net(x['train'][ids], None), y['train'][ids])
            loss.backward()
            optimizer.step()
        scheduler.step()
        warmup.dampen()
        net.eval()
        with torch.no_grad():
            score = roc_auc_score(y['val'].numpy(), net(x['val'], None).numpy())
        if score > best:
            best, best_epoch = score, epoch
            state = copy.deepcopy(net.state_dict())
        if epoch - best_epoch > hyp['patience']:
            break
    net.load_state_dict(state)
    with torch.no_grad():
        logits = net(x['test'], None).numpy()
    target = y['test'].numpy()
    return dict(seed=seed, best_epoch=best_epoch, epochs=epoch, val_auroc=float(best),
                accuracy=float(((logits >= 0) == target).mean()),
                auroc=float(roc_auc_score(target, logits))), logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, default=Path('.tmp/neurips23-upstream'))
    parser.add_argument('--data', type=Path, default=Path('.tmp/neurips23-data'))
    parser.add_argument('--cache', type=Path, default=Path('.tmp/neurips23-cache'))
    parser.add_argument('--out', type=Path, default=Path('docs/ours-vs-lasso/neurips23-higgs/evidence'))
    parser.add_argument('--method', choices=['flow', 'all', 'original', 'univariate'], required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    torch.set_num_threads(1)
    loader, *network = upstream(args.upstream, args.data)
    folder = args.data / 'higgs_small'
    raw_x, raw_y, rows = split_ids(folder)
    print('Higgs', raw_x.shape, {p: len(ids) for p, ids in rows.items()}, flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    args.cache.mkdir(exist_ok=True, parents=True)
    cases = [('clean', 0.)] if args.method == 'original' else CONDITIONS
    for kind, fraction in cases:
        prefix = f'{kind}-{int(fraction * 100)}-{args.method}'
        target = args.out / (prefix + '.json')
        if target.exists():
            raise FileExistsError(f'Refusing to overwrite {target}. Use a fresh --out.')
        print(prefix, flush=True)
        t0 = time.monotonic()
        x, _, y, info, _ = loader['get_data']('higgs_small', 'binclass', seed=0,
                                             add_noise=kind, noise_percent=fraction)
        for p, ids in rows.items():
            assert np.array_equal(y[p], raw_y[ids])
            assert x[p].shape == (len(ids), round(K / (1 - fraction)))
            assert np.array_equal(x[p][:, :K], raw_x[ids], equal_nan=True)

        def normalize(parts):
            ds = loader['TabularDataset'](parts, None, y, dict(info, n_num_features=parts['train'].shape[1]),
                                          'quantile', 'indices', 0, None)
            return {p: v.contiguous().float() for p, v in ds.preprocess_data()[0].items()}

        d = x['train'].shape[1]
        selected = np.arange(d)
        config, scores = {}, np.empty(0)
        if args.method in ('flow', 'univariate'):
            if args.method == 'univariate':
                ds = loader['TabularDataset']({'train': x['train']}, None, y, info,
                                               'quantile', 'indices', 0, None)
                x_fit = ds.preprocess_data()[0]['train'].numpy()
                scores = np.abs(f_classif(x_fit, y['train'])[0])
                config = dict(score='abs(f_classif)')
            else:
                x_fit = normalize({'train': x['train']})['train'].numpy()
                scores, config = fit_scores('flow', x_fit, y['train'], args.cache.resolve(),
                                            args.device, 256, None)
            scores = np.asarray(scores)
            assert scores.shape == (d,) and np.isfinite(scores).all()
            selected = torch.topk(torch.as_tensor(scores), K).indices.numpy()
            print('Selected original columns', int((selected < K).sum()), flush=True)
        downstream_x = normalize({p: a[:, selected] for p, a in x.items()})
        downstream_y = {p: torch.as_tensor(a).float() for p, a in y.items()}
        metrics, predictions = [], []
        for seed in SEEDS:
            result, logits = evaluate(downstream_x, downstream_y, seed, *network)
            metrics.append(result)
            predictions.append(logits)
            print(prefix, result, flush=True)
        archive = args.out / (prefix + '.npz')
        np.savez_compressed(archive, selected=selected, scores=scores, labels=y['test'],
                            logits=np.stack(predictions), **rows)
        record = dict(dataset='higgs_small', method=args.method, noise=kind, fraction=fraction,
                      n_inputs=d, n_selected=len(selected), original_kept=int((selected < K).sum()),
                      selected=selected.tolist(), scores=scores.tolist(), selector=config,
                      upstream=REV, flow_revision=FLOW_REV if args.method == 'flow' else None,
                      split_seed=0, split_sizes={p: len(ids) for p, ids in rows.items()},
                      x_sha256=digest(raw_x), y_sha256=digest(raw_y), train_input_sha256=digest(x['train']),
                      mlp=network[-2], hyp=network[-1], mlp_device='cpu', validation_metric='auroc',
                      results=metrics, seconds=round(time.monotonic() - t0, 2),
                      sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                      torch=torch.__version__, sklearn=sklearn.__version__, numpy=np.__version__)
        target.write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
        print('Saved', target, record['seconds'], 'seconds', flush=True)


if __name__ == '__main__':
    main()
