"""Expand the fixed Higgs pilot to all three upstream feature generators and ten MLP seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import sklearn
import torch

from neurips23_higgs import (K, PARTS, SEEDS, FLOW_REV, REV, digest, evaluate, fit_scores,
                            split_ids, upstream)
from report_neurips23_higgs import ROOT, verify


KINDS = ('random_feats', 'corrupted_feats', 'secondorder_feats')
CASES = [(k, p) for k in KINDS for p in (.50, .75)]
REPEATS = tuple(range(10))
OUT = ROOT / 'claims'


def case_name(kind, p):
    return f'{kind}-{round(p * 100)}'


def put_json(path, obj):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def work(job):
    mode, i, args = job
    torch.set_num_threads(1)
    kind, p = CASES[i]
    name = case_name(kind, p)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    ranking = out / f'{name}-ranking.json'
    tag = f'{name}-{mode}'
    target = ranking if mode == 'select' else out / f'{tag}.json'
    if target.exists():
        raise FileExistsError(target)
    print('Start', tag, time.strftime('%H:%M:%S'), flush=True)
    loader, *network = upstream(args.upstream, args.data)
    raw, labels, rows = split_ids(args.data / 'higgs_small')
    x, _, y, info, _ = loader['get_data']('higgs_small', 'binclass', seed=0, add_noise=kind,
                                          noise_percent=p)
    d = round(K / (1 - p))
    ref = json.loads((ROOT / 'evidence/clean-0-original.json').read_text(encoding='utf-8'))
    assert (ref['x_sha256'], ref['y_sha256']) == (digest(raw), digest(labels))
    assert ref['mlp'] == network[-2] and ref['hyp'] == network[-1] and ref['upstream'] == REV
    for part, ids in rows.items():
        assert np.array_equal(y[part], labels[ids])
        assert x[part].shape == (len(ids), d)
        assert np.array_equal(x[part][:, :K], raw[ids], equal_nan=True)
    fingerprint = digest(x['train'])

    def norm(parts):
        ds = loader['TabularDataset'](parts, None, y, dict(info, n_num_features=parts['train'].shape[1]),
                                      'quantile', 'indices', 0, None)
        return {s: a.contiguous().float() for s, a in ds.preprocess_data()[0].items()}

    if mode == 'select':
        assert kind == 'corrupted_feats'
        z = norm({'train': x['train']})['train'].numpy()
        scores, config = fit_scores('flow', z, y['train'], args.cache.resolve(), args.device, 256, None)
        assert np.isfinite(scores).all() and scores.shape == (d,)
        put_json(ranking, dict(case=name, train_input_sha256=fingerprint, flow_revision=FLOW_REV,
                               scores=scores.tolist(), selector=config))
        print('Selected', name, time.strftime('%H:%M:%S'), flush=True)
        return

    saved = ROOT / 'evidence' / f'{tag}.json'
    results, predictions, config, scores = [], [], {}, np.empty(0)
    chosen = np.arange(d)
    if kind != 'corrupted_feats':
        verify(saved, {})
        prior = json.loads(saved.read_text(encoding='utf-8'))
        assert prior['train_input_sha256'] == fingerprint
        assert prior['mlp'] == network[-2] and prior['hyp'] == network[-1]
        with np.load(saved.with_suffix('.npz')) as z:
            assert all(np.array_equal(z[part], ids) for part, ids in rows.items())
            assert np.array_equal(z['labels'], y['test'])
            scores, chosen = z['scores'], z['selected']
            predictions = list(z['logits'])
        results, config = prior['results'], prior['selector']
        assert [m['seed'] for m in results] == list(SEEDS)
    elif mode == 'flow':
        record = json.loads(ranking.read_text(encoding='utf-8'))
        assert record['case'] == name and record['train_input_sha256'] == fingerprint
        assert record['flow_revision'] == FLOW_REV
        scores, config = np.array(record['scores'], dtype=np.float32), record['selector']
        chosen = torch.topk(torch.as_tensor(scores), K).indices.numpy()
    if mode == 'flow':
        assert np.array_equal(chosen, torch.topk(torch.as_tensor(scores), K).indices.numpy())
    else:
        assert mode == 'all' and np.array_equal(chosen, np.arange(d))
    features = norm({s: a[:, chosen] for s, a in x.items()})
    targets = {s: torch.as_tensor(a).float() for s, a in y.items()}
    reused = len(results)
    for seed in REPEATS[reused:]:
        metrics, pred = evaluate(features, targets, seed, *network)
        results.append(metrics)
        predictions.append(pred)
        print(tag, seed, metrics['epochs'], time.strftime('%H:%M:%S'), flush=True)
    archive = target.with_suffix('.npz')
    np.savez_compressed(archive, logits=np.stack(predictions), labels=y['test'], scores=scores,
                        selected=chosen, **rows)
    put_json(target, dict(dataset='higgs_small', method=mode, noise=kind, fraction=p, n_inputs=d,
                          n_selected=len(chosen), original_kept=int((chosen < K).sum()),
                          selected=chosen.tolist(), scores=scores.tolist(), selector=config,
                          upstream=REV, flow_revision=FLOW_REV if mode == 'flow' else None,
                          split_seed=0, split_sizes={s: len(ids) for s, ids in rows.items()},
                          x_sha256=digest(raw), y_sha256=digest(labels), train_input_sha256=fingerprint,
                          mlp=network[-2], hyp=network[-1], mlp_device='cpu', validation_metric='auroc',
                          results=results, reused_seeds=list(REPEATS[:reused]),
                          sha256=sha256(archive.read_bytes()).hexdigest(), torch=torch.__version__,
                          sklearn=sklearn.__version__, numpy=np.__version__))
    print('Done', tag, time.strftime('%H:%M:%S'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('select', 'flow', 'all'), required=True)
    parser.add_argument('--cases', type=int, nargs='+', choices=range(6))
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--data', type=Path, default=Path('.tmp/neurips23-data'))
    parser.add_argument('--upstream', type=Path, default=Path('.tmp/neurips23-upstream'))
    parser.add_argument('--cache', type=Path, default=Path('.tmp/neurips23-cache'))
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    args = parser.parse_args()
    indices = args.cases or ([2, 3] if args.mode == 'select' else list(range(6)))
    tasks = [(args.mode, i, args) for i in indices]
    if args.jobs == 1:
        for task in tasks:
            work(task)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(work, tasks))
