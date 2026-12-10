"""Fit the project LassoFlexNet once per Higgs condition and evaluate it in two ways."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from neurips23_higgs import CONDITIONS, K, PARTS, REV, SEEDS, digest, evaluate, split_ids, upstream

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ranking_lassoflexnet import FlexConfig, LassoFlexNet, PiecewiseLinearEncoding, fit_flex


SETTINGS = dict(seed=1, pretrain_epochs=200, path_epochs=100, patience=20, batch_size=512,
                path_size=12, lambda_start=1e-7, lambda_multiplier=1e4, path_power=.5, lr=.001,
                weight_decay=1e-5, ema_decay=.99, mode='sequential_feasible',
                validation_batch_size=512)
ROOT = Path(__file__).resolve().parents[2] / 'docs/ours-vs-lasso/neurips23-higgs'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, record):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def run(args):
    torch.set_num_threads(1)
    loader, *network = upstream(args.upstream, args.data)
    raw, labels, rows = split_ids(args.data / 'higgs_small')
    args.out.mkdir(exist_ok=True, parents=True)
    args.cache.mkdir(exist_ok=True, parents=True)
    for i in args.cases:
        # Preserve the four existing case IDs and append the two corrupted copies.
        noise, fraction = (CONDITIONS + [('corrupted_feats', .5), ('corrupted_feats', .75)])[i]
        name = f'{noise}-{int(fraction*100)}'
        native = args.out / f'{name}-native.json'
        mlp = args.out / f'{name}-mlp.json'
        target = native if args.phase == 'fit' else mlp
        if target.exists():
            raise FileExistsError(target)
        ref = ROOT / ('claims' if noise == 'corrupted_feats' else 'evidence') / f'{name}-flow.json'
        original = json.loads(ref.read_text(encoding='utf-8'))
        t0 = time.monotonic()
        print('Start', name, args.phase, time.strftime('%H:%M:%S'), flush=True)
        x, _, y, info, _ = loader['get_data']('higgs_small', 'binclass', seed=0,
                                              add_noise=noise, noise_percent=fraction)
        assert original['upstream'] == REV and original['train_input_sha256'] == digest(x['train'])
        assert original['x_sha256'] == digest(raw) and original['y_sha256'] == digest(labels)
        with np.load(ref.with_suffix('.npz')) as check:
            for p in PARTS:
                assert np.array_equal(rows[p], check[p]) and np.array_equal(y[p], labels[rows[p]])
                assert np.array_equal(x[p][:, :K], raw[rows[p]], equal_nan=True)
            assert np.array_equal(y['test'], check['labels'])

        def normalize(parts):
            ds = loader['TabularDataset'](parts, None, y, dict(info, n_num_features=parts['train'].shape[1]),
                                          'quantile', 'indices', 0, None)
            return {p: v.contiguous().float() for p, v in ds.preprocess_data()[0].items()}

        record = dict(case=name, upstream=REV, phase=args.phase, input_sha256=digest(x['train']),
                      split_seed=0, n_inputs=x['train'].shape[1], config=SETTINGS, torch=torch.__version__)
        archive = target.with_suffix('.npz')
        if args.phase == 'fit':
            z = normalize(x)
            scores, ckpt = fit_flex(z['train'].numpy(), y['train'], config=FlexConfig(),
                                    device=args.device, **SETTINGS)
            checkpoint = args.cache / f'{name}.pt'
            torch.save(ckpt, checkpoint)
            state = ckpt['model']
            encoder = PiecewiseLinearEncoding(*(state['encoder.' + field] for field in ('left', 'right', 'valid')))
            model = LassoFlexNet(encoder, FlexConfig(**ckpt['config'])).to(args.device)
            model.load_state_dict(state)
            model.eval()
            with torch.inference_mode():
                assert np.array_equal(scores, model.beta.abs().cpu().numpy())
                assert np.isfinite(scores).all() and float(model.hierarchy_violation()) <= 1e-6
                logits = torch.cat([model(batch.to(args.device)).cpu()
                                    for batch in z['test'].split(512)]).numpy()
            top = torch.topk(torch.as_tensor(scores), K).indices.numpy()
            np.savez_compressed(archive, scores=scores, selected=top, logits=logits, labels=y['test'],
                                fit=rows['train'][ckpt['fit_indices']],
                                inner_val=rows['train'][ckpt['validation_indices']], **rows)
            record.update({k: ckpt[k] for k in ('history', 'selected_lambda', 'selected_validation_bce',
                                                'architecture_revision', 'selected_hierarchy_violation')})
            record.update(architecture=ckpt['config'], active=int(np.count_nonzero(scores)),
                          accuracy=float(((logits >= 0) == y['test']).mean()),
                          auroc=float(roc_auc_score(y['test'], logits)),
                          device=args.device, checkpoint_sha256=sha(checkpoint))
        else:
            fitted = json.loads(native.read_text(encoding='utf-8'))
            assert fitted['input_sha256'] == record['input_sha256'] and fitted['config'] == SETTINGS
            assert fitted['sha256'] == sha(native.with_suffix('.npz'))
            with np.load(native.with_suffix('.npz')) as f:
                top, scores = f['selected'], f['scores']
            assert np.array_equal(top, torch.topk(torch.as_tensor(scores), K).indices.numpy())
            z = normalize({p: v[:, top] for p, v in x.items()})
            target_y = {p: torch.as_tensor(a).float() for p, a in y.items()}
            metrics, preds = [], []
            for seed in SEEDS:
                result, logits = evaluate(z, target_y, seed, *network)
                print(name, result, flush=True)
                metrics.append(result)
                preds.append(logits)
            np.savez_compressed(archive, scores=scores, selected=top, logits=np.stack(preds),
                                labels=y['test'], **rows)
            record.update(results=metrics, device='cpu', mlp=network[-2], hyp=network[-1],
                          n_selected=K, original_kept=int((top < K).sum()), parent=fitted['sha256'])
        record.update(sha256=sha(archive), seconds=round(time.monotonic()-t0, 2))
        write_json(target, record)
        print('Saved', target, record['seconds'], record.get('accuracy'), record.get('auroc'), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', choices=['fit', 'mlp'], required=True)
    ap.add_argument('--cases', type=int, nargs='+', default=list(range(4)), choices=range(6))
    ap.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    ap.add_argument('--upstream', type=Path, default=Path('.tmp/neurips23-upstream'))
    ap.add_argument('--data', type=Path, default=Path('.tmp/neurips23-data'))
    ap.add_argument('--cache', type=Path, default=Path('.tmp/neurips23-flex-checkpoints'))
    ap.add_argument('--out', type=Path, default=ROOT / 'flex')
    run(ap.parse_args())
