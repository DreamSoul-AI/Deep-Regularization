"""Run feature selectors against the Passemiers real-data RF evaluation."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import sklearn
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.optim.optimizer import register_optimizer_step_post_hook

ROOT = Path(__file__).resolve().parents[2]
FLOW_REV = '2c376cbf3d009ca5c660ea90db4f50028864bde6'
SEED = 0xCAFE
NIPS = ('arcene', 'dexter', 'dorothea', 'gisette', 'madelon')


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def load_nips(root, name):
    folder = root / name
    result = []
    for split in ('train', 'valid'):
        filename = f'{name}_{split}'
        data = folder / name.upper() / (filename + '.data')
        labels = folder / (name.upper() if split == 'train' else '') / (filename + '.labels')
        y = (np.loadtxt(labels) > 0).astype(int)
        if name in ('dexter', 'dorothea'):
            x = np.zeros((len(y), 20000 if name == 'dexter' else 100000), dtype=np.float64)
            with data.open() as f:
                for i, row in enumerate(f):
                    if name == 'dorothea':
                        x[i, np.fromstring(row, sep=' ', dtype=int) - 1] = 1
                    else:
                        vec = np.fromstring(row.replace(':', ' '), sep=' ',
                                            dtype=int).reshape(-1, 2)
                        x[i, vec[:, 0] - 1] = vec[:, 1]
        else:
            x = np.loadtxt(data)
        result.extend([x, y])
    return result


def load_flow(cache):
    package = cache / 'frozen_flow'
    package.mkdir(parents=True, exist_ok=True)
    for filename in ['conditional_flow.py', 'current_method.py']:
        ref = f'{FLOW_REV}:docs/ours-vs-lasso/flow-dimension-dag/source/numerical/{filename}'
        body = subprocess.check_output(['git', 'show', ref], cwd=ROOT)
        path = package / filename
        if not path.exists():
            path.write_bytes(body)
        if path.read_bytes() != body:
            raise ValueError(f'Frozen module mismatch: {filename}')
    sys.path.insert(0, str(cache))
    return importlib.import_module('frozen_flow.current_method')


def fit_scores(name, x, y, cache, device, batch, cpu_threads):
    if len(np.unique(y)) > 2:
        raise ValueError('The binary entry point requires two classes')
    if name == 'rf':
        model = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1)
        return model.fit(x, y).feature_importances_, dict(trees=500, seed=SEED)
    if name == 'flow':
        api = load_flow(cache)
        pretrain = api.flow.pretrain_x

        def start(model, inputs):
            if device == 'cpu' and cpu_threads is not None:
                torch.set_num_threads(cpu_threads)
            return pretrain(model, inputs)

        counter = 0
        t0 = time.monotonic()

        def progress(optimizer, args, kwargs):
            nonlocal counter
            counter += 1
            if counter in (1, 10) or counter % 500 == 0:
                print(f'Flow update {counter}/10500, elapsed {time.monotonic()-t0:.1f}s',
                      flush=True)

        handle = register_optimizer_step_post_hook(progress)
        try:
            with patch.object(api.flow, 'BATCH', batch), patch.object(api.flow, 'pretrain_x',
                                                                      start):
                fit = api.fit_current(x, y, device=device)
        finally:
            handle.remove()
        return fit['scores'].numpy(), fit['config']
    sys.path.insert(0, str(ROOT / 'experiments'))
    from ranking_lassoflexnet import FlexConfig, fit_flex
    scores, ckpt = fit_flex(x,
                            y,
                            config=FlexConfig(),
                            device=device,
                            batch_size=batch,
                            validation_batch_size=batch if batch < 512 else None)
    return scores, dict(mode=ckpt['mode'],
                        batch_size=batch,
                        selected_lambda=ckpt['selected_lambda'],
                        history=ckpt['history'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--archive', type=Path, required=True)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--dataset', choices=NIPS, required=True)
    ap.add_argument('--method', choices=['flow', 'flex', 'rf'], required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--profile',
                    choices=['full', 'reduced'],
                    help='Required for training; use separate outputs per profile')
    ap.add_argument('--cpu-threads', type=int)
    ap.add_argument('--batch', type=int, help='Override only selector batch size, keeping all split rows.')
    ap.add_argument('--scores-from',
                    type=Path,
                    help='Evaluate saved scores without fitting either selector')
    args = ap.parse_args()
    if not args.profile and not args.scores_from:
        ap.error('Choose the training budget explicitly with --profile.')
    profile = args.profile or 'full'
    args.out.mkdir(exist_ok=True, parents=True)
    args.cache.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    root = args.data if (args.data / args.dataset).is_dir() else args.cache
    x, y, xt, yt = load_nips(root, args.dataset)
    test_hash = digest(yt.astype(np.int64))
    ref_labels = {}
    for p in sorted(args.archive.glob(args.dataset + '-*.json')):
        ref_labels[p.stem[len(args.dataset) + 1:]] = digest(
            np.asarray(json.loads(p.read_bytes())['y'], dtype=np.int64))
    if not ref_labels or set(ref_labels.values()) != {test_hash}:
        raise ValueError(f'Fixed test labels do not match the archived evaluation: {args.dataset}')
    ids = np.arange(len(y))
    batch = 256 if args.method == 'flow' else 512
    if profile == 'reduced':
        ids, _ = train_test_split(ids, train_size=.75, random_state=SEED, stratify=y)
        ids.sort()
        batch = 16 if args.dataset == 'dorothea' else 64
    if args.batch is not None:
        if args.batch < 1 or args.method == 'rf':
            ap.error('--batch requires a positive size and a neural selector')
        batch = args.batch
    d = x.shape[1]
    k = round(
        (.7 if args.dataset in ('gisette', 'arcene') else .04 if args.dataset == 'madelon' else .5)
        * d)
    prefix = args.dataset + '-' + args.method
    print(
        f'{prefix}: selector n={len(ids)}, batch={batch}, RF train={x.shape}, evaluation={xt.shape}, k={k}',
        flush=True)
    started = time.monotonic()
    scored = args.out / (prefix + '.npz')
    input_scores = args.scores_from / scored.name if args.scores_from else scored
    if args.scores_from or scored.exists():
        with np.load(input_scores) as f:
            if str(f['training_hash']) != digest(y.astype(np.int64)) or str(
                    f['test_hash']) != test_hash:
                raise ValueError('Score checkpoint is from a different split')
            scores, config = f['scores'].copy(), json.loads(str(f['config']))
            if args.batch is not None and config['batch_size'] != batch:
                raise ValueError('Selector batch differs from the requested run')
            if config.get('profile', 'full') != profile or (profile == 'reduced'
                                                            and not np.array_equal(f['rows'], ids)):
                raise ValueError('Selector profile or training rows differ')
        if input_scores.resolve() != scored.resolve():
            shutil.copyfile(input_scores, scored)
    else:
        selector_x = StandardScaler(copy=False).fit_transform(x[ids]).astype(np.float32)
        scores, config = fit_scores(args.method, selector_x, y[ids], args.cache, args.device, batch,
                                    args.cpu_threads)
        del selector_x
        config.update(profile=profile, selector_rows=len(ids), cpu_threads=args.cpu_threads)
        if scores.shape != (d, ) or not np.isfinite(scores).all():
            raise ValueError('Invalid feature scores')
        with scored.with_suffix('.tmp').open('wb') as f:
            np.savez_compressed(f,
                                scores=scores,
                                rows=ids,
                                training_hash=digest(y.astype(np.int64)),
                                test_hash=test_hash,
                                config=json.dumps(config))
        scored.with_suffix('.tmp').replace(scored)
    selected = np.argsort(scores)[-k:]
    scaler = StandardScaler(copy=False)
    x = scaler.fit_transform(x)
    xt = scaler.transform(xt)
    model = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1)
    model.fit(x[:, selected], y)
    prob = model.predict_proba(xt[:, selected])
    if prob.shape[1] == 2:
        auc, ap_score = roc_auc_score(yt, prob[:, 1]), average_precision_score(yt, prob[:, 1])
    else:
        auc = roc_auc_score(yt, prob, multi_class='ovr')
        ap_score = np.mean([average_precision_score(yt == c, prob[:, c]) for c in model.classes_])
    pred = args.out / (prefix + '-pred.npz')
    np.savez_compressed(pred, y=yt, prob=prob, selected=selected)
    row = dict(dataset=args.dataset,
               method=args.method,
               features=d,
               train=len(y),
               test=len(yt),
               k=k,
               auroc=auc,
               aupr=ap_score,
               score=np.sqrt(auc * ap_score),
               test_hash=test_hash,
               matched_label_arrays=[m for m, h in ref_labels.items() if h == test_hash],
               split='challenge train/valid',
               selector_train=len(ids),
               profile=profile,
               seconds=time.monotonic() - started,
               config=config,
               evaluation_numpy=np.__version__,
               evaluation_sklearn=sklearn.__version__,
               replayed_selector_scores=bool(args.scores_from))
    if args.scores_from:
        original = json.loads((args.scores_from / (prefix + '.json')).read_bytes())
        row['original_fit_and_rf_seconds'] = original['seconds']
    result = args.out / (prefix + '.json')
    result.with_suffix('.tmp').write_text(json.dumps(row, allow_nan=False), encoding='utf-8')
    result.with_suffix('.tmp').replace(result)
    print(f'{prefix} AUROC={auc:.6f}, AP={ap_score:.6f}, score={row["score"]:.6f}', flush=True)


if __name__ == '__main__':
    main()
