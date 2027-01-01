"""Retrain downstream baselines on matched tabular splits with 50% noise columns."""

import argparse
from copy import deepcopy
from functools import partial
from hashlib import sha1, sha256
import importlib.util
import json
from pathlib import Path
import time

import torch
import numpy as np
import pandas as pd
from lassonet import LassoNetClassifier, LassoNetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import f_classif, f_regression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier, XGBRegressor

from src.deep_regularization.lassoflexnet import FlexConfig
from .check_flow_fisher_init import flow_penalties, write_json
from .ranking_lassoflexnet import fit_flex
from .ranking_seed_sweep import digest


DATASETS = dict(higgs_small=('binary', 98050, 28), covtype=('multiclass', 581012, 54),
                california_housing=('regression', 20640, 8))
METHODS = ('all', 'univariate', 'rf', 'xgb', 'lassonet', 'flex', 'flow')
DEVICE = 'cuda'
SELECTOR_SEED = 0
POSITIVE_PATH_SIZE = 3
EVAL_SEEDS = (1, 2, 3)
MLP_RATES = (.001, .003)
MLP_STEPS = 1800


def load_case(data_root, name, *, expansion='random_feats', fraction=.5):
    task, expected_rows, original_width = DATASETS[name]
    sources = [data_root / name / f'{part}.csv' for part in ('train', 'val', 'test')]
    table = pd.concat((pd.read_csv(path, dtype=np.float32) for path in sources), ignore_index=True)
    x = table.drop(columns='target').to_numpy(dtype=np.float32, copy=True)
    y = table['target'].to_numpy(copy=True)
    if x.shape != (expected_rows, original_width) or not np.isfinite(y).all():
        raise ValueError(f'Unexpected data shape or missing target values for {name}')
    if task != 'regression':
        y = np.unique(y, return_inverse=True)[1]
    rng = np.random.RandomState(0)
    expanded = int(original_width/(1-fraction)*fraction)
    pairs = None
    if expansion == 'random_feats':
        additional = rng.randn(len(y), expanded).astype(np.float32)
    elif expansion == 'secondorder_feats':
        stock = int(original_width/.1*.9)
        left = rng.choice(original_width, stock, replace=True)[:expanded]
        right = rng.choice(original_width, stock, replace=True)[:expanded]
        pairs = np.column_stack((left, right)).tolist()
        additional = x[:, left]*x[:, right]
    else:
        raise ValueError(f'Unknown expansion: {expansion}')
    x = np.column_stack((x, additional))
    indices = np.arange(len(y))
    stratify = y if task != 'regression' else None
    development, test = train_test_split(indices, test_size=.2, random_state=0, stratify=stratify)
    stratify_dev = stratify[development] if stratify is not None else None
    train, val = train_test_split(development, test_size=.15/.8, random_state=0, stratify=stratify_dev)
    assert np.array_equal(np.sort(np.concatenate((train, val, test))), indices)
    parts = dict(train=train, val=val, test=test)
    missing = ~np.isfinite(x)
    missing_count = int(missing.sum())
    if missing_count:
        fill = np.nanmedian(np.where(missing[train], np.nan, x[train]), axis=0)
        if not np.isfinite(fill).all():
            raise ValueError('A feature has no observed training values')
        rows, columns = np.where(missing)
        x[rows, columns] = fill[columns]
    center, scale = x[train].mean(0), x[train].std(0)
    # Preserve continuous values and scale strictly from the fitting partition.
    x = (x-center) / np.where(scale > 1e-6, scale, 1.)
    target_mean, target_scale = 0., 1.
    if task == 'regression':
        target_mean, target_scale = float(y[train].mean()), float(y[train].std())
        y = (y-target_mean) / target_scale
    xp = {key: np.ascontiguousarray(x[index]) for key, index in parts.items()}
    yp = {key: np.ascontiguousarray(y[index]) for key, index in parts.items()}
    metadata = dict(task=task, original_width=original_width, expanded_width=x.shape[1],
                    split_sizes={key: len(part) for key, part in parts.items()},
                    source_sha1={path.name: sha1(path.read_bytes()).hexdigest() for path in sources},
                    split_sha256=digest(parts), source='AutoGluon mirror of Yandex tabular datasets',
                    independent_noise_fraction=fraction if expansion == 'random_feats' else 0.,
                    expansion=expansion, expansion_fraction=fraction, secondorder_pairs=pairs,
                    split_seed=0, noise_seed=0,
                    target_mean=target_mean, target_scale=target_scale, training_median_imputed_cells=missing_count)
    return xp, yp, metadata


def lassonet_scores(x, y, task):
    constructor = LassoNetRegressor if task == 'regression' else LassoNetClassifier
    estimator = constructor(hidden_dims=(64, 64), lambda_start='auto', M=10, batch_size=2048,
                            n_iters=(12, 6), patience=(4, 3), verbose=0, device=DEVICE,
                            random_state=SELECTOR_SEED, torch_seed=SELECTOR_SEED,
                            optim=(partial(torch.optim.Adam, lr=.001), partial(torch.optim.SGD, lr=.01, momentum=.9)))

    def calibrated_path():
        # Native Auto rule in LassoNet 0.0.22, with an explicit finite pilot budget.
        start = estimator.model.lambda_start(M=estimator.M) / .01 / 10
        yield from np.geomspace(start, start * 100, POSITIVE_PATH_SIZE).tolist()

    path = estimator.path(x['train'], y['train'], X_val=x['val'], y_val=y['val'],
                          lambda_seq=calibrated_path(), return_state_dicts=True)
    selected = min(path[1:], key=lambda item: item.val_loss)
    strength = estimator.feature_importances_.cpu().numpy()
    norm = selected.state_dict['skip.weight'].norm(dim=0).cpu().numpy()
    order = np.lexsort((-norm, -strength))
    scores = np.empty(len(order))
    scores[order] = np.arange(len(order), 0, -1)
    return scores, dict(path=[dict(penalty=float(item.lambda_), validation=float(item.val_loss),
                                    active=int(item.selected.sum()), epochs=item.n_iters) for item in path],
                        selected_lambda=float(selected.lambda_), ranking='path exit strength, skip norm breaks ties')


def flex_scores(x, y, task):
    train_size = len(y['train'])
    rows = np.arange(train_size + len(y['val']))
    scores, result = fit_flex(np.concatenate((x['train'], x['val'])), np.concatenate((y['train'], y['val'])),
                             config=FlexConfig(), device=DEVICE, seed=SELECTOR_SEED, pretrain_epochs=12,
                             path_epochs=6, patience=4, batch_size=1024, path_size=POSITIVE_PATH_SIZE,
                             lambda_start='auto', validation_split=(rows[:train_size], rows[train_size:]),
                             task=task)
    return scores, dict(path=result['history'], selected_lambda=result['selected_lambda'],
                        auto_calibration=result['auto_calibration'],
                        feature_score='beta group L2' if task == 'multiclass' else 'absolute beta')


def load_flow_reference(root):
    path = root / 'pinned/experiments/ours_vs_lasso/multiclass_flow.py'
    spec = importlib.util.spec_from_file_location('downstream_vector_flow', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def flow_scores(x, y, task, reference):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        scores, records = train_vector_flow(x, y, task, reference)
    torch.cuda.current_stream().wait_stream(stream)
    return scores, records


def train_vector_flow(x, y, task, reference):
    torch.manual_seed(SELECTOR_SEED)
    training_x, valid_x = (torch.from_numpy(x[part]).to(DEVICE) for part in ('train', 'val'))
    if task == 'regression':
        training_y, valid_y = (torch.from_numpy(y[part]).to(DEVICE)[:, None] for part in ('train', 'val'))
    else:
        codes = reference.simplex(int(y['train'].max()) + 1).to(DEVICE)
        training_y, valid_y = (codes[torch.from_numpy(y[part]).to(DEVICE)] for part in ('train', 'val'))
    model = reference.VectorEndpoint(training_x.shape[1], training_y.shape[1]).to(DEVICE)
    reference.pretrain(model, training_x, 256, 1500)
    spatial = training_x.new_empty((*training_x.shape, 8))
    for start in range(0, len(training_x), 8192):
        spatial[start:start+8192] = reference.flow.spatial_basis(training_x[start:start+8192])
    model.gate.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=torch.tensor(.001, device=DEVICE), weight_decay=.0001,
                            fused=True, capturable=True)
    rng = torch.Generator().manual_seed(17)
    masks = (torch.rand((3000, training_x.shape[1]), generator=torch.Generator().manual_seed(19)) > .5)
    masks = masks.to(device=DEVICE, dtype=training_x.dtype).mul_(2)
    reference.segment(model, spatial, training_y, opt, rng, 3000, 256, masks=masks, graph=True)
    with torch.no_grad():
        penalties = flow_penalties(model)
    model.gate.requires_grad_(True)
    weights, optim, draws = deepcopy(model.state_dict()), deepcopy(opt.state_dict()), rng.get_state()
    rng_val = torch.Generator(device=DEVICE).manual_seed(691)
    t = torch.rand((len(valid_y), 1), generator=rng_val, device=DEVICE)
    noise = torch.randn(valid_y.shape, generator=rng_val, device=DEVICE)
    noisy = torch.lerp(noise, valid_y, t)
    candidates = []
    for penalty in penalties:
        model.load_state_dict(weights)
        opt.load_state_dict(deepcopy(optim))
        rng.set_state(draws)
        z, _, _ = reference.segment(model, spatial, training_y, opt, rng, 6000, 256,
                                    penalty=float(penalty), graph=True)
        with torch.no_grad():
            error = 0.
            for start in range(0, len(valid_y), 2048):
                rows = slice(start, start+2048)
                error += (model(valid_x[rows], noisy[rows], t[rows])-valid_y[rows]).square().sum().item()
            scores = (model.column_norm() * model.gate.abs()).cpu().numpy().copy()
        candidates.append(dict(penalty=float(penalty), validation=error/valid_y.numel(),
                               active=int(z.count_nonzero()), scores=scores.tolist()))
        print(f'Flow C={penalty:.7g}, validation MSE {candidates[-1]["validation"]:.6f}', flush=True)
    choice = min(candidates, key=lambda item: item['validation'])
    return np.asarray(choice['scores']), dict(path=candidates, selected_lambda=choice['penalty'],
                                             y_warmup_steps=3000, admm_steps=6000,
                                             target_encoding='standardized scalar' if task == 'regression' else 'simplex')


def select_features(method, x, y, info, root):
    task, budget = info['task'], info['original_width']
    if method == 'all':
        return np.arange(info['expanded_width']), {}
    if method == 'univariate':
        score_fn = f_regression if task == 'regression' else f_classif
        scores, _ = score_fn(x['train'], y['train'])
        extra = {}
    elif method == 'rf':
        constructor = RandomForestRegressor if task == 'regression' else RandomForestClassifier
        selector = constructor(n_estimators=80, max_depth=14, max_samples=min(32768, len(y['train'])),
                               random_state=SELECTOR_SEED, n_jobs=1)
        selector.fit(x['train'], y['train'])
        scores, extra = selector.feature_importances_, selector.get_params()
    elif method == 'xgb':
        constructor = XGBRegressor if task == 'regression' else XGBClassifier
        selector = constructor(n_estimators=180, max_depth=5, learning_rate=.1, device=DEVICE,
                               tree_method='hist', random_state=SELECTOR_SEED, n_jobs=1)
        selector.fit(x['train'], y['train'])
        scores, extra = selector.feature_importances_, dict(estimators=180, max_depth=5, eta=.1)
    elif method == 'lassonet':
        scores, extra = lassonet_scores(x, y, task)
    elif method == 'flex':
        scores, extra = flex_scores(x, y, task)
    else:
        scores, extra = flow_scores(x, y, task, load_flow_reference(root))
    scores = np.nan_to_num(scores, nan=-np.finfo(np.float32).max)
    if scores.shape != (info['expanded_width'],) or not np.isfinite(scores).all():
        raise ValueError('Selector did not return one finite score per original input column')
    ranking = np.argsort(-scores, kind='stable')
    return ranking[:budget], dict(**extra, scores=scores.tolist())


def downstream(x, y, columns, info):
    task = info['task']
    features = {part: torch.from_numpy(values[:, columns].copy()).to(DEVICE) for part, values in x.items()}
    targets = {part: torch.from_numpy(values).to(DEVICE) for part, values in y.items()}
    outputs = 1 if task == 'regression' else int(y['train'].max()) + 1
    loss_fn = torch.nn.MSELoss() if task == 'regression' else torch.nn.CrossEntropyLoss()

    def metric(output, target):
        if task == 'regression':
            rmse = float((output[:, 0]-target).square().mean().sqrt()) * info['target_scale']
            return dict(rmse=rmse), -rmse
        acc = float((output.argmax(dim=1) == target).float().mean())
        if task == 'multiclass':
            return dict(accuracy=acc), acc
        auroc = float(roc_auc_score(target.cpu().numpy(), (output[:, 1]-output[:, 0]).cpu().numpy()))
        return dict(auroc=auroc, accuracy=acc), auroc

    def fit(seed, lr, report_test):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(torch.nn.Linear(len(columns), 128), torch.nn.SiLU(), torch.nn.Dropout(.1),
                                  torch.nn.Linear(128, 128), torch.nn.SiLU(), torch.nn.Dropout(.1),
                                  torch.nn.Linear(128, outputs)).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4, fused=True)
        generator = torch.Generator(device=DEVICE).manual_seed(seed)
        best, state, best_step = -float('inf'), None, 0
        for step in range(1, MLP_STEPS + 1):
            net.train()
            batch = torch.randint(len(y['train']), (1024,), device=DEVICE, generator=generator)
            output = net(features['train'][batch])
            if task == 'regression':
                output = output[:, 0]
            opt.zero_grad(set_to_none=True)
            loss_fn(output, targets['train'][batch]).backward()
            opt.step()
            if step % 300 == 0:
                net.eval()
                with torch.no_grad():
                    _, value = metric(net(features['val']), targets['val'])
                if value > best:
                    best, best_step, state = value, step, deepcopy(net.state_dict())
        result = dict(seed=seed, lr=lr, validation_objective=best, checkpoint_update=best_step)
        if report_test:
            net.load_state_dict(state)
            net.eval()
            with torch.no_grad():
                result['test'], _ = metric(net(features['test']), targets['test'])
        return result

    validation = [fit(0, lr, report_test=False) for lr in MLP_RATES]
    selected_lr = max(validation, key=lambda item: item['validation_objective'])['lr']
    return dict(validation=validation, evaluation=[fit(seed, selected_lr, report_test=True) for seed in EVAL_SEEDS])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=tuple(DATASETS), default=list(DATASETS))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.35)
    root = args.root.resolve()
    out = root / 'results'
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), selector_seed=SELECTOR_SEED,
                    positive_path_budget=POSITIVE_PATH_SIZE, mlp_eval_seeds=list(EVAL_SEEDS), mlp_steps=MLP_STEPS,
                    downstream_rates=list(MLP_RATES), flow_source_commit='996f221b4e756d91afd57fec808e7b9f49a8d9c3',
                    runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    guide = out / 'manifest.json'
    if guide.exists() and json.loads(guide.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Use a new output directory for a different protocol')
    write_json(guide, manifest)
    for dataset in args.datasets:
        x, y, info = load_case(root / 'data', dataset)
        print(dataset, info, flush=True)
        for method in args.methods:
            target = out / f'{dataset}-{method}.json'
            if target.exists():
                continue
            start = time.perf_counter()
            info_and_name = dict(dataset=dataset, method=method, **info)
            if method == 'flex' and info['task'] != 'binary':
                write_json(target, dict(**info_and_name, status='unsupported', reason='Local LassoFlexNet supports binary numeric training only'))
                continue
            rank_path = out / f'{dataset}-{method}-selection.json'
            if rank_path.exists():
                rank = json.loads(rank_path.read_text(encoding='utf-8'))
                columns, selector = np.asarray(rank['columns']), rank['selector']
            else:
                print(f'{dataset} {method}: fitting selector', flush=True)
                columns, selector = select_features(method, x, y, info, root)
                write_json(rank_path, dict(columns=columns.tolist(), selector=selector))
            print(f'{dataset} {method}: training downstream on {len(columns)} columns', flush=True)
            result = downstream(x, y, columns, info)
            write_json(target, dict(**info_and_name, status='ok', columns=columns.tolist(),
                                    selector=selector, **result, seconds=time.perf_counter()-start))
            print(f'{dataset} {method}: {[row["test"] for row in result["evaluation"]]}', flush=True)


if __name__ == '__main__':
    main()
