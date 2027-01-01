"""Compare gate initializations and local Auto LassoFlexNet on identical folds."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import torch
import numpy as np

from src.deep_regularization.lassoflexnet import FlexConfig
from .ablate_conditional_flow import new_model
from .admm_lr_flow_core import (
    RHO, SOFT_PENALTY_BOUNDS, STEPS_PER_CANDIDATE, WARMUP, X_STEPS,
    clean_y_objective, cuda_optimizer, fit_label_segment_cuda, pretrain_x,
)
from .check_adamw_admm_lr import BASE_LR, constant
from .ranking_lassoflexnet import fit_flex
from .ranking_seed_sweep import digest, generate_cases


RECIPE_NAMES = ('warm', 'ones', 'fisher')
TASKS = ('xor', 'ring')
PATH_SIZE = 3


def write_json(path, data):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def label_noise(y, seed, draws):
    rng = torch.Generator().manual_seed(seed)
    shape = (draws, len(y), 1)
    times = torch.rand(shape, generator=rng).to(y)
    noise = torch.randn(shape, generator=rng).to(y)
    return times, torch.lerp(noise, y, times)


def fisher_diagonal(model, x, y):
    def loss(gate, basis, y_t, time, target):
        prediction = model.predict_from_basis(basis[None], y_t[None], time[None], gate=gate)
        return (prediction - target).square().sum()

    per_row = torch.func.vmap(torch.func.grad(loss), in_dims=(None, 0, 0, 0, 0))
    times, noisy = label_noise(y, seed=690, draws=4)
    ones = torch.ones_like(model.gate)
    result = torch.zeros_like(ones)
    for time, y_t in zip(times, noisy):
        basis = model.basis32(x, time)
        for batch in range(0, len(y), 128):
            rows = slice(batch, batch + 128)
            gradients = per_row(ones, basis[rows], y_t[rows], time[rows], y[rows])
            result += gradients.detach().square().sum(0)
    return result / (len(y) * len(times))


def fisher_gate(fisher):
    if not bool(torch.isfinite(fisher).all()):
        raise FloatingPointError('Non-finite per-sample Fisher estimate')
    values, indices = fisher.sort(stable=True)
    _, counts = torch.unique_consecutive(values, return_counts=True)
    midranks = (counts.cumsum(0) - .5 * (counts + 1)).repeat_interleave(counts)
    result = torch.empty_like(fisher)
    result[indices] = .95 + .1 * midranks / (len(fisher) - 1)
    return result


def flow_penalties(model):
    center = (RHO * model.gate.detach().abs()).clamp(*SOFT_PENALTY_BOUNDS)
    critical = (center * model.column_norm()).double().cpu().numpy()
    lower = .25 * np.quantile(critical, .1)
    upper = 1.05 * np.quantile(critical, .9)
    if not 0 < lower < upper < float('inf'):
        raise ValueError('Invalid ADMM calibration from the shared unpenalized endpoint')
    return np.geomspace(lower, upper, PATH_SIZE)


def ranking(scores, permutation):
    order = np.argsort(-scores, kind='stable')
    rank = np.argsort(order) + 1
    truth_in_original_order = np.argsort(permutation)[:2]
    ranks = rank[truth_in_original_order].tolist()
    truth_scores = scores[truth_in_original_order]
    tied = np.any((scores[:, None] == truth_scores).sum(0) > 1)
    return dict(truth_ranks=ranks, top2_hits=sum(r <= 2 for r in ranks), truth_score_tie=bool(tied),
                top2_features=(permutation[order[:2]] + 1).tolist(), scores=scores.tolist())


@torch.no_grad()
def score_model(model, permutation):
    return ranking((model.column_norm() * model.gate.abs()).cpu().numpy(), permutation)


def fit_flow(model, case, x, y, fit, valid):
    pretraining = pretrain_x(model, x[fit], x[valid])
    optimizer = cuda_optimizer(model.parameters(), learning_rate=BASE_LR)
    schedule = constant(optimizer)
    paths = torch.Generator().manual_seed(17)
    fit_label_segment_cuda(model, x[fit], y[fit], optimizer, schedule, paths, WARMUP,
                           objective=clean_y_objective, feature_dropout=.5,
                           dropout_rng=torch.Generator().manual_seed(19))
    optimizer.state.pop(model.gate, None)
    warm_model, warm_optimizer = deepcopy(model.state_dict()), deepcopy(optimizer.state_dict())
    path_state = paths.get_state()
    fisher = fisher_diagonal(model, x[fit], y[fit])
    initial_gates = dict(warm=model.gate.detach().clone(), ones=torch.ones_like(model.gate),
                         fisher=fisher_gate(fisher))
    penalties = flow_penalties(model)
    times, noisy = label_noise(y[valid], seed=691, draws=4)
    arms = {}
    for name in RECIPE_NAMES:
        candidates = []
        for penalty in penalties:
            model.load_state_dict(warm_model)
            optimizer.load_state_dict(deepcopy(warm_optimizer))
            paths.set_state(path_state)
            with torch.no_grad():
                model.gate.copy_(initial_gates[name])
            initial = score_model(model, case['permutation'])
            z, _ = fit_label_segment_cuda(model, x[fit], y[fit], optimizer, schedule, paths,
                                          STEPS_PER_CANDIDATE, float(penalty), objective=clean_y_objective)
            with torch.no_grad():
                validation = torch.stack([(model(x[valid], y_t, time) - y[valid]).square().mean()
                                          for y_t, time in zip(noisy, times)]).mean().item()
            candidates.append(dict(penalty=float(penalty), validation_mse=validation,
                                   active_z=int(z.count_nonzero()), **score_model(model, case['permutation'])))
            print(f'gate={name} C={penalty:.6g} dev_mse={validation:.6f} '
                  f'truth_ranks={candidates[-1]["truth_ranks"]}', flush=True)
        arms[name] = dict(initial=initial, candidates=candidates,
                          selected=min(candidates, key=lambda run: run['validation_mse']))
    return dict(arms=arms, penalties=penalties.tolist(), pretraining=pretraining,
                fisher=ranking(fisher.cpu().numpy(), case['permutation']))


def fit_flex_auto(case, fit, valid):
    rows = np.concatenate((fit, valid))
    x = case['x'][rows][:, case['permutation']]
    scores, result = fit_flex(
        x, case['y'][rows], config=FlexConfig(), device='cuda', path_size=PATH_SIZE,
        lambda_start='auto', standardize_on_fit=True,
        validation_split=(np.arange(len(fit)), np.arange(len(fit), len(rows))),
    )
    return dict(**ranking(scores, case['permutation']), calibration=result['auto_calibration'],
                selected_lambda=result['selected_lambda'], history=result['history'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dimensions', nargs='+', type=int, default=[512, 1024, 1048])
    parser.add_argument('--seeds', nargs='+', type=int, default=[7])
    parser.add_argument('--folds', nargs='+', type=int, choices=range(6), default=[0])
    parser.add_argument('--method', choices=['both', 'flow', 'flex'], default='both')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.28)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                    path_size=PATH_SIZE, warmup=WARMUP, x_steps=X_STEPS, dropout=.5, width=128,
                    channels=8, admm_steps=STEPS_PER_CANDIDATE, rho=RHO, lr=BASE_LR,
                    sources={str(path): sha256(Path(path).read_bytes()).hexdigest() for path in (
                        Path(__file__), Path(__file__).with_name('admm_lr_flow_core.py'),
                        Path(__file__).with_name('ablate_conditional_flow.py'),
                        Path(__file__).with_name('ranking_lassoflexnet.py'),
                        Path(__file__).with_name('ranking_seed_sweep.py'),
                        'src/deep_regularization/lassoflexnet.py')})
    manifest_path = args.out / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Use a separate output directory when the experiment implementation changes')
    write_json(manifest_path, manifest)
    for seed in args.seeds:
        for fold in args.folds:
            for dimension in args.dimensions:
                for task in TASKS:
                    identity = dict(task=task, dimension=dimension, seed=seed, fold=fold)
                    print(identity, flush=True)
                    case = list(generate_cases(seed, task, dimension))[fold]
                    x_fit_order = np.random.default_rng(15).permutation(case['train'])
                    fit, valid = x_fit_order[128:], x_fit_order[:128]
                    identity.update(data_sha256=digest(case), split_sha256=digest(dict(fit=fit, valid=valid,
                                                                                      test=case['test'])))
                    stem = f'{task}-{dimension}-seed{seed}-fold{fold}'
                    output_flow = args.out / f'{stem}-flow.json'
                    if args.method in ('both', 'flow') and not output_flow.exists():
                        model = new_model(dimension, 128, 8).cuda()
                        x = torch.as_tensor(case['x'][:, case['permutation']], dtype=torch.float32, device='cuda')
                        y = torch.as_tensor(2 * case['y'] - 1, dtype=torch.float32, device='cuda')[:, None]
                        write_json(output_flow, dict(**identity, **fit_flow(model, case, x, y, fit, valid)))
                    output_flex = args.out / f'{stem}-flex.json'
                    if args.method in ('both', 'flex') and not output_flex.exists():
                        write_json(output_flex, dict(**identity, **fit_flex_auto(case, fit, valid)))


if __name__ == '__main__':
    main()
