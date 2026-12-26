"""Isolated CPU functional candidate: no extra observed/unlabelled X pool.

Two retained parameter sets exchange synthetic pairs; production defaults are untouched.
Small budgets test plumbing, not learning quality or feature-recovery efficacy.
"""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import torch  # Native runtime must load before NumPy on this workstation.
import numpy as np
from torch import nn
from torch.nn import functional as F

from studies.feature_ranking.admm_lr_flow_core import ConditionalLabelEndpoint, RHO, update_ratio_admm
from studies.feature_ranking.check_flow_fisher_init import flow_penalties
from src.deep_regularization.discrete_label_flow import (
    CategoricalLabelEndpoint, categorical_objective, generate_classes,
)


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def randn(shape, rng):
    return torch.randn(shape, generator=rng)


def source_data(task, cases, housing):
    """Read only existing caches; no generator, download, or extra-data input."""
    if task in ('ring', 'xor'):
        path = cases / f'{task}-fold0.npz'
        with np.load(path, allow_pickle=False) as data:
            rows = data['train']
            train_ids, valid_ids = rows[:64], rows[64:80]
            # Arbitrary first eight original positions: no support-truth lookup.
            tx = torch.tensor(data['x'][train_ids, :8], dtype=torch.float32)
            vx = torch.tensor(data['x'][valid_ids, :8], dtype=torch.float32)
            ty = torch.tensor(data['y'][train_ids], dtype=torch.long)
            vy = torch.tensor(data['y'][valid_ids], dtype=torch.long)
        sources = [path]
    else:
        sources = [housing / 'train.csv', housing / 'val.csv']
        def read(path, limit):
            with path.open(encoding='utf-8-sig') as f:
                records = []
                for i, row in enumerate(csv.DictReader(f)):
                    if i == limit:
                        break
                    records.append([float(v) for v in row.values()])
            values = torch.tensor(records, dtype=torch.float32)
            return values[:, 1:], values[:, :1]
        tx, ty = read(sources[0], 64)
        vx, vy = read(sources[1], 16)
        train_ids, valid_ids = np.arange(64), np.arange(16)
        ym, ys = ty.mean(), ty.std().clamp_min(1e-6)
        ty, vy = (ty-ym)/ys, (vy-ym)/ys
    assert len(tx) == 64 and len(vx) == 16 and torch.isfinite(tx).all()
    mean, std = tx.mean(0), tx.std(0).clamp_min(1e-6)
    tx, vx = (tx-mean)/std, (vx-mean)/std
    return tx, ty, vx, vy, dict(
        sources=[dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources],
        train_ids=train_ids.tolist(), validation_ids=valid_ids.tolist(),
        original_columns=list(range(tx.shape[1])), training_rows=64, validation_rows=16,
        extra_observed_rows=0, standardization='training-only',
        target='original discrete label' if task != 'housing' else 'original continuous housing target',
    )


class RetainedX(nn.Module):
    def __init__(self, base, variance):
        super().__init__()
        self.network = deepcopy(base)
        first = self.network.endpoint[0]
        expanded = nn.Linear(first.in_features+1, first.out_features)
        with torch.no_grad():
            expanded.weight[:, :-1].copy_(first.weight)
            expanded.weight[:, -1].zero_()
            expanded.bias.copy_(first.bias)
        self.network.endpoint[0] = expanded
        self.network.endpoint[-1] = nn.Linear(base.endpoint[-1].in_features, base.dimension)
        self.network.gate.requires_grad_(False)
        self.register_buffer('variance', variance.clamp_min(1e-6))

    def forward(self, noisy, t, condition=None):
        # All columns participate in joint X generation. No X-reconstruction gate gradient.
        slot = torch.zeros_like(t) if condition is None else condition.reshape(-1, 1).to(noisy)
        present = torch.zeros_like(t) if condition is None else torch.ones_like(t)
        pack = torch.cat((self.network.basis32(noisy, t).flatten(1), self.network.time(t), slot, present), 1)
        scale2 = self.variance*t.square()+(1-t).square()
        skip = self.variance*t*noisy/scale2
        return skip+(1-t)*self.network.endpoint(pack)/scale2.sqrt()


def fit_x(model, optimizer, x, y, rng, steps, synthetic=None):
    model.train()
    last = None
    for _ in range(steps):
        ids = torch.randint(len(x), (16,), generator=rng)
        target = x[ids]
        condition = None if y is None else y[ids]
        t = torch.rand((len(ids), 1), generator=rng)
        noisy = torch.lerp(randn(target.shape, rng), target, t)
        loss = (model(noisy, t, condition)-target).square().mean()
        if synthetic is not None:
            sx, sy = synthetic
            ids = torch.randint(len(sx), (16,), generator=rng)
            t = torch.rand((16, 1), generator=rng)
            loss = loss+.25*(model(torch.lerp(randn(sx[ids].shape, rng), sx[ids], t),
                                  t, sy[ids])-sx[ids]).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite X objective')
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        last = float(loss.detach())
    return last


@torch.no_grad()
def sample_x(model, count, rng, condition=None, steps=16):
    state = randn((count, model.network.dimension), rng)
    model.eval()
    for k in range(steps):
        t = state.new_full((count, 1), k/steps)
        clean = model(state, t, condition)
        state = state+(clean-state)/(steps-k)
    if not torch.isfinite(state).all():
        raise FloatingPointError('Non-finite X sample')
    return state


def task_loss(model, discrete, x, y, rng):
    t = torch.rand((len(x), 1), generator=rng)
    if discrete:
        return categorical_objective(model, x, y, t, source_rng=rng, path_rng=rng)
    noisy = torch.lerp(randn(y.shape, rng), y, t)
    return (model(x, noisy, t)-y).square().mean()


def fit_y(model, optimizer, discrete, x, y, rng, steps, *, synthetic=None, aux=None, c=0):
    model.train()
    for _ in range(steps):
        ids = torch.randint(len(x), (16,), generator=rng)
        loss = task_loss(model, discrete, x[ids], y[ids], rng)
        if synthetic is not None:
            sx, sy = synthetic
            ids = torch.randint(len(sx), (16,), generator=rng)
            loss = loss+.25*task_loss(model, discrete, sx[ids], sy[ids], rng)
        if aux is not None:
            z, u, counters = aux
            loss = loss+.5*RHO*(model.gate-z+u).square().sum()
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite Y objective')
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if aux is not None:
            counters['y_steps'] += 1
            if counters['y_steps'] % 32 == 0:
                update_ratio_admm(model, z, u, c)
                counters['z_updates'] += 1
    return float(loss.detach())


@torch.no_grad()
def sample_y(model, discrete, x, rng, steps=16):
    if discrete:
        return generate_classes(model, x, rng=rng, steps=steps)
    state = randn((len(x), 1), rng)
    model.eval()
    for k in range(steps):
        t = state.new_full(state.shape, k/steps)
        state = state+(model(x, state, t)-state)/(steps-k)
    if not torch.isfinite(state).all():
        raise FloatingPointError('Non-finite continuous Y sample')
    return state


@torch.no_grad()
def evaluate_y(model, discrete, x, y):
    return float(task_loss(model, discrete, x, y, torch.Generator().manual_seed(909)))


def run_case(task, args, output):
    x, y, vx, vy, meta = source_data(task, args.cases, args.housing)
    discrete = task != 'housing'
    anchor = dict(x=digest(x), y=digest(y), validation_x=digest(vx), validation_y=digest(vy))
    torch.manual_seed(112)
    base = ConditionalLabelEndpoint(x.shape[1], hidden_width=16)
    xmodel = RetainedX(base, x.var(unbiased=False))
    xo = torch.optim.AdamW(xmodel.parameters(), lr=.001, weight_decay=.0001)
    rng = torch.Generator().manual_seed(72)
    warm_x_loss = fit_x(xmodel, xo, x, None, rng, 24)
    # Copy only the pretrained hidden representation; retain both parameter sets afterwards.
    for dest, source in zip(base.endpoint[:-1].parameters(), xmodel.network.endpoint[:-1].parameters()):
        dest.data.copy_(source.data[:, :dest.shape[1]] if dest.ndim == 2 and source.shape != dest.shape
                        else source.data)
    ym = CategoricalLabelEndpoint(base, 2) if discrete else base
    assert not ({p.data_ptr() for p in ym.parameters()} & {p.data_ptr() for p in xmodel.parameters()})
    before = sample_x(xmodel, 16, torch.Generator().manual_seed(711))
    yo = torch.optim.AdamW(ym.parameters(), lr=.001, weight_decay=.0001)
    warm_y_loss = fit_y(ym, yo, discrete, x, y, torch.Generator().manual_seed(73), 24)
    after = sample_x(xmodel, 16, torch.Generator().manual_seed(711))
    assert torch.equal(before, after), 'Y update unexpectedly changed the retained X generator'
    pool_x = sample_x(xmodel, 16, torch.Generator().manual_seed(81))
    pool_y = sample_y(ym, discrete, pool_x, torch.Generator().manual_seed(82))
    initial_pool = (pool_x.detach(), pool_y.detach())
    # Original Auto grid, actual short CPU candidate fits, selected on real inner validation only.
    candidates = []
    with torch.no_grad():
        penalties = flow_penalties(ym)
    for c in penalties:
        m = deepcopy(ym)
        opt = torch.optim.AdamW(m.parameters(), lr=.001, weight_decay=.0001)
        opt.load_state_dict(deepcopy(yo.state_dict()))
        aux = (m.gate.detach().clone(), torch.zeros_like(m.gate), dict(y_steps=0, z_updates=0))
        loss = fit_y(m, opt, discrete, x, y, torch.Generator().manual_seed(83), 32,
                     synthetic=initial_pool, aux=aux, c=float(c))
        score = evaluate_y(m, discrete, vx, vy)
        candidates.append((score, float(c), m, opt, aux, loss))
    score, c, ym, yo, aux, _ = min(candidates, key=lambda q: q[0])
    rows = []
    for iteration in range(2):
        consumed_x_hash, consumed_y_hash = digest(pool_x), digest(pool_y)
        xloss = fit_x(xmodel, xo, x, y, torch.Generator().manual_seed(90+iteration), 16,
                      synthetic=(pool_x, pool_y))
        condition = pool_y.detach().clone()
        next_x = sample_x(xmodel, 16, torch.Generator().manual_seed(100+iteration), condition)
        # Condition labels remain recorded. New forward Y is a refreshed, separate pool field.
        next_y = sample_y(ym, discrete, next_x, torch.Generator().manual_seed(110+iteration))
        generated_x_hash, generated_y_hash = digest(next_x), digest(next_y)
        x_before_y = sample_x(xmodel, 16, torch.Generator().manual_seed(711), condition)
        yloss = fit_y(ym, yo, discrete, x, y, torch.Generator().manual_seed(120+iteration), 32,
                      synthetic=(next_x.detach(), condition), aux=aux, c=c)
        x_after_y = sample_x(xmodel, 16, torch.Generator().manual_seed(711), condition)
        assert torch.equal(x_before_y, x_after_y)
        rows.append(dict(iteration=iteration, consumed_pool_x=consumed_x_hash,
                         consumed_pool_y=consumed_y_hash, generated_x=generated_x_hash,
                         regenerated_y=generated_y_hash, y_training_target='recorded X-generation condition',
                         x_loss=xloss, y_loss=yloss, validation_native_loss=evaluate_y(ym, discrete, vx, vy),
                         y_steps=aux[2]['y_steps'], z_updates=aux[2]['z_updates'],
                         real_anchor_batch=16, synthetic_batch=16, synthetic_weight=.25,
                         x_sample_unchanged_by_y_update=True))
        torch.save(dict(x=next_x, condition_y=condition, regenerated_y=next_y,
                        old_x=pool_x, old_y=pool_y), output/f'{task}-pool{iteration}.pt')
        pool_x, pool_y = next_x.detach(), next_y.detach()
    assert rows[1]['consumed_pool_x'] == rows[0]['generated_x']
    assert rows[1]['consumed_pool_y'] == rows[0]['regenerated_y']
    assert anchor == dict(x=digest(x), y=digest(y), validation_x=digest(vx), validation_y=digest(vy))
    assert aux[2]['z_updates'] == 3
    torch.save(dict(x=xmodel.state_dict(), y=ym.state_dict(), x_optimizer=xo.state_dict(),
                    y_optimizer=yo.state_dict(), z=aux[0], u=aux[1], counters=aux[2], c=c,
                    real_anchor=anchor, rng_recipe='separate fixed CPU streams in source'), output/f'{task}-state.pt')
    return dict(task=task, status='functional_pass', source=meta, real_data_hashes=anchor,
                warm_x_loss=warm_x_loss, warm_y_loss=warm_y_loss,
                x_sample_exactly_preserved_after_y_warmup=True,
                auto_candidates=[dict(c=q[1], validation=q[0]) for q in candidates], selected_c=c,
                rounds=rows, gate=ym.gate.detach().tolist(),
                scores=(ym.gate.detach().abs()*ym.column_norm()).tolist(),
                ranking_gain_tested=False, generation_quality_established=False,
                regression_generated_y_is_continuous=not discrete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--cases', type=Path, default=Path('.tmp/all-baselines-512-20261128/cases'))
    parser.add_argument('--housing', type=Path,
                        default=Path('.tmp/downstream-baselines-auto-20261211/data/california_housing'))
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(dict(status='preflight_only', device='cpu', extra_observed_x=0,
                              tasks=['ring', 'xor', 'housing'], execution_requested=False)))
        return
    if args.output.exists():
        raise FileExistsError('Use a fresh output directory; do not overwrite existing evidence')
    args.output.mkdir(parents=True)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    start = time.perf_counter()
    try:
        results = [run_case(task, args, args.output) for task in ('ring', 'xor', 'housing')]
        report = dict(status='passed', device='cpu', torch=str(torch.__version__),
                      interpreter=sys.executable, seconds=time.perf_counter()-start,
                      source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      extra_observed_x=0, gpu_used=False, results=results,
                      scope='small functional candidate; not a benchmark or an EM guarantee')
        (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps(dict(status=report['status'], seconds=report['seconds'], tasks=len(results))))
    except Exception as exc:
        (args.output/'failure.json').write_text(json.dumps(dict(type=type(exc).__name__, detail=str(exc))),
                                              encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
