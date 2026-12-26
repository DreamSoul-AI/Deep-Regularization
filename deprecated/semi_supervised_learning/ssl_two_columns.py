"""Two known coordinates, five matched classifiers. No ranking or C tuning."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

from .ssl_labels import confidence_targets, masked_pseudo_ce, strong_view
from studies.feature_ranking.admm_lr_flow_core import ConditionalLabelEndpoint
from .bootstrap_xy_cpu import RetainedX
from .diagnose_xy_bootstrap_pools import labels_from_coordinates
from studies.feature_ranking.prepare_discrete_label_comparison import fingerprint
from .ranking_xy_bootstrap_gpu import graph_updates

INDEX_SHA = '88959fe20d1ea8ea804f14510a71e391673ced38e0da0ef88e3ac7b2c92ab410'
ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / '.tmp/highdim-ssl-volume-20261224/run-v5'
SHARED = ROOT / '.shared/artifacts'
TASKS = ('ring', 'xor')
ARMS = ('full', 'generated', 'corrected', 'few', 'hidden')
COMPARISONS = {'A': ('full', 'generated'), 'B': ('few', 'hidden'), 'C': ('generated', 'corrected')}
STEPS, BATCH = 1200, 128
X_STEPS = (1500, 500)
DRAW_STEPS = 32


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, payload):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)


def output_path(approved_root, name):
    actual = SHARED.resolve(strict=True)
    if not SHARED.is_symlink() and not SHARED.is_junction():
        raise ValueError('No shared artifact link')
    if actual != approved_root.resolve(strict=True) or actual.drive == ROOT.drive:
        raise ValueError('Shared destination changed or on repository drive')
    if not name.startswith('ssl-two-columns-') or not all(c.isalnum() or c == '-' for c in name):
        raise ValueError('Use a fresh two-column experiment name')
    dest = actual / name
    if dest.exists() or dest.is_symlink() or dest.is_junction():
        raise FileExistsError(dest)
    return dest


def cases(source=ORIGINAL):
    index = source / 'cells.json'
    if sha(index) != INDEX_SHA:
        raise ValueError('Case index differs from frozen v5')
    entries = json.loads(index.read_text(encoding='utf-8-sig'))
    names = {f'{t}-seed{s}-fold{f}' for t in TASKS for s in range(3) for f in range(6)}
    if len(entries) != 36 or {c['name'] for c in entries} != names:
        raise ValueError('Missing or duplicate Fold')
    return entries


def load_case(cell, source=ORIGINAL):
    task, seed, fold = (cell[k] for k in ('task', 'seed', 'fold'))
    name = f'{task}-seed{seed}-fold{fold}'
    path = source / 'cases' / (name + '.npz')
    if cell['name'] != name or sha(path) != cell['sha256']:
        raise ValueError(f'Unexpected source for {name}')
    with np.load(path, allow_pickle=False) as data:
        p, support = data['permutation'], data['support']
        raw, y = data['x'], data['y']
        if (raw.shape != (1000, 2048) or not np.array_equal(np.sort(p), np.arange(2048))
                or not np.array_equal(support, np.flatnonzero(p < 2))):
            raise ValueError('Bad coordinate mapping')
        x = raw[:, :2].copy()
        split = {k: data[k] for k in ('train', 'val', 'test')}
    if not np.array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(len(x))):
        raise ValueError('Invalid split')
    if not np.array_equal(y, labels_from_coordinates(task, x)):
        raise ValueError(f'Rule mismatch for {name}')
    ident = dict(raw_x_sha256=fingerprint(raw), y_sha256=fingerprint(y),
                 split_sha256={k: fingerprint(v) for k, v in split.items()})
    if ident != cell['identity']:
        raise ValueError(f'Bad identity for {name}')
    return x, y, split


def case_seed(cell):
    return 260000 + 1000 * TASKS.index(cell['task']) + 100 * cell['seed'] + 10 * cell['fold']


def hide_labels(train, seed):
    shuffled = np.random.default_rng(seed).permutation(train)
    return np.split(shuffled, [len(train) // 10])


def all_inputs(source=ORIGINAL):
    loaded = [(c, *load_case(c, source)) for c in cases(source)]
    for task in TASKS:
        for seed in range(3):
            group = [(x, y, s) for c, x, y, s in loaded if (c['task'], c['seed']) == (task, seed)]
            if len({(fingerprint(x), fingerprint(y)) for x, y, _ in group}) != 1:
                raise ValueError('Different data for the same seed')
            if not np.array_equal(np.sort(np.concatenate([s['test'] for _, _, s in group])), np.arange(1000)):
                raise ValueError('Outer test rows must partition the seed')
    return loaded


def rng(seed, device):
    return torch.Generator(device=device).manual_seed(seed)


def optimizer(module, weight_decay):
    return torch.optim.AdamW(module.parameters(), lr=.001, weight_decay=weight_decay,
                             fused=True, capturable=True)


def generate(x, y, seed):
    # Cache knots on-device so RetainedX.forward can be captured in a CUDA graph.
    torch.manual_seed(seed)
    gen = RetainedX(ConditionalLabelEndpoint(2), x.var(unbiased=False)).to(x.device)
    spatial = x.new_tensor([-2.5, -1.5, -.65, 0., .65, 1.5, 2.5])
    temporal = x.new_tensor([0., 1/3, 2/3, 1.])

    def basis(a, t):
        phi = (-(a[..., None] - spatial).square() / .65).exp()
        phi = torch.cat((phi, a[..., None]), -1)
        psi = (-(t - temporal).square() / .10).exp()
        return (phi[..., None] * psi[:, None, None, :]).flatten(-2)

    with torch.no_grad():
        probe = torch.linspace(0, 1, 8, device=x.device)[:, None]
        torch.testing.assert_close(basis(x[:8], probe), gen.network.basis32(x[:8], probe))
    gen.network.basis32 = basis
    opt = optimizer(gen, .0001)
    stream = rng(seed + 1, x.device)
    losses = []
    for stage, steps in enumerate(X_STEPS):
        ids = torch.randint(len(x), (steps, 256), generator=stream, device=x.device)
        times = torch.rand((steps, 256, 1), generator=stream, device=x.device)
        noise = torch.randn((steps, 256, 2), generator=stream, device=x.device)

        def backward(index):
            rows = ids[index].reshape(256)
            t = times[index].reshape(256, 1)
            target = x[rows]
            z = torch.lerp(noise[index].reshape_as(target), target, t)
            condition = 2 * y[rows].float() - 1 if stage else None
            loss = (gen(z, t, condition) - target).square().mean()
            opt.zero_grad(set_to_none=False)
            loss.backward()
            return loss

        losses.append(graph_updates(backward, opt, steps, lambda _: None))
    with torch.no_grad():
        n = 4 * len(x)
        condition = y[torch.randint(len(y), (n,), device=x.device, generator=stream)]
        z = torch.randn((n, 2), device=x.device, generator=stream)
        for k in range(DRAW_STEPS):
            clean = gen(z, z.new_full((n, 1), k / DRAW_STEPS), 2 * condition.float() - 1)
            z = z + (clean - z) / (DRAW_STEPS - k)
        if not torch.isfinite(z).all():
            raise FloatingPointError('Invalid synthetic X')
    return z, condition, losses


def classifier(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))


def objectives(models, x, y, weak, strong, valid, correct=None):
    """Independent gradients. Only the correction arm receives benchmark answers."""
    if len(models) != (3 if correct is not None else 2):
        raise ValueError('Incorrect number of classifiers')
    with torch.no_grad():
        probs = models[1](weak).softmax(-1)
        pseudo, mask = confidence_targets(probs, validate=False)
        mask = mask * valid
        log = torch.stack((probs.max(-1).values, pseudo.float(), mask), dim=-1)
    # No averaging across arms, shared optimizer moments, clipping or stateful layers.
    losses = [F.cross_entropy(m(x), y) for m in models]
    losses[1] = losses[1] + .25 * masked_pseudo_ce(models[1](strong), pseudo, mask)
    if correct is not None:
        losses[2] = losses[2] + .25 * masked_pseudo_ce(models[2](strong), correct, mask)
    return sum(losses), log


def fit_group(initial, x, y, aux, stream_seed, oracle=None):
    """Fit (full, generated, corrected) or (few, hidden) without any evaluation data."""
    models = nn.ModuleList([deepcopy(initial) for _ in range(2 + int(oracle is not None))]).to(x.device)
    opt = optimizer(models, .01)
    stream = rng(stream_seed, x.device)
    labeled = torch.randint(len(x), (STEPS, BATCH), generator=stream, device=x.device)
    draws = torch.randint(len(aux), (STEPS, BATCH), generator=stream, device=x.device)
    noise = torch.randn((STEPS, BATCH, 2), generator=stream, device=x.device)
    std = x.std(0).clamp_min(1e-6)
    valid = aux.abs().amax(1) <= 1
    logs = x.new_empty((STEPS, BATCH, 3))

    def backward(index):
        li = labeled[index].reshape(BATCH)
        ids = draws[index].reshape(BATCH)
        weak = aux[ids]
        strong = strong_view(weak, std, noise[index].reshape(BATCH, 2))
        loss, trace = objectives(models, x[li], y[li], weak, strong, valid[ids],
                                 oracle[ids] if oracle is not None else None)
        logs.index_copy_(0, torch.as_tensor(index, device=x.device).reshape(1), trace[None])
        opt.zero_grad(set_to_none=False)
        loss.backward()
        return loss

    graph_updates(backward, opt, STEPS, lambda _: None)
    if not torch.isfinite(logs).all():
        raise FloatingPointError('Non-finite confidence')
    # Store what the learner actually saw. No per-step weights.
    strong = aux[draws] + .02 * std * noise
    history = dict(labeled=labeled.short(), draws=draws.short(), confidence=logs[..., 0],
                   pseudo=logs[..., 1].byte(), accepted=logs[..., 2].bool(), strong=strong)
    return models.eval(), {k: v.cpu().numpy() for k, v in history.items()}


def run_case(case, x, y, split, dest):
    start = time.monotonic()
    seed = case_seed(case)
    train, test = split['train'], split['test']
    few, hidden = hide_labels(train, seed)
    tx = torch.as_tensor(x[train], device='cuda')
    ty = torch.as_tensor(y[train], device='cuda')
    samples, condition, losses = generate(tx, ty, seed + 1)
    pool = samples.cpu().numpy()
    oracle = labels_from_coordinates(case['task'], pool)
    generated_at = time.monotonic()
    initial = classifier(seed + 3)
    init_hash = fingerprint(nn.utils.parameters_to_vector(initial.parameters()).detach().numpy())
    ac, synthetic = fit_group(initial, tx, ty, samples, seed + 4, torch.as_tensor(oracle, device='cuda'))
    b, masked = fit_group(initial, torch.as_tensor(x[few], device='cuda'),
                          torch.as_tensor(y[few], device='cuda'),
                          torch.as_tensor(x[hidden], device='cuda'), seed + 5)
    with torch.no_grad():
        inputs = torch.as_tensor(x[test], device='cuda')
        logits = torch.stack([model(inputs) for model in [*ac, *b]]).cpu().numpy()
    if not np.isfinite(logits).all():
        raise FloatingPointError('Non-finite test logits')
    path = dest / (case['name'] + '.npz')
    arrays = dict(train=train, few=few, hidden=hidden, test=test, logits=logits,
                  arms=np.array(ARMS), pool=pool, condition=condition.cpu().numpy(), rule=oracle)
    arrays.update({'gen_' + k: v for k, v in synthetic.items()})
    arrays.update({'real_' + k: v for k, v in masked.items()})
    with path.open('xb') as file:
        np.savez_compressed(file, **arrays)
    return dict(case=case['name'], source=case['sha256'], sha256=sha(path), bytes=path.stat().st_size,
                seed=seed, init_sha256=init_hash, last_x_losses=losses,
                generation_s=generated_at - start, total_s=time.monotonic() - start)


def run(approved_root, name, inputs, job):
    """Called by the local resource supervisor after confirming a running lease."""
    import os
    if not job.startswith(f'pid:{os.getpid()}@'):
        raise RuntimeError('Worker identity mismatch')
    dest = output_path(approved_root, name)
    if len(inputs) != 36:
        raise ValueError('Run the full paired contract only')
    dest.mkdir(exist_ok=False)
    sources = [Path(__file__), ROOT / 'deprecated/semi_supervised_learning/ssl_labels.py',
               ROOT / 'docs/两列分类与半监督诊断 研究计划.md']
    sources.extend(Path(__file__).with_name(f + '.py') for f in
                   ('bootstrap_xy_cpu', 'ranking_xy_bootstrap_gpu', 'diagnose_xy_bootstrap_pools'))
    sources.extend(ROOT / 'studies/feature_ranking' / (f + '.py') for f in
                   ('admm_lr_flow_core', 'prepare_discrete_label_comparison'))
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    save_json(dest / 'protocol.json', dict(sources=hashes, cells_sha256=INDEX_SHA, job=job,
              arms=ARMS, comparisons=COMPARISONS, steps=STEPS, batch=BATCH, x_steps=X_STEPS,
              x_batch=256, sample_steps=DRAW_STEPS, pool_ratio=4, lr=.001, weight_decay=.01,
              x_weight_decay=.0001, tau=.95, view_std=.02, aux_weight=.25, torch=str(torch.__version__),
              numpy=np.__version__, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda))
    completed = []
    for case, x, y, split in inputs:
        if (dest / 'STOP').exists():
            raise RuntimeError('Stopped at Fold boundary')
        result = run_case(case, x, y, split, dest)
        completed.append(result)
        save_json(dest / (case['name'] + '.json'), result)
        print(f"{len(completed)}/36 {case['name']} {result['total_s']:.2f}s", flush=True)
    if any(sha(ROOT / p) != h for p, h in hashes.items()):
        raise RuntimeError('Source changed mid-run')
    save_json(dest / 'complete.json', dict(results=completed, peak_cuda_bytes=torch.cuda.max_memory_allocated()))
