"""Conditional Flow feature selection with equal-distance targets and one gate per column."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Reuse the same bases, endpoint parameterization and proximal update as the binary model.
SOURCE = (Path(__file__).resolve().parents[2] / 'docs/ours-vs-lasso/flow-dimension-dag'
          / 'source/numerical/conditional_flow.py')
_spec = importlib.util.spec_from_file_location('binary_flow_reference', SOURCE)
flow = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(flow)


def simplex(classes):
    """Scaled Helmert contrasts. The Gram matrix is K I - 11', including [-1,1] for K=2."""
    if classes < 2:
        raise ValueError('At least two training classes are required')
    j = torch.arange(1, classes, dtype=torch.float64)
    i = torch.arange(classes)[:, None]
    codes = torch.where(i < j, -1., torch.where(i == j, j, 0.))
    return (codes * torch.sqrt(classes / (j * (j + 1)))).float()


class VectorEndpoint(flow.ConditionalLabelEndpoint):
    def __init__(self, dimension, outputs, width=128):
        nn.Module.__init__(self)
        self.dimension = dimension
        self.gate = nn.Parameter(torch.ones(dimension))
        self.time = flow.FourierEmbedding()
        self.endpoint = nn.Sequential(
            nn.Linear(dimension * 32 + 16 + outputs, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, outputs),
        )


def pretrain(model, x, batch, steps):
    model.gate.requires_grad_(False)
    head = model.endpoint[-1]
    cols = head.out_features
    label_input = model.endpoint[0].weight[:, -cols:].detach().clone()
    if x.is_cuda:
        torch.cuda.default_generators[x.device.index].manual_seed(30)
    else:
        torch.default_generator.manual_seed(30)
    model.endpoint[-1] = nn.Linear(head.in_features, x.shape[1], device=x.device)
    opt = torch.optim.AdamW(model.endpoint.parameters(), lr=.001, weight_decay=.0001, fused=x.is_cuda)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=.00003)
    rng = torch.Generator(device=x.device).manual_seed(71)
    variance = x.var(unbiased=False)
    empty = x.new_zeros((batch, cols))
    for _ in range(steps):
        rows = torch.randint(len(x), (batch,), device=x.device, generator=rng)
        target = x[rows]
        t = torch.rand((batch, 1), device=x.device, generator=rng)
        noise = torch.randn(target.shape, device=x.device, generator=rng)
        noisy = torch.lerp(noise, target, t)
        std = (variance * t.square() + (1 - t).square()).sqrt()
        skip = variance * t * noisy / std.square()
        basis = flow.basis32(flow.spatial_basis(noisy), t).flatten(1)
        correction = model.endpoint(torch.cat((basis, model.time(t), empty), dim=1))
        loss = (skip + (1 - t) * correction / std - target).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite X loss')
    with torch.no_grad():
        model.endpoint[0].weight[:, -cols:].copy_(label_input)
    model.endpoint[-1] = head
    model.gate.requires_grad_(True)
    return float(loss.detach())


def segment(model, spatial, y, opt, rng, steps, batch, masks=None, penalty=None, graph=False,
            *, objective=None, observe=None, observe_every=250):
    # Bound the noise cache for ALOI (1,000 classes). Keep CPU draws in the original order.
    z, dual = model.gate.detach().clone(), torch.zeros_like(model.gate)
    capture = torch.cuda.CUDAGraph() if graph else None
    if graph:
        row_buf = torch.empty(batch, device=y.device, dtype=torch.long)
        t_buf = y.new_empty(batch, 1)
        clean_buf, noisy_buf = (y.new_empty(batch, y.shape[1]) for _ in range(2))
        mask_buf = None if masks is None else torch.empty_like(masks[0])
        knots = y.new_tensor([0., 1/3, 2/3, 1.])

    def update(rows, t, noisy, clean, mask):
        space = spatial.index_select(0, rows)
        if graph:
            # The reference builds this constant on the host, which is illegal during capture.
            time = (-(t - knots).square() / 0.10).exp()
            basis = (space.unsqueeze(-1) * time[:, None, None, :]).flatten(-2)
        else:
            basis = flow.basis32(space, t)
        if mask is not None:
            basis = basis * mask[:, None]
        if objective is None:
            pred = model.predict_from_basis(basis, noisy, t)
            loss = (pred - clean).square().mean()
        else:
            loss = objective(model, basis, t, clean)
        if penalty is not None:
            loss = loss + .5 * flow.RHO * (model.gate - z + dual).square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return loss

    for start in range(0, steps, 128):
        rows, times, noises = [], [], []
        count = min(128, steps - start)
        for _ in range(count):
            rows.append(torch.randint(len(y), (batch,), generator=rng))
            times.append(torch.rand((batch, 1), generator=rng))
            noises.append(torch.randn((batch, y.shape[1]), generator=rng))
        rows, times, noises = (torch.stack(v).to(y.device) for v in (rows, times, noises))
        clean = y[rows]
        noisy = torch.lerp(noises, clean, times)
        for j in range(count):
            step = start + j
            mask = masks[step] if masks is not None else None
            if not graph or step < 3:
                loss = update(rows[j], times[j], noisy[j], clean[j], mask)
            else:
                row_buf.copy_(rows[j])
                t_buf.copy_(times[j])
                noisy_buf.copy_(noisy[j])
                clean_buf.copy_(clean[j])
                if mask is not None:
                    mask_buf.copy_(mask)
                if step == 3:
                    with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
                        loss = update(row_buf, t_buf, noisy_buf, clean_buf, mask_buf)
                capture.replay()
            if penalty is not None and ((step + 1) % flow.PROX_INTERVAL == 0 or step + 1 == steps):
                flow.update_ratio_admm(model, z, dual, penalty)
            if observe is not None and ((step + 1) % observe_every == 0 or step + 1 == steps):
                observe(step + 1)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite Y loss')
    return z, dual, float(loss.detach())


def fit_multiclass(inputs, targets, *, seed=0, penalty=flow.PENALTIES['xor'], device=None,
                   batch=256, steps=(1500, 3000, 6000), graph=False):
    """Use training rows only. Targets are one integer class id per row."""
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if not math.isfinite(penalty) or penalty <= 0 or batch < 1 or len(steps) != 3 or min(steps) < 1:
        raise ValueError('Invalid training settings')
    if graph and device.type=='cuda':
        previous = torch.cuda.current_stream(device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(previous)
        with torch.cuda.stream(stream):
            return _fit(inputs, targets, seed, penalty, device, batch, steps, graph)
    return _fit(inputs, targets, seed, penalty, device, batch, steps, graph)


def _fit(inputs, targets, seed, penalty, device, batch, steps, graph):
    x = torch.as_tensor(inputs, device=device).detach()
    if graph and not x.is_cuda:
        raise ValueError('CUDA graph replay requires a CUDA device')
    y = torch.as_tensor(targets, device=device).detach()
    if x.ndim != 2 or not min(x.shape) or x.is_complex() or not torch.isfinite(x).all():
        raise ValueError('Expected a finite feature matrix')
    if y.shape not in ((len(x),), (len(x), 1)) or y.is_complex() or not torch.isfinite(y).all():
        raise ValueError('Expected one finite class id per row')
    if y.is_floating_point() and not torch.equal(y, y.round()):
        raise ValueError('Expected integer class ids')
    x = x.float()
    classes, inverse = torch.unique(y.flatten(), sorted=True, return_inverse=True)
    encoded = simplex(len(classes)).to(x.device)[inverse]
    with torch.enable_grad(), torch.random.fork_rng(devices=[x.device.index] if x.is_cuda else []):
        torch.default_generator.manual_seed(seed)
        model = VectorEndpoint(x.shape[1], encoded.shape[1]).to(x.device)
        x_loss = pretrain(model, x, batch, steps[0])
        lr = torch.tensor(.001, device=x.device) if x.is_cuda else .001
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0001,
                                fused=x.is_cuda, capturable=x.is_cuda)
        rng = torch.Generator().manual_seed(17)
        masks = torch.rand(steps[1], x.shape[1], generator=torch.Generator().manual_seed(19))
        masks = (masks > .5).to(device=x.device, dtype=x.dtype).div_(.5 + 1e-8)
        if x.numel() > 48_000_000:
            spatial = x.new_empty((*x.shape, 8))
            for start in range(0, len(x), 8192):
                spatial[start:start+8192] = flow.spatial_basis(x[start:start+8192])
        else:
            spatial = flow.spatial_basis(x)
        _, _, warm_loss = segment(model, spatial, encoded, opt, rng, steps[1], batch, masks=masks, graph=graph)
        z, dual, end_loss = segment(model, spatial, encoded, opt, rng, steps[2], batch, penalty=penalty, graph=graph)
    with torch.no_grad():
        norms = model.column_norm()
        scores = norms * model.gate.abs()
        tensors = dict(scores=scores, gate=model.gate, column_norm=norms, z=z, dual=dual)
        if any(v.shape != (x.shape[1],) or not torch.isfinite(v).all() for v in tensors.values()):
            raise FloatingPointError('Invalid feature scores or ADMM state')
        return dict(**{k:v.detach().cpu() for k,v in tensors.items()},
                    config=dict(seed=seed, penalty=penalty, classes=classes.tolist(), encoding='simplex',
                                batch=batch, steps=list(steps), rho=flow.RHO, prox_interval=flow.PROX_INTERVAL,
                                final_losses=[x_loss, warm_loss, end_loss], torch=str(torch.__version__)))
