"""Conditional clean-endpoint MLP and raw-gate ADMM from diaoenmao/c81c8278c.

The numerical recipe is the matched MLP arm of studies/feature_ranking.
The local fitter takes training rows only and also supports eager CPU execution.
"""
import math

import torch
from torch import nn


X_STEPS = 1500
WARMUP_STEPS = 3000
ADMM_STEPS = 6000
BATCH = 256
RHO = 0.03
PROX_INTERVAL = 32
PENALTIES = {"xor": 0.021935347467660904, "ring": 0.020435508340597153}


def spatial_basis(x):
    knots = x.new_tensor([-2.5, -1.5, -0.65, 0.0, 0.65, 1.5, 2.5])
    bumps = (-(x.unsqueeze(-1) - knots).square() / 0.65).exp()
    return torch.cat((bumps, x.unsqueeze(-1)), dim=-1)


def temporal_basis(t):
    return (-(t - t.new_tensor([0., 1/3, 2/3, 1.])).square() / 0.10).exp()


def basis32(spatial, t):
    return (spatial.unsqueeze(-1) * temporal_basis(t)[:, None, None, :]).flatten(-2)


class FourierEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("freqs", torch.exp(-math.log(10000.) * (torch.arange(8).float() / 8)))

    def forward(self, t):
        phase = t @ self.freqs.unsqueeze(0) * 2 * math.pi
        return torch.cat((phase.cos(), phase.sin()), dim=-1)


class ConditionalLabelEndpoint(nn.Module):
    def __init__(self, dimension, width=128):
        super().__init__()
        self.dimension = dimension
        self.gate = nn.Parameter(torch.ones(dimension))
        self.time = FourierEmbedding()
        self.endpoint = nn.Sequential(
            nn.Linear(dimension * 32 + 17, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1),
        )

    def column_norm(self):
        weights = self.endpoint[0].weight[:, :self.dimension * 32]
        return weights.reshape(-1, self.dimension, 32).norm(dim=(0, 2))

    def predict_from_basis(self, basis, y_t, t):
        noise_weight = 1 - t
        scale = (t.square() + noise_weight.square()).sqrt()
        condition = (basis * self.gate[:, None]).flatten(1)
        correction = self.endpoint(torch.cat((condition, self.time(t), y_t / scale), dim=1))
        return t * y_t / scale.square() + noise_weight * correction / scale

    def forward(self, x, y_t, t):
        return self.predict_from_basis(basis32(spatial_basis(x), t), y_t, t)


def cubic_scale(coefficient):
    """Largest positive root of tau**3 - tau - coefficient (upstream arithmetic)."""
    d = coefficient.double()
    discriminant = (d / 2).square() - 1 / 27
    a = (d / 2 + discriminant.clamp_min(0).sqrt()).pow(1 / 3)
    cardano = a + 1 / (3 * a.clamp_min(torch.finfo(a.dtype).tiny))
    trigonometric = (2 / (3 ** 0.5)) * torch.cos(torch.acos((3 * (3 ** 0.5) * d / 2).clamp(-1, 1)) / 3)
    return torch.where(discriminant >= 0, cardano, trigonometric).to(coefficient.dtype)


@torch.no_grad()
def update_ratio_admm(model, z, dual, penalty):
    center = model.gate + dual
    cutoff = (penalty / (model.column_norm() + 1e-8)).clamp(1e-8, 0.5) / RHO
    shrunk = center.sign() * (center.abs() - cutoff).clamp_min(0)
    coefficient = (penalty / RHO) * shrunk.abs().sum() / (shrunk.norm() + 1e-8).pow(3).clamp_min(1e-10)
    z.copy_(shrunk * cubic_scale(coefficient))
    dual.add_(model.gate - z)


def pretrain_x(model, x):
    model.gate.requires_grad_(False)
    y_head = model.endpoint[-1]
    y_input = model.endpoint[0].weight[:, -1].detach().clone()
    # The reference initializes the temporary X head on the training device.
    if x.is_cuda:
        torch.cuda.default_generators[x.device.index].manual_seed(30)
    else:
        torch.default_generator.manual_seed(30)
    model.endpoint[-1] = nn.Linear(y_head.in_features, x.shape[1], device=x.device)
    optimizer = torch.optim.AdamW(model.endpoint.parameters(), lr=.001, weight_decay=.0001, fused=x.is_cuda)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, X_STEPS, eta_min=.00003)
    rng = torch.Generator(device=x.device).manual_seed(71)
    variance = x.var(unbiased=False)
    for _ in range(X_STEPS):
        rows = torch.randint(len(x), (BATCH,), device=x.device, generator=rng)
        target = x[rows]
        t = torch.rand((len(target), 1), device=x.device, generator=rng)
        noise = torch.randn(target.shape, device=x.device, generator=rng)
        noisy = torch.lerp(noise, target, t)
        std = (variance * t.square() + (1 - t).square()).sqrt()
        skip = variance * t * noisy / std.square()
        mapped = basis32(spatial_basis(noisy), t).flatten(1)
        correction = model.endpoint(torch.cat((mapped, model.time(t), torch.zeros_like(t)), dim=1))
        loss = (skip + (1 - t) * correction / std - target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    if not torch.isfinite(loss.detach()):
        raise FloatingPointError("Non-finite X pretraining loss")
    with torch.no_grad():
        model.endpoint[0].weight[:, -1].copy_(y_input)
    model.endpoint[-1] = y_head
    model.gate.requires_grad_(True)


def fit_y_segment(model, spatial, y, optimizer, rng, steps, *, masks=None, penalty=None):
    # Interleave the CPU draws in the reference order before transfer to the device.
    rows, times, noises = [], [], []
    for _ in range(steps):
        rows.append(torch.randint(len(y), (BATCH,), generator=rng))
        times.append(torch.rand((BATCH, 1), generator=rng))
        noises.append(torch.randn((BATCH, 1), generator=rng))
    rows, times, noises = (torch.stack(values).to(y.device) for values in (rows, times, noises))
    clean = y[rows]
    noisy = torch.lerp(noises, clean, times)
    z = model.gate.detach().clone()
    dual = torch.zeros_like(z)
    for step in range(steps):
        t = times[step]
        basis = basis32(spatial.index_select(0, rows[step]), t)
        if masks is not None:
            basis = basis * masks[step, :, None]
        prediction = model.predict_from_basis(basis, noisy[step], t)
        loss = (prediction - clean[step]).square().mean()
        if penalty is not None:
            loss = loss + .5 * RHO * (model.gate - z + dual).square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        completed = step + 1
        if penalty is not None and (completed % PROX_INTERVAL == 0 or completed == steps):
            update_ratio_admm(model, z, dual, penalty)
    if not torch.isfinite(loss.detach()):
        raise FloatingPointError("Non-finite conditional Y loss")
    return z, dual
