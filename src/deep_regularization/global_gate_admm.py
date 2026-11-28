"""Paired gate coordinates with a single global L1/L2 objective per fold."""

from dataclasses import asdict, dataclass
from math import sqrt

import numpy as np
import torch
from torch import nn

from .feature_scores import classification_loss
from .feature_selection import GatedMLP, RankingConfig


@dataclass(frozen=True)
class GateADMMConfig:
    epochs: int = 160
    warmup_epochs: int = 40
    batch_size: int = 64
    learning_rate: float = 0.005
    weight_decay: float = 0.001
    penalty: float = 0.1
    rho: float = 1.0


def normalize_fold(inputs):
    array = np.asarray(inputs, dtype=np.float64)
    mean, std = array.mean(0), array.std(0) + 1e-8
    return torch.as_tensor((array - mean) / std, dtype=torch.float32), mean, std


def global_ratio_step(center, strength):
    """Inexact signed ratio prox using one threshold and direction for all entries.

    For each unit direction d, the optimum radius is |center| dot d.
    Compare the unmodified direction, one-sparse direction, and thresholded
    directions by the actual coupled objective. R(0) is 1.
    """
    if strength == 0:
        return center.clone()
    magnitude = center.abs().double().flatten()
    norm = magnitude.norm()
    if norm == 0:
        return torch.zeros_like(center)
    # Remove the constant 0.5 * ||center||^2 when comparing candidates.
    best_radius = norm
    best_cost = strength * magnitude.sum() / norm - norm.square() * 0.5
    best = magnitude
    one_index = magnitude.argmax()
    one_radius = magnitude[one_index]
    one_cost = strength - 0.5 * one_radius.square()
    if one_cost < best_cost:
        best = torch.zeros_like(magnitude)
        best[one_index] = one_radius
        best_radius, best_cost = one_radius, one_cost
    base = strength / norm
    thresholds = [base * factor for factor in (0.5, 1.0, 2.0, 4.0)]
    for i in range(7):
        threshold = thresholds[i] if i < 4 else strength / best_radius
        direction = (magnitude - threshold).clamp_min(0)
        length = direction.norm()
        if length == 0:
            continue
        radius = magnitude.dot(direction) / length
        cost = strength * direction.sum() / length - 0.5 * radius.square()
        if cost < best_cost:
            best, best_cost, best_radius = direction * (radius / length), cost, radius
    return (best.view_as(center) * center.sign()).to(center.dtype)


class GateADMMModel(nn.Module):
    def __init__(self, features, classes, gate_rows):
        super().__init__()
        backbone = GatedMLP(features, classes, RankingConfig())
        self.layers = backbone.layers
        self.feature_dropout = backbone.feature_dropout
        self.gate = nn.Parameter(torch.ones(gate_rows, features))

    def forward(self, features, gate):
        if self.training and self.feature_dropout:
            keep = torch.rand_like(gate[0]) > self.feature_dropout
            gate = gate * keep / (1 - self.feature_dropout + 1e-8)
        return self.layers(features * gate)

    def column_norms(self):
        return self.layers[1].weight.norm(dim=0)


@torch.no_grad()
def local_deletion_losses(model, inputs, labels, feature_chunk=16):
    """Exact signed loss changes from zeroing one standardized input per row."""
    model.eval()
    gated = inputs * model.gate
    first = model.layers[1]
    preactivation = first(gated)
    tail = model.layers[2:]
    base = classification_loss(tail(preactivation), labels, reduction="none")
    deltas = torch.empty_like(gated)
    for start in range(0, gated.shape[1], feature_chunk):
        stop = min(start + feature_chunk, gated.shape[1])
        contribution = gated[:, start:stop].T[:, :, None] * first.weight[:, start:stop].T[:, None, :]
        updated = tail(preactivation[None] - contribution)
        target = labels.repeat(stop - start)
        loss = classification_loss(updated.reshape(-1, updated.shape[-1]), target, reduction="none")
        deltas[:, start:stop] = (loss.reshape(stop - start, len(labels)) - base).T
    return deltas


def fit_gate_admm(inputs, labels, sample_ids, *, mode, seed=0, config=None, warm_state=None, score_deletions=False):
    """Fit on training rows only, with fixed row identity and no hard pruning."""
    config = config or GateADMMConfig()
    if mode not in ("shared", "effective", "per_sample"):
        raise ValueError(f"Unknown gate coordinate: {mode}")
    if not 0 <= config.warmup_epochs < config.epochs or config.rho <= 0 or config.penalty < 0:
        raise ValueError("Invalid ADMM epochs or strengths")
    if len(inputs) != len(labels) or len(inputs) != len(sample_ids) or len(set(sample_ids)) != len(inputs):
        raise ValueError("Require a unique stable ID for every training row")
    x, mean, std = normalize_fold(inputs)
    y = torch.as_tensor(labels, dtype=torch.long)
    if not torch.isfinite(x).all() or len(torch.unique(y)) < 2:
        raise ValueError("Require finite inputs and at least two labels")
    n = len(x)
    per_sample = mode == "per_sample"
    gate_rows = n if per_sample else 1
    torch.manual_seed(seed)
    batches = torch.Generator().manual_seed(seed + 1)
    model = GateADMMModel(x.shape[1], len(torch.unique(y)), gate_rows)
    if warm_state is not None:
        if not torch.equal(torch.from_numpy(mean), warm_state["mean"]) or not torch.equal(torch.from_numpy(std), warm_state["std"]):
            raise ValueError("Warm-start checkpoint did not use this fold's standardization")
        original = warm_state["model"]
        model.layers.load_state_dict({k.removeprefix("layers."): v for k, v in original.items() if k.startswith("layers.")})
        with torch.no_grad():
            model.gate.copy_(original["gate"].expand_as(model.gate))
    optimizer = torch.optim.Adam([{"params": model.layers.parameters(), "weight_decay": config.weight_decay},
                                  {"params": [model.gate]}], lr=config.learning_rate)

    def coordinate(gate):
        return gate * model.column_norms() if mode == "effective" else gate

    strength = config.penalty * sqrt(gate_rows) / config.rho
    trace = []
    for epoch in range(config.epochs):
        admm = epoch >= config.warmup_epochs
        if epoch == config.warmup_epochs:
            z = coordinate(model.gate).detach().clone()
            dual = torch.zeros_like(z)
        running = 0.0
        for ids in torch.randperm(n, generator=batches).split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            gate = model.gate[ids] if per_sample else model.gate
            loss = classification_loss(model(x[ids], gate), y[ids])
            objective = loss
            if admm:
                target = (z[ids] - dual[ids]) if per_sample else (z - dual)
                residual = coordinate(gate) - target
                # Average the sampled rows to estimate the full augmented term / gate_rows.
                objective = loss + 0.5 * config.rho * residual.square().sum(1).mean()
            objective.backward()
            optimizer.step()
            running += loss.detach().item() * len(ids)
        if not np.isfinite(running):
            raise FloatingPointError(f"Non-finite gate fit at epoch {epoch}")
        if admm:
            with torch.no_grad():
                value = coordinate(model.gate)
                previous = z
                z = global_ratio_step(value + dual, strength)
                dual += value - z
                if not torch.isfinite(z).all() or not torch.isfinite(dual).all():
                    raise FloatingPointError(f"Non-finite gate consensus at epoch {epoch}")
                trace.append(dict(task_loss=running / n, primal=float((value - z).norm()) / sqrt(gate_rows),
                                  dual_residual=config.rho * float((z - previous).norm()) / sqrt(gate_rows),
                                  active_z=int(z.count_nonzero())))
    with torch.no_grad():
        magnitude = model.gate.abs().mean(0)
        scores = {"gate": magnitude, "effective": model.column_norms() * magnitude}
    state = dict(model=model.state_dict(), z=z, dual=dual, optimizer=optimizer.state_dict(),
                 train_ids=torch.as_tensor(sample_ids, dtype=torch.long), mean=torch.from_numpy(mean),
                 std=torch.from_numpy(std), trace=trace, config=asdict(config), mode=mode, seed=seed)
    if score_deletions:
        local = local_deletion_losses(model, x, y)
        if not torch.isfinite(local).all():
            raise FloatingPointError("Non-finite per-sample deletion losses")
        scores["deletion"] = local.abs().mean(0)
        state["local_deletion_losses"] = local
    return scores, state
