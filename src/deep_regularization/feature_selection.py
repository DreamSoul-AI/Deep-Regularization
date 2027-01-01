"""Bounded port of the historical shared-gate, two-variable Ratio ADMM path.

Source: feature-selection@555ba11e8872bd6618cd721bd3b08f7128db9e6b,
src/admm_input_group_wrapper.py. Only the unbounded gate path is supported.
The retained shrink-plus-cubic update is a historical algorithm, not a claim of
an exact weighted L1/L2 proximal solution. New scores only change its scaling.
"""

from dataclasses import asdict, dataclass
from itertools import islice
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from .feature_scores import (
    classification_loss, gate_score_moments, importance_scaling, ranking_score, score_from_moments,
)

TAYLOR_MODES = ("taylor_first", "taylor_second", "taylor_fisher")
RANKING_MODES = ("column_norm", "gate_only", "gate_adaptive", "column_norm_gate", *TAYLOR_MODES,
                 *(f"column_norm_{mode}" for mode in TAYLOR_MODES))
SOFT_PENALTY_BOUNDS = (1e-8, 0.5)
INPUT_BASES = ("linear", "square", "cross")


@dataclass(frozen=True)
class RankingConfig:
    epochs: int = 120
    warmup_epochs: int = 40
    batch_size: int = 64
    learning_rate: float = 0.005
    weight_decay: float = 0.001
    penalty: float = 0.05
    rho: float = 50.0
    score_interval: int = 10
    score_samples: int = 128
    score_batch_size: int = 32
    hidden_size: int = 32
    dropout: float = 0.04308691548552568
    feature_dropout: float = 0.6
    protocol: str = "pilot"


class GatedMLP(nn.Module):
    """Historical Mish backbone with one signed gate per original feature."""

    def __init__(self, features, classes=2, config=None, *, basis="linear", square_mean=None,
                 residual_gain=None):
        super().__init__()
        config = config or RankingConfig()
        if basis not in INPUT_BASES:
            raise ValueError(f"Unknown input basis: {basis}")
        if residual_gain is not None and (not math.isfinite(residual_gain) or residual_gain < 0):
            raise ValueError("Residual gain must be finite and nonnegative")
        self.basis = basis
        self.residual_gain = residual_gain
        self.gate = nn.Parameter(torch.ones(features))
        self.feature_dropout = config.feature_dropout
        self.layers = nn.Sequential(
            nn.Dropout(config.dropout), nn.Linear(features, config.hidden_size), nn.Mish(),
            nn.Dropout(config.dropout), nn.Linear(config.hidden_size, config.hidden_size), nn.Mish(),
            nn.Linear(config.hidden_size, 1 if classes <= 2 else classes),
        )
        if basis == "square":
            if square_mean is None or square_mean.shape != (features,):
                raise ValueError("Square inputs require one training second moment per feature")
            self.register_buffer("square_mean", square_mean)
            self.square_weight = nn.Parameter(torch.zeros_like(self.layers[1].weight))

    def _forward_from_projection(self, hidden):
        tail = islice(self.layers, 2, None)
        if self.residual_gain is None:
            for layer in tail:
                hidden = layer(hidden)
            return hidden

        activation, dropout, linear, residual_activation, head = tail
        hidden = activation(hidden)
        residual = residual_activation(linear(dropout(hidden)))
        return head(hidden + self.residual_gain * residual)

    def forward(self, inputs):
        gate = self.gate
        if self.training and self.feature_dropout:
            mask = (torch.rand_like(gate) > self.feature_dropout).float()
            gate = gate * mask / (1.0 - self.feature_dropout + 1e-8)
        if self.basis == "linear":
            gated = inputs * gate
            if self.residual_gain is None:
                return self.layers(gated)
            return self._forward_from_projection(self.layers[1](self.layers[0](gated)))

        # Share both input masks with every term that uses the original column.
        gate = self.layers[0](gate.expand_as(inputs))
        gated = inputs * gate
        layer = self.layers[1]
        linear = F.linear(gated, layer.weight)
        if self.basis == "square":
            polynomial = F.linear((inputs.square() - self.square_mean) * gate, self.square_weight)
        else:
            # Expand the square of each hidden unit's linear input without the diagonal.
            polynomial = 0.5 * (linear.square() - F.linear(gated.square(), layer.weight.square()))
        return self._forward_from_projection(linear + layer.bias + polynomial)


class GatedVAE(GatedMLP):
    """A shared input gate feeds a variational encoder and Gaussian decoder."""

    def __init__(self, features, latent_dim, config):
        super().__init__(features, config=config)
        self.layers[-1] = nn.Linear(config.hidden_size, 2 * latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, config.hidden_size), nn.Mish(),
                                     nn.Linear(config.hidden_size, features))

    def forward(self, inputs):
        location, log_variance = super().forward(inputs).chunk(2, dim=-1)
        return location, log_variance.clamp(-12.0, 8.0)

    def elbo_terms(self, inputs):
        location, log_variance = self(inputs)
        latent = location + torch.randn_like(location) * (0.5 * log_variance).exp()
        squared_error = (inputs - self.decoder(latent)).square()
        nll = 0.5 * (squared_error + math.log(2 * math.pi)).sum(dim=-1)
        kl = 0.5 * (location.square() + log_variance.exp() - 1 - log_variance).sum(dim=-1)
        return nll, kl


def cubic_scale(coefficient):
    """Largest positive root of tau**3 - tau - D = 0 for nonnegative D."""
    d = coefficient.double()
    discriminant = (d / 2).square() - 1 / 27
    # Rationalizing the second Cardano term avoids cancellation at large D.
    a = (d / 2 + discriminant.clamp_min(0).sqrt()).pow(1 / 3)
    cardano = a + 1 / (3 * a.clamp_min(torch.finfo(a.dtype).tiny))
    trigonometric = 2 / (3 ** 0.5) * torch.cos(
        torch.acos((3 * (3 ** 0.5) * d / 2).clamp(-1, 1)) / 3
    )
    return torch.where(discriminant >= 0, cardano, trigonometric).to(coefficient.dtype)


def legacy_cubic_scale(coefficient):
    """Original float32 Cardano arithmetic, retained only for source reproduction."""
    d = coefficient.reshape(1)
    discriminant = (d / 2.0) ** 2 - 1.0 / 27.0
    if discriminant.item() >= 0:
        root = discriminant.sqrt()
        a, b = d / 2.0 + root, d / 2.0 - root
        return a.sign() * a.abs() ** (1 / 3) + b.sign() * b.abs() ** (1 / 3)
    sqrt3 = torch.sqrt(torch.tensor(3.0, device=d.device))
    return 2.0 * torch.cos(torch.acos((3.0 * sqrt3 * d / 2.0).clamp(-1, 1)) / 3.0) / sqrt3


def _ranking_optimizer(model, config, square_decay_multiplier):
    parameters = model.parameters()
    if square_decay_multiplier != 1.0:
        square_weight = model.square_weight
        parameters = [
            {"params": [parameter for parameter in parameters if parameter is not square_weight]},
            {"params": [square_weight], "weight_decay": config.weight_decay * square_decay_multiplier},
        ]
    return torch.optim.Adam(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)


def fit_ranking(inputs, targets, *, mode, seed, config=None, soft_threshold=True,
                prox_input="default", threshold_rule="adaptive", calibration_only=False, basis="linear",
                residual_gain=None, square_decay_multiplier=1.0, warmup_feature_dropout=None,
                penalty_ramp_epochs=0, generative_latent_dim=None):
    """Fit only on supplied training rows; never consume support truth or test labels.

    No validation-based checkpoint selection, hard pruning, or downstream refit.
    The calibration subset is fixed by evenly spaced training-row indices.
    With calibration_only, return the warm-up ranking and first proximal inputs.
    With generative_latent_dim, fit a row density model and accept only unlabeled inputs.
    """
    config = config or RankingConfig()
    generative = generative_latent_dim is not None
    if generative and (type(generative_latent_dim) is not int or generative_latent_dim < 1 or targets is not None):
        raise ValueError("A generative fit requires a positive latent dimension and no labels")
    if generative and (mode, prox_input, threshold_rule, soft_threshold, basis, residual_gain) != (
        "column_norm", "default", "adaptive", True, "linear", None
    ):
        raise ValueError("The generative fit uses the original column-norm training on raw columns")
    if not math.isfinite(square_decay_multiplier) or square_decay_multiplier < 0:
        raise ValueError("Square weight decay multiplier must be finite and nonnegative")
    if square_decay_multiplier != 1.0 and basis != "square":
        raise ValueError("Square weight decay requires the square basis")
    if config.protocol not in ("pilot", "legacy"):
        raise ValueError("Unknown training protocol")
    if mode not in RANKING_MODES:
        raise ValueError(f"Unknown score mode: {mode}")
    if prox_input not in ("default", "score", "weighted_consensus"):
        raise ValueError(f"Unknown proximal input: {prox_input}")
    if prox_input != "default" and not soft_threshold:
        raise ValueError("Left-input ablations require the original soft threshold")
    if threshold_rule not in ("adaptive", "uniform"):
        raise ValueError(f"Unknown soft threshold rule: {threshold_rule}")
    if threshold_rule == "uniform" and (prox_input != "score" or not mode.startswith("column_norm_")):
        raise ValueError("Uniform training threshold ablation requires Aq as the left input")
    if (calibration_only or basis != "linear") and (mode, prox_input, threshold_rule, soft_threshold) != (
        "column_norm", "default", "adaptive", True
    ):
        raise ValueError("Penalty calibration and polynomial inputs require the original column-norm training")
    taylor_mode = mode.removeprefix("column_norm_")
    if not (0 <= config.warmup_epochs < config.epochs) or config.score_interval < 1:
        raise ValueError("Require 0 <= warmup < epochs and positive score interval")
    if warmup_feature_dropout is not None and (
        not 0 <= warmup_feature_dropout < 1 or not config.warmup_epochs
    ):
        raise ValueError("Warm-up feature dropout requires warm-up epochs and a rate in [0, 1)")
    if not isinstance(penalty_ramp_epochs, int) or not 0 <= penalty_ramp_epochs <= config.epochs - config.warmup_epochs:
        raise ValueError("The penalty ramp must fit within the ADMM stage")
    if config.score_samples < 1 or config.batch_size < 1 or config.rho <= 0:
        raise ValueError("Invalid calibration, batch size, or rho")
    if inputs.ndim != 2 or not len(inputs) or not inputs.shape[1]:
        raise ValueError("Expected a nonempty [samples, features] input")
    if not generative and (targets is None or targets.ndim != 1 or len(inputs) != len(targets)):
        raise ValueError("Expected aligned [samples, features] inputs and [samples] labels")
    if not torch.isfinite(inputs).all() or (not generative and not torch.isfinite(targets).all()):
        raise ValueError("Non-finite training data")
    if not generative:
        labels = torch.unique(targets).long()
        if not torch.equal(labels, torch.arange(len(labels), device=labels.device)):
            raise ValueError("Classification labels must be contiguous starting at zero")
    torch.manual_seed(seed)
    if config.protocol == "legacy":
        if inputs.device.type != "cpu":
            raise ValueError("The legacy reproduction protocol is CPU-only")
        # The historical scaler runs NumPy float64 arithmetic before float32 loading.
        array = inputs.detach().numpy()
        mean_array, std_array = array.mean(0), array.std(0) + 1e-8
        mean, std = torch.from_numpy(mean_array), torch.from_numpy(std_array)
        x = torch.as_tensor((array - mean_array) / std_array, dtype=torch.float32)
    else:
        mean = inputs.mean(0)
        std = inputs.std(0, correction=0) + 1e-8
        x = (inputs - mean) / std
    square_mean = x.square().mean(dim=0) if basis == "square" else None
    if generative:
        model = GatedVAE(x.shape[1], generative_latent_dim, config).to(x.device)
    else:
        model = GatedMLP(x.shape[1], len(labels), config, basis=basis, square_mean=square_mean,
                         residual_gain=residual_gain).to(x.device)
    if warmup_feature_dropout is not None:
        model.feature_dropout = warmup_feature_dropout
    calibration_ids = torch.linspace(
        0, len(x) - 1, min(config.score_samples, len(x)), device=x.device
    ).long()
    if not generative:
        calibration_x, calibration_y = x[calibration_ids], targets[calibration_ids]
    generator = torch.Generator().manual_seed(seed + 1)
    legacy_loader = DataLoader(TensorDataset(torch.arange(len(x))), batch_size=config.batch_size,
                               shuffle=True, num_workers=0) if config.protocol == "legacy" else None
    optimizer = _ranking_optimizer(model, config, square_decay_multiplier)
    z = model.gate.detach().clone()
    dual = torch.zeros_like(z)
    rho = config.rho
    trace = []
    scale = torch.ones_like(z)
    left_score = None
    for epoch in range(config.epochs):
        admm_epoch = epoch - config.warmup_epochs
        if admm_epoch == 0:
            model.feature_dropout = config.feature_dropout
            if calibration_only or warmup_feature_dropout is not None:
                dense_score = ranking_score(model.state_dict(), "column_norm_gate", basis=basis)
            # Preserve the historical warmup/ADMM optimizer reset.
            optimizer = _ranking_optimizer(model, config, square_decay_multiplier)
            z = model.gate.detach().clone()
        if admm_epoch >= 0 and soft_threshold:
            if prox_input != "default":
                column_norm = model.layers[1].weight.detach().norm(dim=0)
                scale = column_norm + 1e-8
                if prox_input == "score" and taylor_mode in TAYLOR_MODES and admm_epoch % config.score_interval == 0:
                    first, second = gate_score_moments(model, calibration_x, calibration_y,
                                                       config.score_batch_size)
                    left_score = score_from_moments(first, second, taylor_mode).abs()
            elif mode == "column_norm":
                scale = ranking_score(model.state_dict(), "column_norm", basis=basis)
            elif mode == "gate_adaptive":
                scale = importance_scaling(model.gate)
            elif mode == "column_norm_gate":
                column_norm = model.layers[1].weight.detach().norm(dim=0)
                scale = importance_scaling(column_norm * model.gate.detach())
            elif taylor_mode in TAYLOR_MODES and admm_epoch % config.score_interval == 0:
                first, second = gate_score_moments(model, calibration_x, calibration_y,
                                                   config.score_batch_size)
                signed_score = score_from_moments(first, second, taylor_mode)
                if mode.startswith("column_norm_"):
                    signed_score = model.layers[1].weight.detach().norm(dim=0) * signed_score
                scale = importance_scaling(signed_score)
        model.train()
        if legacy_loader is not None:
            batches = (batch[0] for batch in legacy_loader)
        else:
            batches = torch.randperm(len(x), generator=generator).to(x.device).split(config.batch_size)
        task_sum = 0.0
        for ids in batches:
            optimizer.zero_grad(set_to_none=True)
            batch = x[ids]
            if generative:
                nll, kl = model.elbo_terms(batch)
                task_loss = (nll + kl).mean() / x.shape[1]
            else:
                task_loss = classification_loss(model(batch), targets[ids])
            total = task_loss
            if admm_epoch >= 0:
                total = total + 0.5 * rho * (model.gate - z + dual).square().sum()
            if not torch.isfinite(total):
                raise FloatingPointError(f"Non-finite objective at epoch {epoch}")
            total.backward()
            optimizer.step()
            task_sum += task_loss.detach().item() * len(ids)
        primal = dual_residual = 0.0
        ramp_stats = {}
        if admm_epoch >= 0:
            with torch.no_grad():
                old_z = z.clone()
                v = model.gate + dual
                if calibration_only:
                    return {"ranking": dense_score}, {"v": v, "scale": scale, "rho": rho}
                if prox_input == "weighted_consensus":
                    v = column_norm * v
                elif prox_input == "score":
                    v = left_score if taylor_mode in TAYLOR_MODES else model.gate.abs()
                    if mode.startswith("column_norm_"):
                        v = column_norm * v
                if prox_input != "default" and not torch.isfinite(v).all():
                    raise FloatingPointError(f"Non-finite proximal input at epoch {epoch}")
                penalty = config.penalty
                if penalty_ramp_epochs and admm_epoch + 1 < penalty_ramp_epochs:
                    penalty *= (admm_epoch + 1) / penalty_ramp_epochs
                if soft_threshold:
                    threshold_scale = scale if threshold_rule == "adaptive" else scale.new_tensor(1.)
                    threshold_units = penalty / threshold_scale
                    thresholds = threshold_units.clamp(*SOFT_PENALTY_BOUNDS) / rho
                    z = v.sign() * (v.abs() - thresholds).clamp_min(0)
                    if penalty_ramp_epochs:
                        ramp_stats["threshold_capped_fraction"] = (threshold_units >= SOFT_PENALTY_BOUNDS[1]).float().mean().item()
                else:
                    z = v
                l2 = z.norm() + 1e-8
                l1 = torch.norm(z, p=1)
                if l1 > 1e-8:
                    coefficient = (penalty / rho) * l1 / l2.pow(3).clamp_min(1e-10)
                    solver = legacy_cubic_scale if config.protocol == "legacy" else cubic_scale
                    z = solver(coefficient) * z
                if penalty_ramp_epochs:
                    ramp_stats.update(penalty=penalty, active_z=int(z.count_nonzero()))
                if config.protocol == "legacy":
                    # Match the original left-associated float32 arithmetic exactly.
                    dual = dual + model.gate - z
                else:
                    dual += model.gate - z
                primal = (model.gate - z).norm().item()
                dual_residual = rho * (z - old_z).norm().item()
                if admm_epoch > 0 and admm_epoch % 5 == 0:
                    old_rho = rho
                    if max(primal, 1e-12) > 10 * max(dual_residual, 1e-12):
                        rho = min(rho * 2, 1e4)
                    elif max(dual_residual, 1e-12) > 10 * max(primal, 1e-12):
                        floor = 5.0 if x.shape[1] < 64 else (20.0 if x.shape[1] < 256 else 50.0)
                        rho = max(rho / 2, floor)
                    dual *= old_rho / rho
        trace.append(dict(epoch=epoch, task_loss=task_sum / len(x), primal=primal,
                          dual=dual_residual, rho=rho, **ramp_stats))
    model.eval()
    scores = {"gate": model.gate.detach().abs()}
    state = dict(model=model.state_dict(), z=z.detach(), dual=dual.detach(), rho=rho,
                 optimizer=optimizer.state_dict(), mean=mean, std=std,
                 calibration_ids=calibration_ids,
                 config=asdict(config), mode=mode, seed=seed, trace=trace, prox_input=prox_input,
                 threshold_rule=threshold_rule)
    if generative:
        scores["ranking"] = ranking_score(state["model"], "column_norm_gate")
        state["generative_latent_dim"] = generative_latent_dim
    else:
        first, second = gate_score_moments(model, calibration_x, calibration_y, config.score_batch_size)
        scores.update(ranking=ranking_score(state["model"], mode, first, second, basis=basis),
                      taylor_first=score_from_moments(first, second, "taylor_first").abs(),
                      taylor_fisher=score_from_moments(first, second, "taylor_fisher").abs())
        state.update(first_moment=first, second_moment=second)
    if basis != "linear":
        state["basis"] = basis
    if residual_gain is not None:
        state["residual_gain"] = residual_gain
    if square_decay_multiplier != 1.0:
        state["square_decay_multiplier"] = square_decay_multiplier
    if warmup_feature_dropout is not None:
        state.update(warmup_feature_dropout=warmup_feature_dropout, warmup_score=dense_score)
    if penalty_ramp_epochs:
        state["penalty_ramp_epochs"] = penalty_ramp_epochs
    return scores, state
