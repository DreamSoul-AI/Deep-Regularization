"""Task-loss-only, per-example Taylor/Fisher scores for a shared input gate.

This module does not choose a regularizer, scaling map, training baseline or
feature support. Inputs are the already constructed raw/square feature channels.
For square inputs, the same deletion mask multiplies both channels of a feature.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def per_sample_t(model: nn.Module, x: torch.Tensor, y: torch.Tensor,
                 *, batch_size: int = 72) -> torch.Tensor:
    """Return t[n,j] = d loss_n / d mask_nj at mask=1, on CPU.

For a multiplicative shared gate, this equals gate_j*d loss_n/d gate_j.
Differentiating summed individual losses with respect to the *input rows*
retains separate sample derivatives; it is not a shared-parameter batch
gradient. There must be no operation coupling samples in the model forward.
Only the binary supervised loss enters this calculation. Parameter .grad
buffers and model/optimizer parameters are not changed.
"""
    if (x.ndim not in (2, 3) or not x.is_floating_point() or not len(x)
            or y.shape != (len(x),) or not torch.isfinite(x).all()
            or not torch.all((y == 0) | (y == 1))):
        raise ValueError("Expected finite raw/square inputs and binary labels")
    if x.ndim == 3 and x.shape[2] != 2:
        raise ValueError("Square input must have exactly two feature channels")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    # Explicitly reject a common source of sample coupling, even if eval mode
    # would normally use stored statistics. Other custom coupling is unsupported.
    if any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules()):
        raise ValueError("BatchNorm is outside this scoring contract")
    parameter = next(model.parameters())
    if x.dtype != parameter.dtype:
        raise ValueError("Input and model dtypes must match")
    modes = [(module, module.training) for module in model.modules()]
    rows = []
    model.eval()
    try:
        with torch.enable_grad():
            for start in range(0, len(x), batch_size):
                xb = x[start:start + batch_size].detach().to(parameter.device)
                xb = xb.clone().requires_grad_(True)
                yb = y[start:start + batch_size].to(device=parameter.device, dtype=xb.dtype)
                logits = model(xb).squeeze(-1)
                if logits.shape != yb.shape or not torch.isfinite(logits).all():
                    raise ValueError("Model must return one finite binary logit per sample")
                losses = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                gradient, = torch.autograd.grad(losses.sum(), xb, create_graph=False)
                t = xb * gradient
                if x.ndim == 3:
                    t = t.sum(dim=2)
                if not torch.isfinite(t).all():
                    raise FloatingPointError("Nonfinite task-loss score")
                rows.append(t.detach().cpu())
    finally:
        for module, training in modes:
            module.training = training
    return torch.cat(rows, dim=0)


def score_components(t: torch.Tensor) -> dict[str, torch.Tensor]:
    """Preserve signed first/full scores; square before averaging examples.

The absolute value is supplied only as an explicitly named candidate readout.
Training scaling and the final primary readout must be frozen separately.
"""
    if t.ndim != 2 or not t.numel() or not t.is_floating_point() or not torch.isfinite(t).all():
        raise ValueError("t must be a finite, nonempty [sample, feature] tensor")
    values = t.detach().to(device="cpu", dtype=torch.float64)
    first = -values.mean(dim=0)
    fisher = 0.5 * values.square().mean(dim=0)
    full = first + fisher
    return {"first_signed": first, "fisher": fisher, "full_signed": full,
            "first_abs_after_mean": first.abs(), "full_abs_after_mean": full.abs(),
            "first_mean_abs": values.abs().mean(dim=0),
            "full_mean_abs": (-values + 0.5 * values.square()).abs().mean(dim=0)}
