"""Local training-fold entry for the 32-channel conditional-Y feature selector."""
import math

import numpy as np
import torch

from . import conditional_flow as flow


def _tensor(values, device):
    if not isinstance(values, torch.Tensor):
        values = np.ascontiguousarray(np.asarray(values))
    return torch.as_tensor(values, device=device).detach()


def fit_current(inputs, targets, *, seed=0, task="xor", penalty=None, device=None):
    """Return CPU tensors including continuous per-column scores, raw gate, z and dual.

    Supply only fitting rows, in the desired column order and feature units.
    The reference synthetic inputs are already scaled to [-1, 1]. Targets may
    be binary 0/1 or -1/+1. Two-argument calls use the published XOR penalty.
    Select task="ring" for Ring, or supply a positive penalty for other data.
    """
    if penalty is None:
        if task not in flow.PENALTIES:
            raise ValueError("Specify a positive penalty for a task other than xor or ring")
        penalty = flow.PENALTIES[task]
    penalty = float(penalty)
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("penalty must be finite and positive")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("device must be CPU or CUDA")
    x = _tensor(inputs, device)
    y = _tensor(targets, device)
    if x.is_complex() or y.is_complex():
        raise ValueError("features and labels must be real")
    x = x.float()
    if x.ndim != 2 or min(x.shape) < 1 or not torch.isfinite(x).all():
        raise ValueError("inputs must be a non-empty finite rows-by-features matrix")
    if y.shape not in ((len(x),), (len(x), 1)):
        raise ValueError("targets must contain one binary label per input row")
    y = y.reshape(-1, 1)
    if ((y == 0) | (y == 1)).all():
        y = 2 * y.float() - 1
    elif ((y == -1) | (y == 1)).all():
        y = y.float()
    else:
        raise ValueError("targets must contain only 0/1 or -1/+1 labels")

    threads = torch.get_num_threads()
    # Limit CPU overhead on small tabular batches and leave caller settings intact.
    try:
        if not x.is_cuda:
            torch.set_num_threads(1)
        with torch.enable_grad(), torch.random.fork_rng(devices=[x.device.index] if x.is_cuda else []):
            torch.default_generator.manual_seed(seed)
            model = flow.ConditionalLabelEndpoint(x.shape[1]).to(x.device)
            flow.pretrain_x(model, x)
            lr = torch.tensor(.001, device=x.device) if x.is_cuda else .001
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.0001,
                                          fused=x.is_cuda, capturable=x.is_cuda)
            paths = torch.Generator().manual_seed(17)
            masks = torch.rand(flow.WARMUP_STEPS, x.shape[1], generator=torch.Generator().manual_seed(19))
            masks = (masks > .5).to(device=x.device, dtype=x.dtype).div_(.5 + 1e-8)
            spatial = flow.spatial_basis(x)
            flow.fit_y_segment(model, spatial, y, optimizer, paths, flow.WARMUP_STEPS, masks=masks)
            z, dual = flow.fit_y_segment(model, spatial, y, optimizer, paths, flow.ADMM_STEPS, penalty=penalty)
    finally:
        if not x.is_cuda:
            torch.set_num_threads(threads)

    with torch.no_grad():
        norms = model.column_norm()
        scores = norms * model.gate.abs()
        if not all(torch.isfinite(value).all() for value in (scores, z, dual)):
            raise FloatingPointError("Non-finite feature scores or ADMM state")
        return dict(method="conditional_y_flow_mlp32", scores=scores.cpu(), gate=model.gate.detach().cpu(),
                    column_norm=norms.cpu(), z=z.cpu(), dual=dual.cpu(), seed=seed,
                    model={name: value.cpu() for name, value in model.state_dict().items()},
                    config=dict(penalty=penalty, rho=flow.RHO, task=task, device=str(x.device),
                                x_steps=flow.X_STEPS, warmup_steps=flow.WARMUP_STEPS,
                                admm_steps=flow.ADMM_STEPS, prox_interval=flow.PROX_INTERVAL,
                                batch_size=flow.BATCH, warmup_feature_dropout=.5, y_lr=.001))
