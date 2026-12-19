"""LassoNet architecture with separate sparsity and hierarchy ADMM copies."""

from dataclasses import asdict, dataclass
import hashlib

import torch
import numpy as np
from torch.nn import functional as F

from .effective_gate import load_retained_prox
from .global_gate_admm import normalize_fold


@dataclass(frozen=True)
class HierarchyADMMConfig:
    epochs: int = 160
    warmup_epochs: int = 40
    batch_size: int = 64
    hidden_size: int = 32
    learning_rate: float = 0.005
    hierarchy: float = 10.0
    rho: float = 1.0
    anchor_quantile: float = 0.25
    anchor_multiplier: float = 1.0


def project_hierarchy(skip, first, hierarchy):
    """Euclidean projection onto ||first_j||_inf <= M ||skip_j||_2."""
    skip_norm = skip.norm(dim=0)
    sorted_first = first.abs().sort(dim=0, descending=True).values
    prefix = torch.cat((torch.zeros_like(skip_norm)[None], sorted_first.cumsum(0)))
    counts = torch.arange(len(prefix), device=skip.device, dtype=skip.dtype)[:, None]
    # On each possible active prefix solve the scalar quadratic in skip radius.
    # The objective derivative is the minimum of these affine derivatives.
    radius = ((skip_norm + hierarchy * prefix) / (1 + counts * hierarchy**2)).amax(0)
    direction = skip / torch.where(skip_norm > 0, skip_norm, torch.ones_like(skip_norm))
    axis = torch.zeros_like(skip)
    axis[0] = 1
    direction = torch.where(skip_norm > 0, direction, axis)
    projected_skip = direction * radius
    cap = hierarchy * projected_skip.norm(dim=0)
    return projected_skip, first.sign() * first.abs().minimum(cap)


def hierarchy_violation(skip, first, hierarchy):
    return (first.abs().amax(0) - hierarchy * skip.norm(dim=0)).clamp_min(0).amax()


def group_l1_step(center, strength):
    norms = center.norm(dim=0)
    unshrunk = torch.where(norms > 0, norms, torch.ones_like(norms))
    return center * ((norms - strength).clamp_min(0) / unshrunk)


def group_ratio_step(center, strength, ratio_prox):
    # Conditional on the column norms, the closest directions to the center are its own.
    norms = center.norm(dim=0)
    radii, certificate = ratio_prox(norms, strength)
    safe_norms = torch.where(norms > 0, norms, torch.ones_like(norms))
    return center * (radii / safe_norms), certificate


def fit_hierarchy_admm(inputs, labels, train_ids, *, mode, seed=0, config=None):
    """Use the native LassoNet model with a different optimizer for the objective."""
    from lassonet.model import LassoNet

    config = config or HierarchyADMMConfig()
    if mode not in ("l1", "pqi"):
        raise ValueError(f"Unknown penalty: {mode}")
    if not 0 < config.warmup_epochs < config.epochs or not 0 <= config.anchor_quantile <= 1:
        raise ValueError("Invalid hierarchy fit schedule or penalty anchor")
    if config.rho <= 0 or config.hierarchy <= 0 or not np.isfinite(config.anchor_multiplier) or config.anchor_multiplier <= 0:
        raise ValueError("Hierarchy, rho and the anchor multiplier must be positive")
    if len(inputs) != len(labels) or len(inputs) != len(train_ids) or len(set(train_ids)) != len(inputs):
        raise ValueError("Require one ID and label per training row")
    x, mean, std = normalize_fold(inputs)
    y = torch.as_tensor(labels, dtype=torch.long)
    classes = torch.unique(y)
    if len(classes) < 2 or not torch.equal(classes, torch.arange(len(classes))) or not torch.isfinite(x).all():
        raise ValueError("Require finite inputs and contiguous class labels")
    torch.manual_seed(seed)
    batches = torch.Generator().manual_seed(seed + 1)
    model = LassoNet(x.shape[1], config.hidden_size, config.hidden_size, len(classes), dropout=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    b, w = model.skip.weight, model.layers[0].weight
    ratio_prox = load_retained_prox()[0] if mode == "pqi" else None
    trace = []
    for epoch in range(config.epochs):
        admm = epoch >= config.warmup_epochs
        if epoch == config.warmup_epochs:
            with torch.no_grad():
                p, t = project_hierarchy(b, w, config.hierarchy)
                b.copy_(p)
                w.copy_(t)
                z = b.detach().clone()
                u, v, d = torch.zeros_like(z), torch.zeros_like(p), torch.zeros_like(t)
                dense_norms = z.norm(dim=0)
                local_threshold = float(torch.quantile(dense_norms, config.anchor_quantile))
                anchor_norm = float(dense_norms.norm())
                warm_sha256 = hashlib.sha256(b.numpy().tobytes() + w.numpy().tobytes()).hexdigest()
                reference = local_threshold * anchor_norm if mode == "pqi" else local_threshold
                threshold = config.anchor_multiplier * reference
            optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        running = 0.0
        for ids in torch.randperm(len(x), generator=batches).split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[ids]), y[ids])
            objective = loss
            if admm:
                objective = loss + 0.5 * config.rho * (
                    (b - z + u).square().sum() + (b - p + v).square().sum() + (w - t + d).square().sum())
            objective.backward()
            optimizer.step()
            running += loss.detach().item() * len(ids)
        if not np.isfinite(running):
            raise FloatingPointError(f"Non-finite LassoNet fit at epoch {epoch}")
        with torch.no_grad():
            if not admm:
                # Share a hierarchy-feasible dense initialization across both penalties.
                dense_b, dense_w = project_hierarchy(b, w, config.hierarchy)
                b.copy_(dense_b)
                w.copy_(dense_w)
                continue
            previous_z, previous_p, previous_t = z, p, t
            certificate = None
            if mode == "l1":
                z = group_l1_step(b + u, threshold)
            else:
                z, certificate = group_ratio_step(b + u, threshold, ratio_prox)
            p, t = project_hierarchy(b + v, w + d, config.hierarchy)
            u += b - z
            v += b - p
            d += w - t
            primal = ((b - z).square().sum() + (b - p).square().sum() + (w - t).square().sum()).sqrt()
            dual_residual = config.rho * ((z - previous_z + p - previous_p).square().sum()
                                          + (t - previous_t).square().sum()).sqrt()
            actual = hierarchy_violation(b, w, config.hierarchy)
            projected = hierarchy_violation(p, t, config.hierarchy)
            trace.append(dict(task_loss=running / len(x), primal=float(primal), dual_residual=float(dual_residual),
                              raw_hierarchy_violation=float(actual), copy_hierarchy_violation=float(projected),
                              active_z=int(z.norm(dim=0).count_nonzero()),
                              prox_kkt_residual=certificate["kkt_residual"] if certificate else None))
            if not torch.isfinite(primal) or not torch.isfinite(dual_residual):
                raise FloatingPointError(f"Non-finite LassoNet consensus at epoch {epoch}")
    with torch.no_grad():
        score = z.norm(dim=0)
        active = score > 0
        # Produce a feasible, explicitly supported export without overwriting the ADMM iterate.
        export_b, export_w = project_hierarchy(b * active, w * active, config.hierarchy)
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), z=z, hierarchy_skip=p, hierarchy_first=t,
                 dual_z=u, dual_skip=v, dual_first=d, export_skip=export_b, export_first=export_w, mode=mode,
                 config=asdict(config), train_ids=torch.as_tensor(train_ids, dtype=torch.long),
                 mean=torch.from_numpy(mean), std=torch.from_numpy(std), trace=trace,
                 anchor=dict(l1_threshold=local_threshold, l2_norm=anchor_norm, effective_penalty=threshold * config.rho,
                             warm_sha256=warm_sha256), seed=seed)
    return score, state
