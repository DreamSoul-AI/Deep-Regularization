"""Model-local float32 zero-norm boundary guard for official LassoNet prox.

The official operation is used unchanged for every ordinary column. Only a
column whose original float32 ``torch.norm`` equals zero uses the equivalent
radius formula in float64. A truly zero input vector has no preferred radial
direction; a positive solution uses the deterministic first coordinate.
No installed function, class, tolerance, or penalty is changed.
"""
from __future__ import annotations

from types import MethodType

import torch
from lassonet.prox import prox as _original_prox
from lassonet.prox import sign_binary, soft_threshold


def _new_stats():
    return {
        "implementation": "float32_zero_norm_radial_float64_v1",
        "trigger": "original torch.norm(v, p=2, dim=0) == 0; no tolerance",
        "zero_direction": "first coordinate when exact-zero input has positive radius",
        "prox_calls": 0,
        "fallback_calls": 0,
        "fallback_columns": 0,
        "exactzero_columns": 0,
        "underflow_columns": 0,
        "exactzero_direction_columns": 0,
        "first_hit": None,
    }


def stable_boundary_prox(v, u, *, lambda_, lambda_bar, M, stats=None):
    """Return official prox, replacing only float32 zero-norm columns.

    Inputs have the same vector or column-batch layout as ``lassonet.prox``.
    ``stats`` is an optional mutable dictionary returned by ``install_guard``;
    its counters count column occurrences, rather than distinct features.
    The guarded branch is intentionally restricted to float32 inputs, the
    frozen worker's dtype. Ordinary calls delegate directly to official prox.
    """
    if stats is not None:
        stats["prox_calls"] += 1
    onedim = v.ndim == 1
    columns_v = v.unsqueeze(-1) if onedim else v
    columns_u = u.unsqueeze(-1) if onedim else u
    norm_original = torch.norm(columns_v, p=2, dim=0)
    boundary = norm_original == 0
    if not torch.any(boundary):
        return _original_prox(v, u, lambda_=lambda_, lambda_bar=lambda_bar, M=M)
    if v.dtype != torch.float32 or u.dtype != torch.float32:
        raise TypeError("zero-norm boundary guard requires float32 v and u")

    beta = torch.empty_like(columns_v)
    theta = torch.empty_like(columns_u)
    ordinary = ~boundary
    if torch.any(ordinary):
        beta[:, ordinary], theta[:, ordinary] = _original_prox(
            columns_v[:, ordinary], columns_u[:, ordinary],
            lambda_=lambda_, lambda_bar=lambda_bar, M=M,
        )

    boundary_v = columns_v[:, boundary].to(torch.float64)
    boundary_u = columns_u[:, boundary].to(torch.float64)
    if not torch.isfinite(boundary_v).all() or not torch.isfinite(boundary_u).all():
        raise FloatingPointError("nonfinite input at the zero-norm proximal boundary")
    norm64 = torch.norm(boundary_v, p=2, dim=0)
    sorted_abs_u = torch.sort(boundary_u.abs(), dim=0, descending=True).values
    k, count = boundary_u.shape
    zeros = torch.zeros((1, count), dtype=torch.float64, device=u.device)
    s = torch.arange(k + 1, dtype=torch.float64, device=v.device).view(-1, 1)
    a_s = lambda_ - M * torch.cat(
        (zeros, torch.cumsum(sorted_abs_u - lambda_bar, dim=0)), dim=0
    )
    radius = torch.relu(norm64.unsqueeze(0) - a_s) / (1 + s * M**2)
    width = M * radius
    lower = torch.cat((soft_threshold(lambda_bar, sorted_abs_u), zeros), dim=0)
    idx = torch.sum(lower > width, dim=0).unsqueeze(0)
    radius_star = torch.gather(radius, 0, idx)
    width_star = torch.gather(width, 0, idx)

    exactzero = norm64 == 0
    direction = torch.zeros_like(boundary_v)
    nonzero = ~exactzero
    direction[:, nonzero] = boundary_v[:, nonzero] / norm64[nonzero]
    needs_direction = exactzero & (radius_star.squeeze(0) > 0)
    direction[0, needs_direction] = 1
    beta[:, boundary] = (radius_star * direction).to(v.dtype)
    theta[:, boundary] = (
        sign_binary(boundary_u)
        * torch.minimum(soft_threshold(lambda_bar, boundary_u.abs()), width_star)
    ).to(u.dtype)

    if stats is not None:
        stats["fallback_calls"] += 1
        stats["fallback_columns"] += count
        stats["exactzero_columns"] += int(exactzero.sum().item())
        stats["underflow_columns"] += int(nonzero.sum().item())
        stats["exactzero_direction_columns"] += int(needs_direction.sum().item())
        if stats["first_hit"] is None:
            columns = torch.where(boundary)[0].detach().cpu()
            stats["first_hit"] = {
                "prox_call": stats["prox_calls"],
                "lambda_": float(lambda_), "lambda_bar": float(lambda_bar), "M": float(M),
                "dtype": str(v.dtype), "device": str(v.device),
                "column_indices": columns.tolist(),
                "exactzero_column_indices": columns[exactzero.cpu()].tolist(),
                "underflow_column_indices": columns[nonzero.cpu()].tolist(),
                "original_norms": norm_original[boundary].detach().cpu().tolist(),
                "float64_norms": norm64.detach().cpu().tolist(),
                "solution_radii": radius_star.squeeze(0).detach().cpu().tolist(),
                "exactzero_direction_columns": int(needs_direction.sum().item()),
            }
            for key in ("current_phase", "current_path_index", "current_path_lambda"):
                if key in stats:
                    stats["first_hit"][key] = stats[key]

    if onedim:
        return beta.squeeze(-1), theta.squeeze(-1)
    return beta, theta


def install_guard(model):
    """Bind guarded prox to this ungrouped model and return its mutable log."""
    if model.groups is not None:
        raise ValueError("zero-norm boundary guard does not support grouped features")
    if "_zero_norm_guard_stats" in model.__dict__:
        raise ValueError("zero-norm boundary guard is already installed on this model")
    stats = _new_stats()

    def guarded_prox(self, *, lambda_, lambda_bar=0, M=1):
        if self.groups is not None:
            raise ValueError("zero-norm boundary guard does not support grouped features")
        with torch.no_grad():
            self.skip.weight.data, self.layers[0].weight.data = stable_boundary_prox(
                self.skip.weight.data, self.layers[0].weight.data,
                lambda_=lambda_, lambda_bar=lambda_bar, M=M, stats=stats,
            )

    model._zero_norm_guard_stats = stats
    model.prox = MethodType(guarded_prox, model)
    return stats
