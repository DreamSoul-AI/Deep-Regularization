"""Regularizer values, independent of models and optimization methods."""
import torch


def ratio_norm_value(value: torch.Tensor) -> torch.Tensor:
    """Return ||value||_1 / ||value||_2, with the frozen convention R(0)=1.

    The nonzero branch remains differentiable. A zero-valued tensor receives
    the constant extension, with a zero gradient if differentiation is needed.
    """
    if value.ndim != 1 or value.numel() == 0:
        raise ValueError("RatioNorm requires a non-empty one-dimensional tensor")
    if not value.is_floating_point():
        raise TypeError("RatioNorm requires a floating tensor")
    norm2 = torch.linalg.vector_norm(value, ord=2)
    if norm2.detach().item() == 0.0:
        return value.sum() * 0.0 + 1.0
    return torch.linalg.vector_norm(value, ord=1) / norm2
