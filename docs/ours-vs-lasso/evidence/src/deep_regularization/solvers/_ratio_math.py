"""Unchanged objective and KKT helpers from the frozen October implementation."""
import numpy as np


def _ratio_norm_value_numpy(value: np.ndarray) -> float:
    norm2 = float(np.linalg.norm(value, ord=2))
    if norm2 == 0.0:
        return 1.0
    return float(np.linalg.norm(value, ord=1) / norm2)


def _ratio_prox_objective_numpy(
    value: np.ndarray,
    center: np.ndarray,
    lam: float,
) -> float:
    delta = value - center
    return 0.5 * float(np.dot(delta, delta)) + lam * _ratio_norm_value_numpy(
        value
    )


def _ratio_prox_kkt_residual_numpy(
    value: np.ndarray,
    center: np.ndarray,
    lam: float,
    support_tol: float,
) -> float:
    """Return an absolute first-order residual for a nonzero prox candidate."""
    magnitude = np.abs(value)
    center_magnitude = np.abs(center)
    active = magnitude > support_tol
    if not np.any(active):
        return 0.0 if np.linalg.norm(center, ord=2) == 0.0 else float("inf")

    norm2 = float(np.linalg.norm(magnitude, ord=2))
    norm1 = float(np.linalg.norm(magnitude, ord=1))
    gradient = magnitude[active] - center_magnitude[active]
    gradient += lam * (
        1.0 / norm2 - norm1 * magnitude[active] / (norm2**3)
    )
    active_residual = float(np.max(np.abs(gradient), initial=0.0))
    threshold = lam / norm2
    inactive_residual = float(
        np.max(
            np.maximum(center_magnitude[~active] - threshold, 0.0),
            initial=0.0,
        )
    )
    return max(active_residual, inactive_residual)


