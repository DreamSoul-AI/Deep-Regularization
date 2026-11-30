"""Model construction; feature transforms and training live outside this module."""
from __future__ import annotations

import hashlib
import random
from copy import deepcopy
from typing import Any, Mapping

import numpy as np
import torch

from .gated_mlp import GatedMLP
from .initialization import apply_default_weight


def _state_hash(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _plain_spec(value: Any) -> Any:
    """Accept the resolver's immutable nested mappings without sharing state."""
    if isinstance(value, Mapping):
        return {key: _plain_spec(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain_spec(item) for item in value]
    return deepcopy(value)


def build_initialized_model(config: Mapping[str, Any], n_features: int,
                            device: str | torch.device = "cpu",
                            dtype: torch.dtype = torch.float32) -> tuple[GatedMLP, dict[str, Any]]:
    """Build the versioned legacy recipe on CPU, then move to device/dtype.

    Initialization deliberately resets Python, NumPy and torch RNGs, matching
    the frozen seed_all policy. Raw and square variants consume identical RNG
    draws. The returned record describes the float32 CPU initialization before
    the explicit device/dtype conversion.
    """
    if config.get("id") != "gated_mlp" or config.get("version") != 1:
        raise ValueError("expected model id='gated_mlp', version=1")
    if not isinstance(n_features, int) or isinstance(n_features, bool) or n_features < 1:
        raise ValueError("n_features must be a positive integer")
    params = config.get("params", {})
    mode = params.get("input_mode")
    if mode not in {"raw", "square"}:
        raise ValueError("input_mode must be 'raw' or 'square'")
    dims = params.get("hidden_dims")
    if (not isinstance(dims, (list, tuple)) or len(dims) != 2
            or any(not isinstance(width, int) or isinstance(width, bool) or width < 1 for width in dims)
            or len(set(dims)) != 1):
        raise ValueError("legacy gated_mlp requires two positive equal-width hidden_dims")
    if params.get("activation") != "relu" or params.get("dropout") != 0:
        raise ValueError("legacy gated_mlp requires activation='relu' and dropout=0")
    init = config.get("init", {})
    seed = init.get("seed")
    if init.get("id") != "legacy_default_v1":
        raise ValueError("expected init id='legacy_default_v1'")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("initialization seed must be an integer in [0, 2**32)")
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("the migrated recipe supports float32 or float64")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = GatedMLP(n_features, dims, mode, _plain_spec(config))
    record, _ = apply_default_weight(model, seed, _state_hash)
    return model.to(device=device, dtype=dtype), record


__all__ = ["GatedMLP", "build_initialized_model"]
