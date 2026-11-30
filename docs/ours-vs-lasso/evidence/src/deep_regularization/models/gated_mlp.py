"""Raw and local-square models preserving the October forward computation."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GatedMLP(nn.Module):
    """One signed effective gate per original input feature.

    Square inputs must already have shape (batch, feature, 2). The data layer
    owns the explicit [x, x*x] map. The forward path intentionally keeps the
    legacy normalization and cancellation operations, including their order.
    """

    admm_constraint_mode = "joint_explicit_scale"
    training_variant = "effective_factorized"

    def __init__(self, n_features: int, hidden_dims: Sequence[int], input_mode: str,
                 spec: Mapping[str, Any]) -> None:
        super().__init__()
        self.input_size = n_features
        self.latent_size = hidden_dims[0]
        self.input_mode = input_mode
        self.block_channels = 2 if input_mode == "square" else 1
        self._config_spec = deepcopy(dict(spec))
        self.gate = nn.Parameter(torch.ones(n_features, dtype=torch.float32))
        self.first_raw_weight = nn.Parameter(torch.empty(self.latent_size, n_features, dtype=torch.float32))
        self.first_bias = nn.Parameter(torch.empty(self.latent_size, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.first_raw_weight, a=np.sqrt(5))
        bound = 1.0 / np.sqrt(n_features)
        nn.init.uniform_(self.first_bias, -bound, bound)
        layers: list[nn.Module] = []
        for previous, current in zip(hidden_dims, hidden_dims[1:]):
            layers.append(nn.Linear(previous, current, dtype=torch.float32))
            layers.append(nn.ReLU(inplace=False))
        layers.append(nn.Linear(hidden_dims[-1], 1, dtype=torch.float32))
        self.layers = nn.Sequential(*layers)
        # Preserve the historical intermediate normalized state, followed by
        # legacy_default_v1's same-seed restoration of the original draw.
        with torch.no_grad():
            initial_norm = self.first_raw_weight_norm.clamp_min(1e-8)
            self.first_raw_weight.div_(initial_norm.unsqueeze(0))
        if input_mode == "square":
            linear_channel = self.first_raw_weight.detach().clone()
            block = linear_channel.new_zeros(self.latent_size, n_features, 2)
            block[:, :, 0] = linear_channel
            self.first_raw_weight = nn.Parameter(block)

    @property
    def spec(self) -> dict[str, Any]:
        """Return an independent, serializable description of the current layout."""
        result = deepcopy(self._config_spec)
        square = self.input_mode == "square"
        result["derived"] = {
            "n_features": self.input_size,
            "input_axes": ["batch", "feature", "channel"] if square else ["batch", "feature"],
            "input_shape": [None, self.input_size, 2] if square else [None, self.input_size],
            "output_axes": ["batch", "logit"],
            "output_shape": [None, 1],
            "parameter_layout": [
                {"name": name, "shape": list(parameter.shape), "dtype": str(parameter.dtype)}
                for name, parameter in self.named_parameters()
            ],
        }
        return result

    @property
    def first_raw_weight_norm(self) -> torch.Tensor:
        dim = (0, 2) if self.first_raw_weight.ndim == 3 else 0
        return torch.linalg.vector_norm(self.first_raw_weight, ord=2, dim=dim)

    @property
    def first_weight_norm(self) -> torch.Tensor:
        return self.first_raw_weight_norm.clamp_min(1e-8)

    @property
    def first_normalized_weight(self) -> torch.Tensor:
        if self.input_mode == "square":
            return self.first_raw_weight / self.first_weight_norm[None, :, None]
        return F.normalize(self.first_raw_weight, p=2, dim=0, eps=1e-8)

    @property
    def first_effective_weight(self) -> torch.Tensor:
        if self.input_mode == "square":
            return self.first_normalized_weight
        return self.first_raw_weight.new_tensor(1.0) * self.first_normalized_weight

    def get_raw_gate(self, training_drop: bool = False) -> torch.Tensor:
        """Legacy-compatible accessor; this frozen recipe has no feature dropout."""
        return self.gate

    def effective_gates(self) -> torch.Tensor:
        """Differentiable signed g = a*s; ranking callers apply abs themselves."""
        return self.first_raw_weight_norm * self.gate

    def get_effective_gate(self, training_drop: bool = False) -> torch.Tensor:
        return self.effective_gates()

    def get_constraint_coordinate(self) -> torch.Tensor:
        return self.effective_gates()

    def first_hidden(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.first_weight_norm * self.get_raw_gate(training_drop=False)
        weight = self.first_effective_weight
        if self.input_mode == "square":
            if x.ndim != 3 or tuple(x.shape[1:]) != (self.input_size, 2):
                raise ValueError(f"square input shape must be (batch, {self.input_size}, 2)")
            scaled = x * scale[None, :, None]
            hidden = F.linear(scaled[:, :, 0], weight[:, :, 0], self.first_bias)
            hidden = hidden + F.linear(scaled[:, :, 1], weight[:, :, 1], None)
        else:
            if x.ndim != 2 or x.shape[1] != self.input_size:
                raise ValueError(f"raw input shape must be (batch, {self.input_size})")
            hidden = F.linear(x * scale, weight, self.first_bias)
        return torch.relu(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(self.first_hidden(x))
