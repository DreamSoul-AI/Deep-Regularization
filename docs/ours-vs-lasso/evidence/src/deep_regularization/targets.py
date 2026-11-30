"""A target defines training coordinates, independently of prediction/readout."""
from __future__ import annotations

import torch


class EffectiveGateTarget:
    spec = {"id": "effective_gate", "version": 1, "definition": "g_j=s_j*norm(W_j,2)",
            "shape": ["n_features"], "axes": ["model_feature"],
            "domain": "signed_real", "gradient": "differentiable_parameter_function"}

    def __call__(self, model) -> torch.Tensor:
        if not callable(getattr(model, "effective_gates", None)):
            raise ValueError("effective_gate target requires compatible model capabilities")
        g = model.effective_gates()
        if g.ndim != 1 or not torch.isfinite(g).all():
            raise ValueError("target must be a finite vector")
        return g
