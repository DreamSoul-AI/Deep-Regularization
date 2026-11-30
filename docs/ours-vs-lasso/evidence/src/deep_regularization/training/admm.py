"""Fixed canonical ADMM: neural minibatches, signed prox, then scaled dual."""
from copy import deepcopy
import math

import torch

from ..solvers import canonical_signed_ratio_prox
from ..targets import EffectiveGateTarget
from .common import NeuralAlgorithm


class ADMMRatioNorm(NeuralAlgorithm):
    algorithm_id = "admm_ratio_norm"
    target_identity = "effective_gate_v1"
    regularizer_identity = "ratio_norm_v1"
    solver_identity = "canonical_signed_v1"

    def __init__(self, model, algorithm_config, training_config):
        super().__init__(model, algorithm_config, training_config)
        self.target = EffectiveGateTarget()
        self.C = float(algorithm_config["params"]["C"])
        self.rho = float(algorithm_config["params"]["rho_init"])
        with torch.no_grad():
            self.z = self.target(model).detach().clone()
            self.u = torch.zeros_like(self.z)

    def _penalty(self):
        return (self.rho / 2.0) * torch.sum((self.target(self.model) - self.z.detach() + self.u.detach()) ** 2)

    @torch.no_grad()
    def _after_neural_block(self):
        previous_z = self.z.clone()
        g = self.target(self.model)
        center = g + self.u
        self.z, diagnostics = canonical_signed_ratio_prox(center, self.C / self.rho)
        self.u = self.u + g - self.z
        if not torch.isfinite(self.u).all() or not diagnostics["certified"]:
            raise FloatingPointError("ADMM update failed its certificate/finite check")
        return {"g": g.tolist(), "z": self.z.tolist(), "u": self.u.tolist(),
                "C": self.C, "rho": self.rho,
                "residual": {"primal": torch.norm(g - self.z).item(),
                             "dual": self.rho * torch.norm(self.z - previous_z).item()},
                "prox": {"center": center.tolist(), "lambda": self.C / self.rho, "diagnostics": diagnostics}}

    def _payload(self):
        return {"z": self.z, "u": self.u, "rho": self.rho}

    def _counts_for_progress(self, completed, steps):
        return {"neural": steps, "prox": completed, "dual": completed}

    def _validate_payload(self, payload, model_state, completed):
        if (not isinstance(payload, dict) or set(payload) != {"z", "u", "rho"}
                or type(payload["rho"]) not in (int, float) or not math.isfinite(payload["rho"])
                or payload["rho"] != self.algorithm_config["params"]["rho_init"]):
            raise ValueError("ADMM payload/rho differs from the fixed algorithm")
        for name in ("z", "u"):
            value = payload[name]
            if (not torch.is_tensor(value) or value.shape != self.z.shape or value.dtype != self.z.dtype
                    or not torch.isfinite(value).all()):
                raise ValueError(f"invalid ADMM {name} shape/dtype/value")
        if completed == 0:
            probe = deepcopy(self.model)
            probe.load_state_dict(model_state, strict=True)
            with torch.no_grad():
                initial_gate = self.target(probe)
            if not torch.equal(payload["z"].to(initial_gate.device), initial_gate) or torch.count_nonzero(payload["u"]):
                raise ValueError("initial ADMM state must have z=target(model), u=0")

    def _restore_payload(self, payload):
        self.z = payload["z"].detach().to(device=self.z.device, dtype=self.z.dtype).clone()
        self.u = payload["u"].detach().to(device=self.u.device, dtype=self.u.dtype).clone()
        self.rho = payload["rho"]
