"""Isolated fixed-rho alpha proposal. This module never launches model training."""
import math

import numpy as np
import torch

from deep_regularization.solvers import canonical_signed_ratio_prox
from deep_regularization.training.admm import ADMMRatioNorm


def choose_alpha(center, k, support_multiplier=2, refinement_steps=12):
    """Keep the closest sampled support at or above min(p, multiplier*k).

    Returns the exact evaluated z along with alpha and an audit record.
    The pure proposal is independent of ground truth, epoch, and recovery.
    """
    if center.ndim != 1 or not center.numel() or not torch.isfinite(center).all():
        raise ValueError("center must be a finite nonempty vector")
    if type(k) is not int or not 1 <= k <= center.numel():
        raise ValueError("k must be a valid integer selection budget")
    if type(support_multiplier) is not int or support_multiplier < 1:
        raise ValueError("support_multiplier must be a positive integer")
    if type(refinement_steps) is not int or refinement_steps < 0:
        raise ValueError("refinement_steps must be nonnegative")
    target = min(center.numel(), support_multiplier * k)
    tolerance = 1e-7  # Existing solver support convention, also used at alpha=0.
    magnitudes = np.sort(np.abs(center.detach().cpu().double().numpy()))[::-1]
    observed = []
    cache = {}

    def evaluate(alpha):
        alpha = float(alpha)
        if alpha in cache:
            return cache[alpha]
        z, diagnostic = canonical_signed_ratio_prox(center, alpha)
        if not diagnostic["certified"]:
            raise ArithmeticError("Proximal candidate failed numerical checks")
        support = int(torch.count_nonzero(z.abs() > tolerance).item())
        result = {"alpha": alpha, "support": support, "z": z,
                  "branch": diagnostic["branch"], "certified": diagnostic["certified"],
                  "objective": diagnostic["objective"],
                  "kkt_residual": diagnostic.get("kkt_residual", 0.),
                  "objective_tie_count": diagnostic.get("objective_tie_count", 1)}
        cache[alpha] = result
        observed.append(result)
        # A reversal invalidates scalar bracketing under the numerical convention.
        ordered = sorted(observed, key=lambda item: item["alpha"])
        if any(left["support"] < right["support"] for left, right in zip(ordered, ordered[1:])):
            raise ArithmeticError("Observed support reversal; retain evidence and stop")
        return result

    def finish(selected, status, bracket=None):
        return selected["z"], {
            "alpha": selected["alpha"], "k": k, "support_target": target,
            "achieved_support": selected["support"], "status": status,
            "support_tolerance": tolerance, "search_bracket": bracket,
            "evaluations": [{key: value for key, value in item.items() if key != "z"}
                            for item in observed],
        }

    zero = evaluate(0.)
    if zero["support"] <= target:
        status = "zero_center" if not magnitudes[0] else "already_at_target" if zero["support"] == target else "insufficient_center_support"
        return finish(zero, status)

    upper = np.nextafter(((1+math.sqrt(2))/4)*float(np.dot(magnitudes, magnitudes)), math.inf)
    if not math.isfinite(upper):
        raise ArithmeticError("Nonfinite penalty bound")

    # Rank-gap proposal. Its stationary direction has exactly 'target' entries.
    boundary_high, boundary_low = magnitudes[target-1], magnitudes[target]
    if boundary_high - boundary_low > 2*tolerance:
        tau = (boundary_high + boundary_low)/2
        gap = magnitudes[:target] - tau
        radius = float(magnitudes[:target] @ gap)/float(np.linalg.norm(gap))
        proposal = tau * radius
        candidate = evaluate(min(proposal, upper))
        if candidate["support"] == target:
            return finish(candidate, "rank_gap_exact")

    high = evaluate(upper)
    if high["support"] != 1:
        raise ArithmeticError("One-coordinate bound failed numerical support check")
    if target == 1 and high["support"] == 1:
        return finish(high, "one_coordinate_bound")
    feasible = [item for item in observed if item["support"] >= target]
    low_alpha = max(item["alpha"] for item in feasible)
    high_alpha = min(item["alpha"] for item in observed if item["support"] < target)
    for _ in range(refinement_steps):
        middle = (low_alpha + high_alpha)/2
        if middle in (low_alpha, high_alpha):
            break
        candidate = evaluate(middle)
        if candidate["support"] == target:
            return finish(candidate, "refined_exact", [low_alpha, high_alpha])
        if candidate["support"] > target:
            low_alpha = middle
        else:
            high_alpha = middle
    feasible = [item for item in observed if item["support"] >= target]
    # First retain the closest greater support. Among equal counts, use less pressure.
    selected = min(feasible, key=lambda item: (item["support"] - target, item["alpha"]))
    return finish(selected, "target_unresolved_keep_extra", [low_alpha, high_alpha])


class AdaptiveAlphaADMM(ADMMRatioNorm):
    """Experimental adaptive-C policy; unchanged neural and scaled-dual updates."""
    algorithm_id = "adaptive_alpha_admm_v1"

    def __init__(self, model, algorithm_config, training_config, *, k, multiplier):
        super().__init__(model, algorithm_config, training_config)
        self.k, self.multiplier = k, multiplier

    @torch.no_grad()
    def _after_neural_block(self):
        previous_z = self.z.clone()
        g = self.target(self.model)
        center = g + self.u
        self.z, selection = choose_alpha(center, self.k, self.multiplier, 12)
        self.C = self.rho * selection["alpha"]
        self.u = self.u + g - self.z
        if not torch.isfinite(self.u).all():
            raise FloatingPointError("Nonfinite adaptive dual update")
        return {"g": g.tolist(), "z": self.z.tolist(), "u": self.u.tolist(),
                "C": self.C, "rho": self.rho, "alpha_selection": selection,
                "residual": {"primal": torch.norm(g-self.z).item(),
                             "dual": self.rho*torch.norm(self.z-previous_z).item()},
                "prox": {"center": center.tolist(), "lambda": selection["alpha"],
                         "diagnostics": {"certified": True}}}

    def _payload(self):
        return {**super()._payload(), "last_C": self.C, "k": self.k,
                "support_multiplier": self.multiplier, "refinement_steps": 12}

    def restore(self, state):
        raise RuntimeError("This experimental policy does not support scientific resume")


