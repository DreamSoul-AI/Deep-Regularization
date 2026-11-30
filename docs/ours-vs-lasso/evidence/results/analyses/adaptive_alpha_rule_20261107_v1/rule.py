"""Isolated fixed-rho alpha proposal. This module never launches model training."""
from pathlib import Path
import json
import math
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from deep_regularization.solvers import canonical_signed_ratio_prox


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


if __name__ == "__main__":
    examples = {
        "distinct_magnitudes": [3., 2., 1.2, .9, .3, .2, .1, .05],
        "nearly_equal": [1.07, 1.06, 1.05, 1.04, 1.03, 1.02, 1.01, 1.],
        "all_equal": [1.] * 8,
        "already_sparse": [3., 2., 0., 0., 0., 0., 0., 0.],
        "zero": [0.] * 8,
    }
    results = {}
    for name, values in examples.items():
        z, record = choose_alpha(torch.tensor(values, dtype=torch.float64), k=2)
        results[name] = {"input": values, "output": z.tolist(), **record}
    assert results["distinct_magnitudes"]["achieved_support"] == 4
    assert results["nearly_equal"]["evaluations"][1]["support"] != 4
    assert results["nearly_equal"]["achieved_support"] >= 4
    assert results["all_equal"]["achieved_support"] == 8
    assert results["all_equal"]["alpha"] == 0
    assert results["already_sparse"]["status"] == "insufficient_center_support"
    assert results["zero"]["status"] == "zero_center"

    original = torch.tensor(examples["distinct_magnitudes"], dtype=torch.float64)
    z, record = choose_alpha(original, k=2)
    scaled_z, scaled = choose_alpha(original*3, k=2)
    np.testing.assert_allclose(scaled["alpha"], 9*record["alpha"])
    np.testing.assert_allclose(scaled_z.numpy(), 3*z.numpy())
    reverse_z, reverse = choose_alpha(-original.flip(0), k=2)
    np.testing.assert_allclose(reverse["alpha"], record["alpha"])
    np.testing.assert_allclose(reverse_z.numpy(), -z.flip(0).numpy())
    for values, budget, multiplier, expected in [
        ([1., 1.], 1, 1, 1),
        ([1., 2.], 2, 2, 2),
        ([3.], 1, 2, 1),
    ]:
        _, edge = choose_alpha(torch.tensor(values, dtype=torch.float64), budget, multiplier)
        assert edge["achieved_support"] == expected
    # Independently check the regular stationary candidate at the rank-gap seed.
    a = np.array(examples["distinct_magnitudes"])
    tau = (a[3]+a[4])/2
    gap = np.maximum(a-tau, 0.)
    stationary = float(a @ gap)/float(gap @ gap)*gap
    radius = np.linalg.norm(stationary)
    alpha = tau*radius
    residual = stationary-a+alpha*(np.ones_like(a)/radius
                                  - np.sum(stationary)*stationary/radius**3)
    np.testing.assert_allclose(residual[:4], 0., atol=1e-12)
    assert np.all(a[4:] <= tau)
    (Path(__file__).parent / "algebra_checks.json").write_text(
        json.dumps({"kind": "deterministic mathematical examples; no training",
                    "scale_and_sign_permutation_checks": "passed",
                    "edge_and_stationary_equation_checks": "passed", "examples": results},
                   indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({name: {key: record[key] for key in ("alpha", "achieved_support", "status")}
                      for name, record in results.items()}, indent=2))
