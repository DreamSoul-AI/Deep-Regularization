"""Audit legacy proximal inputs on the matched conditional-Y XOR checkpoints."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from . import admm_lr_flow_core as core
from .check_adamw_admm_lr import constant
from .ranking_seed_sweep import digest, generate_cases


def threshold(a, c):
    return (c / (a + 1e-8)).clamp(*core.SOFT_PENALTY_BOUNDS) / core.RHO


def shrink(center, cutoff):
    return center.sign() * (center.abs() - cutoff).clamp_min(0.)


def readout(scores, *, positive_only=False):
    order = scores.argsort(descending=True, stable=True)
    ranks = (order.argsort()[:2] + 1).tolist()
    if positive_only:
        ranks = [rank if scores[j] > 0. else None for j, rank in enumerate(ranks)]
    return dict(ranks=ranks, top_two=order[scores[order] > 0.][:2].tolist() if positive_only else order[:2].tolist(),
                truth_scores=scores[:2].tolist(), nonzero=int(scores.count_nonzero()))


def input_centers(g, a, u):
    return {"gate_plus_dual": g + u, "effective_gate": a * g.abs(), "weighted_consensus": a * (g + u)}


def compare_readouts(model, z, u, c):
    g, a = model.gate.detach(), model.column_norm()
    cutoff = threshold(a, c)
    scores = a * g.abs()
    return dict(truth_g=g[:2].tolist(), truth_A=a[:2].tolist(), truth_u=u[:2].tolist(), truth_z=z[:2].tolist(),
                truth_threshold=cutoff[:2].tolist(), saved_z_columns=int(z.count_nonzero()),
                gate_readout=readout(g.abs()), effective_readout=readout(scores),
                extra_soft_readout=readout(shrink(scores, cutoff), positive_only=True),
                one_step={name: readout(shrink(center, cutoff).abs(), positive_only=True)
                          for name, center in input_centers(g, a, u).items()})


def update_with(center_name):
    @torch.no_grad()
    def update(model, z, dual, c, *, soft_threshold=True):
        g, a = model.gate, model.column_norm()
        center = input_centers(g, a, dual)[center_name]
        shrunk = shrink(center, threshold(a, c)) if soft_threshold else center
        coefficient = (c / core.RHO) * shrunk.abs().sum() / (shrunk.norm() + 1e-8).pow(3).clamp_min(1e-10)
        z.copy_(shrunk * core.cubic_scale(coefficient))
        dual.add_(g - z)

    return update


def run(checkpoints, out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    warmup = torch.load(checkpoints / "no-dropout-warmup.pt", map_location="cuda", weights_only=True)
    boundary = torch.load(checkpoints / "no-dropout-step6000.pt", map_location="cuda", weights_only=True)
    meta = warmup["meta"]
    assert meta == boundary["meta"] and meta["rho"] == core.RHO
    case = list(generate_cases(meta["seed"], meta["task"], meta["dimension"]))[meta["fold"]]
    assert digest(case) == meta["data_sha256"]
    train = np.random.default_rng(15).permutation(case["train"])[128:]
    test = case["test"]
    x = torch.as_tensor(case["x"], dtype=torch.float32, device="cuda")
    y = torch.as_tensor(2 * case["y"] - 1, dtype=torch.float32, device="cuda")[:, None]
    c = meta["C"]
    model = core.make_model(meta["dimension"], "resnet", 128).cuda()
    model.load_state_dict(boundary["model"])
    result = dict(meta=meta, cutoff="clip(C/(A+1e-8), 1e-8, 0.5)/rho",
                  fixed_endpoint=compare_readouts(model, boundary["z"], boundary["dual"], c), training={})
    assert result["fixed_endpoint"]["effective_readout"]["ranks"] == boundary["boundary"]["truth_ranks"]

    for center_name in ("effective_gate", "weighted_consensus"):
        model.load_state_dict(warmup["model"])
        optimizer = core.cuda_optimizer(model.parameters(), learning_rate=meta["lr"])
        schedule = constant(optimizer)
        optimizer.load_state_dict(deepcopy(warmup["optimizer"]))
        schedule.load_state_dict(deepcopy(warmup["schedule"]))
        rng = torch.Generator()
        rng.set_state(warmup["rng"].cpu())
        try:
            with patch.object(core, "update_ratio_admm", update_with(center_name)):
                z, dual = core.fit_label_segment_cuda(model, x[train], y[train], optimizer, schedule, rng,
                                                     core.STEPS_PER_CANDIDATE, c,
                                                     objective=core.clean_y_objective)
            row = compare_readouts(model, z, dual, c)
            row["heldout"] = core.probe(model, x[test], y[test], 93)
        except FloatingPointError as exc:
            row = {"error": str(exc)}
        result["training"][center_name] = row
        print(center_name, row, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output path to preserve the existing receipt")
    run(args.checkpoints, args.out)
