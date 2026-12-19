"""Run the hierarchy ADMM L1 and grouped ratio fits on identical cases."""

import argparse
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch
import numpy as np

from .ranking_candidate_gates import TASKS, invocation_identity, resume_matches
from .summarize_ranking_penalty_sweep import readout
from .train_ranking_penalty_sweep import sha256, write_json
from src.deep_regularization.hierarchical_admm import HierarchyADMMConfig, fit_hierarchy_admm, hierarchy_violation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("l1", "pqi"), required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--fold", choices=range(6), type=int)
    parser.add_argument("--anchor-multiplier", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    config = replace(HierarchyADMMConfig(), anchor_multiplier=args.anchor_multiplier)
    sources = ("studies/feature_ranking/ranking_candidate_lassonet.py", "studies/feature_ranking/ranking_candidate_gates.py",
               "src/deep_regularization/hierarchical_admm.py", "src/deep_regularization/effective_gate.py", "src/deep_regularization/global_gate_admm.py")
    for fold in range(6) if args.fold is None else (args.fold,):
        case_path = args.case_dir / f"{args.task}-fold{fold}.npz"
        identity = invocation_identity(case_path, args.task, fold, args.mode, config, sources)
        identity["lassonet"] = version("lassonet")
        output = args.output / f"{args.task}-fold{fold}.json"
        if resume_matches(output, identity):
            continue
        start = perf_counter()
        with np.load(case_path, allow_pickle=False) as case:
            train = case["train"]
            x = case["x"][train][:, case["permutation"]]
            score, state = fit_hierarchy_admm(x, case["y"][train], train, mode=args.mode, config=config)
            support = case["support"]
        export_b, export_w = state["export_skip"], state["export_first"]
        violation = float(hierarchy_violation(export_b, export_w, config.hierarchy))
        if violation > 1e-6 or export_b[:, score == 0].count_nonzero() or export_w[:, score == 0].count_nonzero():
            raise RuntimeError("The exported LassoNet weights violate the hierarchy or sparsity support")
        if not torch.isfinite(score).all():
            raise FloatingPointError("Invalid LassoNet feature score")
        checkpoint = output.with_suffix(".pt")
        torch.save(state, checkpoint)
        ranking = readout(score.numpy(), support)
        write_json(output, dict(**identity, dimension=x.shape[1], support=support.tolist(), ranking=ranking,
                                final=state["trace"][-1], anchor=state["anchor"], export_hierarchy_violation=violation,
                                max_copy_hierarchy_violation=max(step["copy_hierarchy_violation"] for step in state["trace"]),
                                checkpoint_sha256=sha256(checkpoint), seconds=perf_counter() - start))
        print(args.mode, x.shape[1], args.task, fold, ranking, state["trace"][-1], flush=True)


if __name__ == "__main__":
    main()
