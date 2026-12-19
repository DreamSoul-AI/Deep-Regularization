"""Pair |g| and A|g| on saved 512-feature original-ADMM fits."""

import argparse
from pathlib import Path
from statistics import mean

import torch
import numpy as np

from .ranking_fixed_threshold import save_readout
from .ranking_seed_sweep import MODEL_SEED, SEEDS, TASKS, digest, generate_cases
from .summarize_ranking_penalty_sweep import readout
from .summarize_ranking_seed_sweep import load, paired_summary
from .train_ranking_penalty_sweep import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-sweep", type=Path, required=True)
    parser.add_argument("--penalty-sweep", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for penalty in (0.05, 0.1):
        folds = []
        for seed in SEEDS:
            folder = args.seed_sweep / f"512-{seed}" if penalty == 0.05 else args.penalty_sweep / f"0.1-{seed}"
            for task in TASKS:
                for fold, case in enumerate(generate_cases(seed, task, 512)):
                    path = folder / f"{task}-fold{fold}.pt"
                    model_hash = sha256(path)
                    receipt = load(path.with_suffix(".json"))
                    assert receipt["data_sha256"] == digest(case) and receipt["checkpoint_sha256"] == model_hash, path
                    state = torch.load(path, map_location="cpu", weights_only=True)
                    assert (state["mode"], state["prox_input"], state["threshold_rule"]) == ("column_norm", "default", "adaptive")
                    assert state["seed"] == MODEL_SEED and state["config"]["penalty"] == penalty
                    row = dict(seed=seed, task=task, fold=fold, data_sha256=receipt["data_sha256"], checkpoint_sha256=model_hash,
                               support=case["support"].tolist())
                    for name, apply_soft in (("raw", False), ("soft", True)):
                        row[name] = {}
                        for mode in ("gate_only", "column_norm_gate"):
                            scores = save_readout(state, mode, case, apply_soft)["scores"]
                            row[name][mode] = readout(np.asarray(scores), case["support"])
                    if penalty == 0.05:
                        assert row["soft"]["column_norm_gate"]["recall"] == receipt["scores"]["column_norm_gate"]["recall"]
                    folds.append(row)
        assert len(folds) == 120
        reports[penalty] = {}
        for kind in ("raw", "soft"):
            def average(rows):
                return {mode: mean(row[kind][mode]["recall"] for row in rows) for mode in ("gate_only", "column_norm_gate")}

            by_seed = {seed: average([row for row in folds if row["seed"] == seed]) for seed in SEEDS}
            reports[penalty][kind] = dict(macro=average(folds), by_seed=by_seed,
                by_task={task: average([row for row in folds if row["task"] == task]) for task in TASKS},
                pair=paired_summary([row["column_norm_gate"] - row["gate_only"] for row in by_seed.values()]))
        write_json(args.output / f"folds-{penalty:g}.json", folds)
    write_json(args.output / "summary.json", dict(dim=512, seeds=SEEDS, folds_per_penalty=120, by_penalty=reports))


if __name__ == "__main__":
    main()
