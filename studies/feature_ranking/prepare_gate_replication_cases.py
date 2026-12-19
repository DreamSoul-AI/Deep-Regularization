"""Pair prior C=.1 checkpoints with their independently seeded original cases."""

import argparse
from pathlib import Path
import shutil

import torch
import numpy as np

from .ranking_candidate_gates import TASKS
from .ranking_seed_sweep import SEEDS, digest, generate_cases
from .summarize_ranking_penalty_sweep import load
from .train_ranking_penalty_sweep import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--penalty-sweep", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in SEEDS:
        base = args.penalty_sweep / f"0.1-{seed}"
        out = args.output / str(seed)
        out.mkdir(parents=True, exist_ok=True)
        for task in TASKS:
            for fold, case in enumerate(generate_cases(seed, task, 512)):
                name = f"{task}-fold{fold}"
                origin = base / f"{name}.pt"
                receipt = load(origin.with_suffix(".json"))
                assert receipt["data_sha256"] == digest(case) and receipt["checkpoint_sha256"] == sha256(origin), origin
                data = out / f"{name}.npz"
                if data.exists():
                    with np.load(data, allow_pickle=False) as saved:
                        assert digest(saved) == receipt["data_sha256"], data
                else:
                    np.savez(data, **case)
                checkpoint = out / f"{name}-column_norm.pt"
                if not checkpoint.exists():
                    shutil.copyfile(origin, checkpoint)
                assert sha256(checkpoint) == receipt["checkpoint_sha256"], checkpoint
    print(f"Prepared {len(SEEDS) * len(TASKS) * 6} prior-model/case pairs")


if __name__ == "__main__":
    main()
