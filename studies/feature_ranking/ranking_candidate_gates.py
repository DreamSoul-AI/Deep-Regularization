"""Run paired gate coordinates on the recorded XOR/Ring benchmark cases."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
import numpy as np

from .summarize_ranking_penalty_sweep import readout
from .train_ranking_penalty_sweep import sha256, write_json
from src.deep_regularization.global_gate_admm import GateADMMConfig, fit_gate_admm

TASKS = ("xor", "ring")


def invocation_identity(case_path, task, fold, mode, config, sources):
    root = Path(__file__).resolve().parents[2]
    return dict(case_sha256=sha256(case_path), task=task, fold=fold, mode=mode,
                seed=0, config=asdict(config), torch=torch.__version__, numpy=np.__version__,
                source_sha256={name: hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                               for name in sources})


def resume_matches(path, identity):
    if not path.exists():
        return False
    stored = json.loads(path.read_text(encoding="utf-8"))
    if any(stored[key] != value for key, value in identity.items()) or stored["checkpoint_sha256"] != sha256(path.with_suffix(".pt")):
        raise ValueError(f"Resume requires identical case, sources, configuration and checkpoint: {path}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("shared", "effective", "per_sample"), required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--fold", choices=range(6), type=int)
    parser.add_argument("--warm-start-legacy", action="store_true")
    parser.add_argument("--local-deletion", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    config = GateADMMConfig()
    if args.warm_start_legacy:
        config = replace(config, epochs=60, warmup_epochs=0, learning_rate=0.001)
    sources = ("studies/feature_ranking/ranking_candidate_gates.py", "src/deep_regularization/global_gate_admm.py", "src/deep_regularization/feature_selection.py",
               "src/deep_regularization/feature_scores.py")
    for fold in range(6) if args.fold is None else (args.fold,):
        case_path = args.case_dir / f"{args.task}-fold{fold}.npz"
        identity = invocation_identity(case_path, args.task, fold, args.mode, config, sources)
        warm_path = case_path.with_name(f"{case_path.stem}-column_norm.pt")
        identity["warm_checkpoint_sha256"] = sha256(warm_path) if args.warm_start_legacy else None
        identity["local_deletion"] = args.local_deletion
        output = args.output / f"{args.task}-fold{fold}.json"
        if resume_matches(output, identity):
            continue
        start = perf_counter()
        with np.load(case_path, allow_pickle=False) as case:
            train = case["train"]
            train_x = case["x"][train][:, case["permutation"]]
            warm = torch.load(warm_path, map_location="cpu", weights_only=True) if args.warm_start_legacy else None
            if warm is not None and (warm["mode"] != "column_norm" or warm["config"]["epochs"] != 500):
                raise ValueError(f"Require the original shared gate checkpoint: {warm_path}")
            scores, state = fit_gate_admm(train_x, case["y"][train], train, mode=args.mode, config=config,
                                          warm_state=warm, score_deletions=args.local_deletion)
            support = case["support"]
        z = state["z"]
        ranking = {name: readout(score.numpy(), support) for name, score in scores.items()}
        checkpoint = output.with_suffix(".pt")
        torch.save(state, checkpoint)
        write_json(output, dict(**identity, dimension=train_x.shape[1], support=support.tolist(),
                                rankings=ranking, final=state["trace"][-1], active_z_columns=int(z.ne(0).any(0).sum()),
                                gate_rows=len(z), checkpoint_sha256=sha256(checkpoint), seconds=perf_counter() - start))
        print(args.mode, train_x.shape[1], args.task, fold, ranking, flush=True)


if __name__ == "__main__":
    main()
