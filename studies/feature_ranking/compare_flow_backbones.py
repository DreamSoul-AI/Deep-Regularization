"""Compare the 32-channel MLP and ResNet under matched training and dropout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
import numpy as np

from .admm_lr_flow_core import (
    PROX_INTERVAL, RHO, STEPS_PER_CANDIDATE, WARMUP, X_STEPS, ConditionalLabelEndpoint, make_model, pretrain_x,
)
from .check_adamw_admm_lr import BASE_LR, publish_receipt
from .ranking_seed_sweep import digest, generate_cases
from .replay_flow_rankings import DIMENSION, FOLDS, TASKS, fit_resnet_dropout as fit_conditioned_label


SEEDS = (7, 8, 9)
BACKBONES = ("mlp", "resnet")
WIDTH = 128


def models(*, mlp_only=False):
    torch.manual_seed(0)
    mlp = ConditionalLabelEndpoint(DIMENSION, hidden_width=WIDTH).cuda()
    if mlp_only:
        return {"mlp": mlp}
    resnet = make_model(DIMENSION, "resnet", WIDTH).cuda()
    # The residual block reuses the same linear layers and seed. Check every parameter at initialization.
    mlp_parameters = list(mlp.parameters())
    resnet_parameters = list(resnet.parameters())
    assert len(mlp_parameters) == len(resnet_parameters)
    assert all(torch.equal(a, b) for a, b in zip(mlp_parameters, resnet_parameters))
    return dict(mlp=mlp, resnet=resnet)


def run(reference_path, output, *, gate_only_warmup=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    original = reference["manifests"]["matched" if gate_only_warmup else "wide"]
    assert original["seeds"] == list(SEEDS) and original["folds"] == list(FOLDS)
    assert original["torch"] == str(torch.__version__) and original["device"] == torch.cuda.get_device_name()
    previous = {(r["task"], r["seed"], r["fold"], r["recipe"]): r for r in reference["rows"]}
    root = Path(__file__).resolve().parent
    paths = (Path(__file__), root / "admm_lr_flow_core.py", root / "replay_flow_rankings.py",
             root / "check_adamw_admm_lr.py", root / "ranking_seed_sweep.py", reference_path)
    lane = "gate_only_warmup" if gate_only_warmup else "matched_backbones"
    manifest = dict(lane=lane, seeds=list(SEEDS), folds=list(FOLDS), tasks=list(TASKS),
                    dimension=DIMENSION, width=WIDTH, C=original["C"], rho=RHO, prox_interval=PROX_INTERVAL,
                    x_steps=X_STEPS, y_warmup_steps=WARMUP, y_admm_steps=STEPS_PER_CANDIDATE, y_lr=BASE_LR,
                    warmup_dropout_rates=[0., .5], admm_dropout=0., device=torch.cuda.get_device_name(),
                    torch=str(torch.__version__), numpy=np.__version__, python=sys.version.split()[0], cpu_threads=1,
                    hashes={p.name: sha256(p.read_bytes()).hexdigest() for p in paths})
    if gate_only_warmup:
        manifest.update(y_warmup_trainable="gate", admm_trainable="all")
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "manifest.json"
    if receipt.exists():
        if json.loads(receipt.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Output directory contains a different experiment configuration")
    else:
        receipt.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    for seed in SEEDS:
        cases = {task: list(generate_cases(seed, task, DIMENSION)) for task in TASKS}
        for fold in FOLDS:
            pending = {task: output / f"{task}-seed{seed}-fold{fold}.json" for task in TASKS}
            if all(path.exists() for path in pending.values()):
                continue
            anchor = cases["xor"][fold]
            for key in ("x", "train", "test"):
                np.testing.assert_array_equal(anchor[key], cases["ring"][fold][key])
            order = np.random.default_rng(15).permutation(anchor["train"])
            train, dev, test = order[128:], order[:128], anchor["test"]
            split_hash = digest(dict(fit=np.sort(train), dev=np.sort(dev), test=test))
            x = torch.as_tensor(anchor["x"], dtype=torch.float32, device="cuda")
            pair = models(mlp_only=gate_only_warmup)
            initial = {}
            for name, model in pair.items():
                pretrain_x(model, x[train], x[test])
                initial[name] = {key: value.detach().clone() for key, value in model.state_dict().items()}
            for task, path in pending.items():
                if path.exists():
                    continue
                started = perf_counter()
                case = cases[task][fold]
                archived = previous[task, seed, fold, "mlp_0" if gate_only_warmup else "constant_all"]
                assert digest(case) == archived["data_sha256"] and split_hash == archived["split_sha256"]
                y = torch.as_tensor(2 * case["y"] - 1, dtype=torch.float32, device="cuda")[:, None]
                penalty = original["C"][task]
                arms = {}
                for rate, suffix, earlier in ((.5, "50", "resnet_warmup_dropout50"), (0., "0", "constant_all")):
                    for name, model in pair.items():
                        model.load_state_dict(initial[name])
                        arm = fit_conditioned_label(model, x[train], y[train], penalty, probability=rate,
                                                    warmup_gate_only=gate_only_warmup)
                        if name == "resnet":
                            assert arm["final"]["scores"] == previous[task, seed, fold, earlier]["scores"], (
                                task, seed, fold, rate)
                        arm_name = f"{name}_gate_only_{suffix}" if gate_only_warmup else f"{name}_{suffix}"
                        arms[arm_name] = arm
                row = dict(task=task, seed=seed, fold=fold, data_sha256=digest(case), split_sha256=split_hash,
                           train_rows=len(train), dev_rows=len(dev), test_rows=len(test), C=penalty,
                           seconds=perf_counter() - started, arms=arms)
                temporary = path.with_suffix(".partial")
                temporary.write_text(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
                publish_receipt(temporary, path)
                print(task, f"seed={seed} Fold {fold}", {name: arm["final"]["truth_ranks"] for name, arm in arms.items()},
                      f"{row['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gate-only-warmup", action="store_true")
    args = parser.parse_args()
    run(args.reference, args.out, gate_only_warmup=args.gate_only_warmup)
